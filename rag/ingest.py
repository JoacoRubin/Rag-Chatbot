"""
ingest.py — Ingesta de documentos para el pipeline RAG.

Flujo:  documentos (PDF/TXT) -> chunks -> embeddings -> Chroma

Lee todos los documentos de config.DOCS_DIR, los divide en fragmentos con solape,
genera un embedding por chunk con sentence-transformers y los persiste en una
colección de Chroma en disco. No debe fallar en silencio.
"""
import sys
from pathlib import Path

from . import config


# ─── Lectura de documentos ────────────────────────────────────────────────────
def read_txt(path: Path) -> str:
    """Lee un archivo de texto plano."""
    return path.read_text(encoding="utf-8")


def _extraer_pdf(reader) -> str:
    """Une el texto de todas las páginas de un PDF ya abierto (disco o memoria)."""
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def read_pdf(path: Path) -> str:
    """Extrae el texto de todas las páginas de un PDF en disco."""
    from pypdf import PdfReader

    return _extraer_pdf(PdfReader(str(path)))


def load_documents(docs_dir: Path) -> list[tuple[str, str]]:
    """
    Lee todos los .txt y .pdf de docs_dir → lista de (nombre_archivo, texto).

    Si un archivo falla, avisa y sigue: un documento roto no tumba la ingesta.
    """
    if not docs_dir.exists():
        sys.exit(f"[ERROR] La carpeta de documentos no existe: {docs_dir}")

    documentos = []
    for path in sorted(docs_dir.iterdir()):
        suffix = path.suffix.lower()
        try:
            if suffix == ".txt":
                texto = read_txt(path)
            elif suffix == ".pdf":
                texto = read_pdf(path)
            else:
                continue

            if texto.strip():
                documentos.append((path.name, texto))
                print(f"  [ok] leído: {path.name} ({len(texto)} caracteres)")
            else:
                print(f"  [aviso] vacío o sin texto extraíble, se omite: {path.name}")
        except Exception as e:
            print(f"  [aviso] no se pudo leer {path.name}: {e}")

    return documentos


def load_documents_gcs(bucket_name: str) -> list[tuple[str, str]]:
    """
    Lee todos los .txt y .pdf de un bucket de Cloud Storage → (nombre, texto).

    Mismo contrato que load_documents(), pero el origen es un bucket en vez de
    una carpeta local. Usa las credenciales por defecto del entorno (ADC): en
    local, `gcloud auth application-default login`; en Cloud Run/Build, la
    service account del servicio. Si un archivo falla, avisa y sigue.
    """
    import io

    from google.cloud import storage
    from pypdf import PdfReader

    client = storage.Client()
    blobs = sorted(client.list_blobs(bucket_name), key=lambda b: b.name)

    documentos = []
    for blob in blobs:
        suffix = Path(blob.name).suffix.lower()
        try:
            if suffix == ".txt":
                texto = blob.download_as_text(encoding="utf-8")
            elif suffix == ".pdf":
                texto = _extraer_pdf(PdfReader(io.BytesIO(blob.download_as_bytes())))
            else:
                continue

            if texto.strip():
                documentos.append((blob.name, texto))
                print(f"  [ok] leído de GCS: {blob.name} ({len(texto)} caracteres)")
            else:
                print(f"  [aviso] vacío o sin texto extraíble, se omite: {blob.name}")
        except Exception as e:
            print(f"  [aviso] no se pudo leer {blob.name}: {e}")

    return documentos


# ─── Chunking ─────────────────────────────────────────────────────────────────
def chunk_text(texto: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Divide un texto en chunks de ~`chunk_size` palabras SIN cortar líneas.

    Acumula líneas COMPLETAS hasta acercarse al límite; cuando la línea siguiente
    ya no entra, cierra el chunk. Así una línea como "- Plan Free: 1 proyecto..."
    nunca queda partida entre dos fragmentos (el chunking por palabras planas sí
    la partía, y el LLM terminaba respondiendo con información incompleta).

    El solape se mantiene arrastrando las últimas `overlap` palabras del chunk
    anterior al principio del siguiente, para no perder continuidad.

    Nota: si una sola línea ya supera `chunk_size`, se deja entera igual — se
    prefiere un chunk algo más grande antes que partir la información.
    """
    lineas = [ln.strip() for ln in texto.splitlines() if ln.strip()]
    if not lineas:
        return []

    chunks: list[str] = []
    actual: list[str] = []   # líneas del chunk que se está armando
    conteo = 0               # palabras acumuladas en `actual`

    for linea in lineas:
        n_palabras = len(linea.split())
        # Si sumar esta línea excede el tamaño y ya hay contenido, cerramos el
        # chunk actual antes de agregarla (nunca partimos la línea).
        if conteo + n_palabras > chunk_size and actual:
            chunks.append("\n".join(actual))
            solape = " ".join("\n".join(actual).split()[-overlap:]) if overlap else ""
            actual = [solape] if solape else []
            conteo = len(solape.split())
        actual.append(linea)
        conteo += n_palabras

    if actual:
        chunks.append("\n".join(actual))
    return chunks


# ─── Ingesta principal ────────────────────────────────────────────────────────
def main() -> None:
    # Selector de origen (diseño flexible): bucket si GCS_BUCKET está seteado,
    # carpeta local si no. El resto del pipeline (chunking, embeddings, Chroma)
    # es idéntico venga de donde venga el documento.
    if config.GCS_BUCKET:
        print(f"Leyendo documentos de Cloud Storage: gs://{config.GCS_BUCKET}")
        documentos = load_documents_gcs(config.GCS_BUCKET)
    else:
        print(f"Leyendo documentos de: {config.DOCS_DIR}")
        documentos = load_documents(config.DOCS_DIR)

    if not documentos:
        sys.exit(
            f"[ERROR] No se encontraron documentos legibles (.txt/.pdf) en "
            f"{config.DOCS_DIR}. Poné al menos un archivo y volvé a correr."
        )

    chunks: list[str] = []
    metadatas: list[dict] = []
    for nombre, texto in documentos:
        for i, fragmento in enumerate(
            chunk_text(texto, config.CHUNK_SIZE_WORDS, config.CHUNK_OVERLAP_WORDS)
        ):
            chunks.append(fragmento)
            metadatas.append({"fuente": nombre, "chunk": i})

    print(f"\nSe generaron {len(chunks)} chunks a partir de {len(documentos)} documento(s).")

    print(f"Cargando modelo de embeddings '{config.EMBEDDING_MODEL}'...")
    from sentence_transformers import SentenceTransformer

    modelo = SentenceTransformer(config.EMBEDDING_MODEL)

    print("Generando embeddings...")
    embeddings = modelo.encode(chunks, show_progress_bar=True).tolist()

    import chromadb

    print(f"\nGuardando en Chroma: {config.CHROMA_PERSIST_DIR}")
    client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)

    # Rebuild limpio: correr la ingesta dos veces no duplica los datos.
    try:
        client.delete_collection(config.COLLECTION_NAME)
        print(f"  Colección previa '{config.COLLECTION_NAME}' eliminada (rebuild limpio).")
    except Exception:
        pass

    coleccion = client.create_collection(config.COLLECTION_NAME)
    ids = [f"{m['fuente']}::{m['chunk']}" for m in metadatas]
    coleccion.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)

    print(f"\n[OK] Ingesta completa. La colección '{config.COLLECTION_NAME}' "
          f"tiene {coleccion.count()} chunks.")
