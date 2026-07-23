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


def read_pdf(path: Path) -> str:
    """Extrae el texto de todas las páginas de un PDF."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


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


# ─── Chunking ─────────────────────────────────────────────────────────────────
def chunk_text(texto: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Divide un texto en chunks de `chunk_size` palabras con `overlap` de solape.

    El solape hace que el final de un chunk se repita al principio del siguiente,
    así ninguna idea queda partida entre dos fragmentos.
    """
    palabras = texto.split()
    if not palabras:
        return []

    paso = chunk_size - overlap
    chunks = []
    for inicio in range(0, len(palabras), paso):
        chunks.append(" ".join(palabras[inicio:inicio + chunk_size]))
        if inicio + chunk_size >= len(palabras):
            break
    return chunks


# ─── Ingesta principal ────────────────────────────────────────────────────────
def main() -> None:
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
