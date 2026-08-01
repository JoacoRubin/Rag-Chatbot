"""
ingest.py — Ingesta de documentos para el pipeline RAG.

Flujo:  documentos (PDF/TXT) -> chunks -> embeddings -> Chroma

Lee todos los documentos de config.DOCS_DIR, los divide en fragmentos con solape,
genera un embedding por chunk con sentence-transformers y los persiste en una
colección de Chroma en disco. No debe fallar en silencio.
"""
import re
import sys
from pathlib import Path

from . import config

# Una línea de solo '=' es una regla que envuelve un título de sección.
_REGLA = re.compile(r"^=+$")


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


def _bloques(texto: str) -> list[str]:
    """
    Divide el texto en BLOQUES: grupos de líneas separados por líneas en blanco.

    Un bloque es una unidad semántica (un párrafo, una entrada P:/R: del FAQ, un
    ítem de lista con su encabezado). Las líneas en blanco son la señal natural de
    "acá termina un tema y empieza otro".
    """
    bloques: list[str] = []
    actual: list[str] = []
    for linea in texto.splitlines():
        if linea.strip():
            actual.append(linea.strip())
        elif actual:
            bloques.append("\n".join(actual))
            actual = []
    if actual:
        bloques.append("\n".join(actual))
    return bloques


def chunk_document(texto: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Chunking consciente de estructura: empaqueta BLOQUES completos hasta el límite.

    A diferencia de chunk_text (que empaqueta línea por línea), acá la unidad
    mínima es el bloque: nunca se mezcla parte de dos bloques en un corte
    arbitrario, así una pregunta queda con su respuesta y un título con su cuerpo.
    Si un solo bloque ya excede `chunk_size`, se sub-divide con chunk_text (que
    parte por líneas con solape) — es el único caso en que un bloque se rompe.
    """
    chunks: list[str] = []
    actual: list[str] = []   # bloques del chunk en construcción
    conteo = 0               # palabras acumuladas

    for bloque in _bloques(texto):
        n_palabras = len(bloque.split())

        # Bloque más grande que el límite: cerramos lo acumulado y lo sub-dividimos.
        if n_palabras > chunk_size:
            if actual:
                chunks.append("\n\n".join(actual))
                actual, conteo = [], 0
            chunks.extend(chunk_text(bloque, chunk_size, overlap))
            continue

        # Si sumar este bloque excede el tamaño y ya hay contenido, cerramos antes.
        if conteo + n_palabras > chunk_size and actual:
            chunks.append("\n\n".join(actual))
            actual, conteo = [], 0

        actual.append(bloque)
        conteo += n_palabras

    if actual:
        chunks.append("\n\n".join(actual))
    return chunks


def _es_encabezado(bloque: str) -> bool:
    """Un bloque es encabezado de sección si contiene una línea de regla (===)."""
    return any(_REGLA.match(ln.strip()) for ln in bloque.splitlines())


def _titulo_seccion(bloque: str) -> str | None:
    """Extrae el título de un bloque-encabezado: sus líneas que NO son la regla."""
    titulo = [ln.strip() for ln in bloque.splitlines()
              if ln.strip() and not _REGLA.match(ln.strip())]
    return " ".join(titulo) if titulo else None


def chunk_document_estructurado(texto: str, chunk_size: int, overlap: int,
                                min_words: int = 0) -> list[dict]:
    """
    Como chunk_document, pero además ETIQUETA cada chunk con su sección y descarta
    las líneas de regla (===) que hoy ensucian el índice.

    Devuelve [{"texto": str, "seccion": str | None}]. Nunca mezcla contenido de dos
    secciones distintas: al cruzar un encabezado, cierra el chunk en construcción.

    `min_words` evita las COLAS HUÉRFANAS: cuando al cerrar una sección el último
    chunk queda por debajo de ese mínimo, se pega al chunk anterior de LA MISMA
    sección. Sale de un fallo medido, no de una intuición — la sección de plazos
    de entrega se partía en 60 + 22 palabras, y ese fragmento de 22 decía:

        "Los plazos se cuentan sobre productos en stock. Los muebles fabricados a
         medida se entregan una vez terminada la producción (30 a 45 días hábiles)."

    Es un MATIZ del bloque anterior: separado no se sostiene. Sin el contexto de
    arriba casi no tiene señal propia, así que rankeaba 9º con una ventana de 5 y
    la pregunta por el plazo de un mueble a medida nunca lo recuperaba. El LLM
    respondía que las fuentes no lo detallaban, que era LA VERDAD, y el juez lo
    reprobaba. Subir la ventana a 8 no lo arreglaba: el problema nunca fue cuántos
    chunks se traen sino que el dato vivía en uno que no se sostenía solo.
    """
    resultado: list[dict] = []
    seccion: str | None = None
    actual: list[str] = []
    conteo = 0

    def _cerrar(fin_de_seccion: bool = False) -> None:
        nonlocal actual, conteo
        if not actual:
            return
        texto_chunk = "\n\n".join(actual)
        # Solo al cerrar la SECCIÓN: un chunk corto en el medio va a recibir más
        # bloques enseguida, no está huérfano. Huérfano es el que ya no va a
        # crecer más. Y se pega al anterior únicamente si comparte sección: unir
        # dos secciones en un chunk es justo lo que este chunking evita.
        if (fin_de_seccion and min_words and len(texto_chunk.split()) < min_words
                and resultado and resultado[-1]["seccion"] == seccion):
            resultado[-1]["texto"] += "\n\n" + texto_chunk
        else:
            resultado.append({"texto": texto_chunk, "seccion": seccion})
        actual, conteo = [], 0

    for bloque in _bloques(texto):
        if _es_encabezado(bloque):
            _cerrar(fin_de_seccion=True)    # no cruzamos secciones
            seccion = _titulo_seccion(bloque) or seccion
            continue

        n_palabras = len(bloque.split())
        if n_palabras > chunk_size:         # bloque gigante → sub-dividir por líneas
            _cerrar()
            resultado.extend({"texto": sub, "seccion": seccion}
                             for sub in chunk_text(bloque, chunk_size, overlap))
            continue

        if conteo + n_palabras > chunk_size and actual:
            _cerrar()
        actual.append(bloque)
        conteo += n_palabras

    _cerrar(fin_de_seccion=True)            # el final del documento cierra sección
    return resultado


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
        for i, frag in enumerate(
            chunk_document_estructurado(texto, config.CHUNK_SIZE_WORDS,
                                        config.CHUNK_OVERLAP_WORDS,
                                        config.CHUNK_MIN_WORDS)
        ):
            chunks.append(frag["texto"])
            # Chroma no acepta None en metadata → sección vacía como "".
            metadatas.append({
                "fuente": nombre,
                "chunk": i,
                "seccion": frag["seccion"] or "",
                "n_palabras": len(frag["texto"].split()),
            })

    print(f"\nSe generaron {len(chunks)} chunks a partir de {len(documentos)} documento(s).")

    print(f"Cargando modelo de embeddings '{config.EMBEDDING_MODEL}' (ONNX)...")
    from . import embeddings as encoder

    # `vectores`, no `embeddings`: el módulo se llama así y la variable lo taparía
    # justo en el archivo que lo usa.
    print("Generando embeddings...")
    vectores = encoder.encode(chunks).tolist()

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
    coleccion.add(ids=ids, documents=chunks, embeddings=vectores, metadatas=metadatas)

    print(f"\n[OK] Ingesta completa. La colección '{config.COLLECTION_NAME}' "
          f"tiene {coleccion.count()} chunks.")
