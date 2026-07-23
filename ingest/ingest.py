"""
ingest.py — Ingesta de documentos para el pipeline RAG.

Flujo:
    documentos (PDF/TXT)  ->  chunks  ->  embeddings  ->  Chroma (base vectorial)

Lee todos los documentos de la carpeta DOCS_DIR, los divide en fragmentos
(chunks) con solape, genera un embedding por cada chunk con sentence-transformers
y los persiste en una colección de Chroma en disco (CHROMA_PERSIST_DIR).

Se ejecuta de forma independiente:
    python ingest/ingest.py

No debe fallar en silencio: ante cualquier problema, corta con un mensaje claro.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# ─── Configuración ────────────────────────────────────────────────────────────
# Se lee del entorno (.env) con valores por defecto razonables.
load_dotenv()

DOCS_DIR = Path(os.getenv("DOCS_DIR", "./docs"))
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

# Nombre de la colección dentro de Chroma donde guardamos los vectores.
COLLECTION_NAME = "documentos"

# Modelo de embeddings. Multilingüe (50+ idiomas, español incluido), corre en
# CPU y genera vectores de 384 dimensiones. Se eligió multilingüe porque el
# contenido y las preguntas son en español: un modelo angloparlante discriminaba
# peor (ver bitácora, tuning del Sprint 2).
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# Tamaño de los chunks, medido en PALABRAS (no en caracteres, para no cortar
# palabras al medio). El solape hace que el final de un chunk se repita al
# principio del siguiente, así ninguna idea queda partida entre dos fragmentos.
# Chunks chicos (~1 sección c/u) para que cada embedding represente un solo tema.
CHUNK_SIZE_WORDS = 80
CHUNK_OVERLAP_WORDS = 15


# ─── Lectura de documentos ────────────────────────────────────────────────────
def read_txt(path: Path) -> str:
    """Lee un archivo de texto plano."""
    return path.read_text(encoding="utf-8")


def read_pdf(path: Path) -> str:
    """Extrae el texto de todas las páginas de un PDF."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    # Concatenamos el texto de cada página separado por saltos de línea.
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def load_documents(docs_dir: Path) -> list[tuple[str, str]]:
    """
    Lee todos los .txt y .pdf de docs_dir.

    Devuelve una lista de tuplas (nombre_archivo, texto). Si un archivo falla,
    avisa y sigue con el resto: un documento roto no debe tumbar toda la ingesta.
    """
    if not docs_dir.exists():
        sys.exit(f"[ERROR] La carpeta de documentos no existe: {docs_dir.resolve()}")

    documentos = []
    for path in sorted(docs_dir.iterdir()):
        suffix = path.suffix.lower()
        try:
            if suffix == ".txt":
                texto = read_txt(path)
            elif suffix == ".pdf":
                texto = read_pdf(path)
            else:
                continue  # ignoramos cualquier otro tipo de archivo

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
    Divide un texto en chunks de `chunk_size` palabras con `overlap` palabras
    de solape entre chunks consecutivos.

    Ejemplo con chunk_size=200 y overlap=30: el chunk 2 arranca en la palabra
    170, repitiendo las últimas 30 palabras del chunk 1.
    """
    palabras = texto.split()
    if not palabras:
        return []

    paso = chunk_size - overlap  # cuánto avanzamos entre chunk y chunk
    chunks = []
    for inicio in range(0, len(palabras), paso):
        fragmento = palabras[inicio:inicio + chunk_size]
        chunks.append(" ".join(fragmento))
        # Si este chunk ya llegó al final del texto, cortamos.
        if inicio + chunk_size >= len(palabras):
            break
    return chunks


# ─── Ingesta principal ────────────────────────────────────────────────────────
def main() -> None:
    print(f"Leyendo documentos de: {DOCS_DIR.resolve()}")
    documentos = load_documents(DOCS_DIR)

    if not documentos:
        sys.exit(
            f"[ERROR] No se encontraron documentos legibles (.txt/.pdf) en "
            f"{DOCS_DIR.resolve()}. Poné al menos un archivo y volvé a correr."
        )

    # Partimos cada documento en chunks, guardando de qué archivo vino cada uno.
    chunks: list[str] = []
    metadatas: list[dict] = []
    for nombre, texto in documentos:
        fragmentos = chunk_text(texto, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS)
        for i, fragmento in enumerate(fragmentos):
            chunks.append(fragmento)
            metadatas.append({"fuente": nombre, "chunk": i})

    print(f"\nSe generaron {len(chunks)} chunks a partir de {len(documentos)} documento(s).")

    # Cargamos el modelo de embeddings (la primera vez lo descarga de HuggingFace).
    print(f"Cargando modelo de embeddings '{EMBEDDING_MODEL}'...")
    from sentence_transformers import SentenceTransformer

    modelo = SentenceTransformer(EMBEDDING_MODEL)

    print("Generando embeddings (esto puede tardar unos segundos)...")
    embeddings = modelo.encode(chunks, show_progress_bar=True).tolist()

    # Conectamos a Chroma en disco. PersistentClient guarda todo en CHROMA_PERSIST_DIR.
    import chromadb

    print(f"\nGuardando en Chroma: {Path(CHROMA_PERSIST_DIR).resolve()}")
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    # Rebuild limpio: si la colección ya existe la borramos y la recreamos, para
    # que correr la ingesta dos veces no duplique los datos.
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"  Colección previa '{COLLECTION_NAME}' eliminada (rebuild limpio).")
    except Exception:
        pass  # no existía todavía; está perfecto

    coleccion = client.create_collection(COLLECTION_NAME)

    # IDs únicos y estables por chunk: nombre-del-archivo + índice.
    ids = [f"{m['fuente']}::{m['chunk']}" for m in metadatas]

    coleccion.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    total = coleccion.count()
    print(f"\n[OK] Ingesta completa. La colección '{COLLECTION_NAME}' tiene {total} chunks.")


if __name__ == "__main__":
    main()
