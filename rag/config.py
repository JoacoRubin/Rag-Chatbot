"""
config.py — Configuración central del pipeline RAG.

Único lugar donde viven los parámetros compartidos por la ingesta, el retrieval
y la generación. Antes estaban duplicados en ingest.py y query.py; al aparecer
el tercer consumidor (generation.py) se centralizan acá — regla de tres.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Raíz del proyecto = la carpeta que contiene al paquete `rag/`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Cargamos el .env del proyecto con ruta EXPLÍCITA. Así funciona sin importar
# desde qué carpeta se ejecute el script (evita el bug de `load_dotenv()` a secas,
# que busca el .env relativo al script y no al proyecto).
load_dotenv(PROJECT_ROOT / ".env")


def _resolver(ruta: str) -> Path:
    """Resuelve una ruta relativa contra la raíz del proyecto (no contra el cwd)."""
    p = Path(ruta)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


# ─── Rutas ────────────────────────────────────────────────────────────────────
DOCS_DIR = _resolver(os.getenv("DOCS_DIR", "docs"))
CHROMA_PERSIST_DIR = str(_resolver(os.getenv("CHROMA_PERSIST_DIR", "chroma_db")))

# Origen de documentos (Camino B — Cloud Storage). Si GCS_BUCKET tiene valor,
# la ingesta lee los documentos de ese bucket; si está vacío, lee de DOCS_DIR
# (local). Así se desarrolla gratis en local y se usa el bucket en el deploy,
# sin cambiar una línea de código: solo cambia una variable de entorno.
GCS_BUCKET = os.getenv("GCS_BUCKET", "").strip()

# ─── Base vectorial ───────────────────────────────────────────────────────────
COLLECTION_NAME = "documentos"

# ─── Embeddings ───────────────────────────────────────────────────────────────
# Multilingüe (español incluido), 384 dims, corre en CPU. DEBE ser el mismo
# modelo en la ingesta y en el retrieval, o los vectores no serían comparables.
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# ─── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE_WORDS = 80
CHUNK_OVERLAP_WORDS = 15

# ─── Retrieval ────────────────────────────────────────────────────────────────
# Cuántos chunks trae la búsqueda semántica por pregunta. Es el balance entre
# cobertura y ruido: pocos chunks pierden contexto (una pregunta multi-tema puede
# quedar incompleta), demasiados meten fragmentos irrelevantes que confunden al
# LLM y gastan tokens. 5 es el punto medio recomendado (ver whitepaper del corpus).
RETRIEVAL_N_RESULTS = 5

# ─── LLM (Google Gemini, tier gratis) ─────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# Alias '-latest': apunta siempre al flash-lite actual, así no se jubila de golpe
# como los modelos de versión fija (ver bitácora, Sprint 3).
GEMINI_MODEL = "gemini-flash-lite-latest"
