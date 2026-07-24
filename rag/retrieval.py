"""
retrieval.py — Búsqueda semántica sobre la base vectorial de Chroma.

Reutilizable: lo usan el script de prueba (scripts/query.py) y la generación
(generation.py). El modelo y la colección se cargan una sola vez (lru_cache),
clave para que la API no los recargue en cada pregunta.
"""
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from . import config


@lru_cache(maxsize=1)
def _modelo() -> SentenceTransformer:
    """Carga el modelo de embeddings una sola vez."""
    return SentenceTransformer(config.EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _coleccion():
    """Abre la colección de Chroma una sola vez."""
    client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
    try:
        return client.get_collection(config.COLLECTION_NAME)
    except Exception:
        raise RuntimeError(
            f"No existe la colección '{config.COLLECTION_NAME}'. "
            f"Corré la ingesta primero: python scripts/run_ingest.py"
        )


def search(pregunta: str, n_resultados: int = config.RETRIEVAL_N_RESULTS) -> list[dict]:
    """
    Devuelve los `n_resultados` chunks más cercanos a `pregunta`.

    Cada resultado es un dict: {texto, fuente, chunk, distancia}.
    La pregunta se embebe con el MISMO modelo que la ingesta (ver config).
    """
    embedding = _modelo().encode(pregunta).tolist()
    r = _coleccion().query(query_embeddings=[embedding], n_results=n_resultados)
    return [
        {"texto": doc, "fuente": meta["fuente"], "chunk": meta["chunk"], "distancia": dist}
        for doc, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])
    ]
