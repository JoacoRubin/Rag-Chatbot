"""
retrieval.py — Búsqueda HÍBRIDA (semántica + léxica) sobre la colección de Chroma.

Combina dos señales que se complementan:
  - Semántica (embeddings + coseno): entiende el SIGNIFICADO, tolera sinónimos.
  - Léxica (BM25): matchea PALABRAS EXACTAS — nombres/códigos de producto,
    números de modelo — donde la semántica sola falla.

Se fusionan con Reciprocal Rank Fusion (RRF): combina por RANGO, no por score
crudo, así no hay que normalizar magnitudes incompatibles (BM25 vs coseno).
Después, MMR reordena por diversidad. Todo cacheado (lru_cache) para no recargar
modelo/colección/índice en cada pregunta.

Nota de escala: a nivel portfolio (cientos de chunks) cargar toda la colección en
memoria y rankearla en Python es barato y da control total. A gran escala
convendría empujar el hybrid al vector store (o un índice BM25 dedicado).
"""
import hashlib
import re
from functools import lru_cache

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi

from . import config, embeddings


@lru_cache(maxsize=1)
def _modelo():
    """
    El encoder de embeddings. Se conserva el nombre y la interfaz `.encode()`
    porque `eval/run_eval.py` lo usa para medir similitud entre respuestas: el
    motor cambió de sentence-transformers a ONNX, el contrato no.
    """
    return embeddings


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


@lru_cache(maxsize=1)
def _corpus() -> dict:
    """
    Trae TODA la colección una sola vez: ids, textos, embeddings y metadatas.

    Es la base compartida del hybrid search: el semántico usa los embeddings y el
    léxico (BM25) usa los textos. Cachear evita releer Chroma en cada pregunta.
    """
    data = _coleccion().get(include=["documents", "embeddings", "metadatas"])
    return {
        "ids": data["ids"],
        "docs": data["documents"],
        "embs": [np.asarray(e, dtype=float) for e in data["embeddings"]],
        "metas": data["metadatas"],
    }


@lru_cache(maxsize=1)
def huella_corpus() -> str:
    """
    Hash corto del corpus indexado (ids + textos).

    Lo usa la clave del cache de respuestas. Sin esto, una respuesta cacheada
    sigue sirviéndose aunque los documentos hayan cambiado: el cache estaría
    mintiendo sobre una fuente que ya no existe. La clave tiene que nombrar TODO
    aquello de lo que depende la respuesta, y el corpus es una de esas cosas.
    """
    corpus = _corpus()
    material = "|".join(corpus["ids"]) + "|" + "|".join(corpus["docs"])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]


def _tokenizar(texto: str) -> list[str]:
    """Tokenización simple para BM25: minúsculas + palabras (letras/números)."""
    return re.findall(r"\w+", texto.lower())


@lru_cache(maxsize=1)
def _bm25() -> BM25Okapi:
    """Índice BM25 construido una sola vez sobre los textos de la colección."""
    return BM25Okapi([_tokenizar(d) for d in _corpus()["docs"]])


def _ranking_por_score(scores, descendente: bool = True) -> list[int]:
    """Devuelve los índices ordenados por su score."""
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=descendente)


def _rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """
    Reciprocal Rank Fusion: fusiona varias listas rankeadas (de índices) en un
    único score por índice. Usa el RANGO (posición), no el score crudo — por eso
    combina BM25 y coseno sin normalizar. `k` amortigua el peso de los primeros
    puestos (60 es el valor clásico del paper).
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rango, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rango)
    return scores


def search(pregunta: str, n_resultados: int = config.RETRIEVAL_N_RESULTS) -> list[dict]:
    """
    Devuelve los `n_resultados` chunks más relevantes y DIVERSOS para `pregunta`,
    combinando búsqueda semántica y léxica (BM25) vía RRF, y reordenando con MMR.

    Cada resultado: {texto, fuente, chunk, distancia, similitud}. `similitud` es
    el coseno (0..1) con la pregunta; lo usa el umbral de relevancia y el panel
    de transparencia del frontend.
    """
    corpus = _corpus()
    n_total = len(corpus["ids"])
    if n_total == 0:
        return []

    q_emb = np.asarray(_modelo().encode(pregunta), dtype=float)

    # Señal semántica: coseno de la pregunta contra cada chunk.
    sim = [_cos(q_emb, e) for e in corpus["embs"]]
    rank_sem = _ranking_por_score(sim, descendente=True)

    # Señal léxica: BM25 (keywords exactas).
    bm_scores = _bm25().get_scores(_tokenizar(pregunta))
    rank_lex = _ranking_por_score(list(bm_scores), descendente=True)

    # Fusión híbrida → pool de candidatos (más grande que N para que MMR diversifique).
    fusion = _rrf([rank_sem, rank_lex])
    n_pool = min(max(n_resultados * config.MMR_POOL_FACTOR, n_resultados), n_total)
    candidatos = sorted(fusion, key=lambda i: fusion[i], reverse=True)[:n_pool]

    # MMR sobre los candidatos para penalizar redundancia (diversidad de temas).
    # La relevancia que usa MMR es la FUSIONADA, no el coseno: si no, todo el
    # trabajo del hybrid se pierde en el último paso y BM25 queda de adorno.
    embs_cand = [corpus["embs"][i] for i in candidatos]
    relevancia = _normalizar([fusion[i] for i in candidatos])
    elegidos = [candidatos[j] for j in
                _mmr(q_emb, embs_cand, n_resultados, config.MMR_LAMBDA, relevancia)]

    return [
        {
            "texto": corpus["docs"][i],
            "fuente": corpus["metas"][i]["fuente"],
            "chunk": corpus["metas"][i]["chunk"],
            "seccion": corpus["metas"][i].get("seccion", ""),
            "distancia": 1.0 - sim[i],   # distancia coseno (compat con el frontend)
            "similitud": sim[i],
        }
        for i in elegidos
    ]


def _cos(a, b) -> float:
    """Similitud coseno entre dos vectores."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def _normalizar(valores: list[float]) -> list[float]:
    """
    Lleva una lista a [0, 1] por min-max.

    Hace falta para que MMR pueda mezclar dos magnitudes incompatibles: los
    scores de RRF son diminutos (1/(60+rango) ≈ 0.016) y la redundancia es un
    coseno que llega a 1. Sin normalizar, el término de diversidad aplasta al de
    relevancia y `lambda_` deja de significar lo que dice significar.
    """
    if not valores:
        return []
    lo, hi = min(valores), max(valores)
    if hi - lo < 1e-12:
        return [1.0] * len(valores)
    return [(v - lo) / (hi - lo) for v in valores]


def _mmr(query_emb, doc_embs: list, n: int, lambda_: float,
         relevancia: list[float] | None = None) -> list[int]:
    """
    Maximal Marginal Relevance: elige `n` índices balanceando relevancia a la
    query (peso `lambda_`) contra la redundancia respecto de lo ya elegido.

    `relevancia` es el score FUSIONADO del hybrid (RRF), ya normalizado. Si no se
    pasa, se cae al coseno — y ahí está el bug que esto arregla: `search()`
    calculaba la fusión para armar el pool y después la tiraba, porque MMR
    reordenaba por coseno crudo. La señal léxica de BM25 no llegaba a la
    selección final: solo decidía quién entraba al pool, o sea casi nada con un
    corpus chico. Medido: un chunk 1º en BM25 y 1º en RRF quedaba afuera de los
    resultados — justamente el caso que justifica tener hybrid search.
    """
    sim_q = relevancia if relevancia is not None else [_cos(query_emb, d) for d in doc_embs]
    elegidos: list[int] = []
    restantes = list(range(len(doc_embs)))

    while restantes and len(elegidos) < n:
        if not elegidos:
            mejor = max(restantes, key=lambda i: sim_q[i])
        else:
            def score(i: int) -> float:
                redundancia = max(_cos(doc_embs[i], doc_embs[j]) for j in elegidos)
                return lambda_ * sim_q[i] - (1 - lambda_) * redundancia
            mejor = max(restantes, key=score)
        elegidos.append(mejor)
        restantes.remove(mejor)
    return elegidos
