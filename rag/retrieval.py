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

ESCALA — el techo está MEDIDO, no estimado (`scripts/benchmark_escala.py`, con
embeddings aleatorios: rankear cuesta lo mismo con o sin significado).

    chunks   por consulta   arranque   RAM embeddings
     1.000        5,3 ms       69 ms          2,9 MB
     5.000       89,1 ms      679 ms         14,6 MB
    10.000      140,1 ms     1.466 ms        29,3 MB
    20.000      418,6 ms     4.562 ms        58,6 MB
    32.000      625,2 ms     4.978 ms        93,8 MB
    32.767        CRASH

Hay DOS techos y el útil llega mucho antes que el duro:

  · **~2.000 chunks** — ahí el costo de rankear iguala al de embeber la pregunta
    (~20 ms, constante, no depende del corpus). Por debajo, el tamaño del corpus
    es IRRELEVANTE para lo que siente el usuario; por encima, pasa a dominar. El
    corpus actual tiene 29 chunks, o sea que está 70× por debajo de que importe.
  · **32.766 chunks** — techo DURO: `.get()` sin límite trae todo en una consulta
    y choca contra SQLITE_MAX_VARIABLE_NUMBER (2^15 - 2). Bisecado: 32.766 anda,
    32.767 tira `InternalError`. `_corpus()` traduce ese error a algo legible.

El crecimiento es SUPERLINEAL (5× los datos → 17× el tiempo, de 1.000 a 5.000):
los embeddings dejan de entrar en la cache del procesador, y `_cos` es un bucle
de Python que llama a numpy una vez por vector en vez de una multiplicación
matricial. Ese bucle es el primer lugar donde mirar si alguna vez hace falta
correr el techo — antes de cambiar de vector store.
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
    except Exception as e:
        # `from e` y no `from None`: este `except` es amplio y también atrapa
        # fallos de filesystem. Suprimir la causa mostraría "corré la ingesta"
        # ante un permiso denegado o una base corrupta, y mandaría a arreglar lo
        # que no está roto. Se comprobó simulando un CI sin base: los errores
        # reales eran "Acceso denegado (os error 5)" y un fallo de bindings de
        # Chroma — ninguno de los dos se soluciona re-ingestando.
        raise RuntimeError(
            f"No existe la colección '{config.COLLECTION_NAME}'. "
            "Corré la ingesta primero: python scripts/run_ingest.py"
        ) from e


@lru_cache(maxsize=1)
def _corpus() -> dict:
    """
    Trae TODA la colección una sola vez: ids, textos, embeddings y metadatas.

    Es la base compartida del hybrid search: el semántico usa los embeddings y el
    léxico (BM25) usa los textos. Cachear evita releer Chroma en cada pregunta.
    """
    try:
        data = _coleccion().get(include=["documents", "embeddings", "metadatas"])
    except Exception as e:
        # `.get()` sin límite trae TODA la colección en una sola consulta, y ahí
        # choca contra SQLITE_MAX_VARIABLE_NUMBER. Bisecado (ver
        # `scripts/benchmark_escala.py`): 32.766 filas andan, 32.767 revientan.
        #
        # No se pagina de entrada a propósito: el corpus real tiene 29 chunks y
        # el tope está 1.130× más lejos, así que resolverlo por adelantado sería
        # complejidad especulativa. Lo que SÍ vale cinco líneas es que el choque
        # no se manifieste como `InternalError: too many SQL variables` en el
        # arranque de un contenedor — un error de base de datos que no dice ni
        # qué pasó ni qué hacer. Traducirlo cuesta esto y ahorra una noche.
        if "too many sql variables" not in str(e).lower():
            raise
        raise RuntimeError(
            "La colección superó las 32.766 filas y no entra en una sola "
            "consulta de Chroma (tope de SQLITE_MAX_VARIABLE_NUMBER). El "
            "retrieval carga el corpus ENTERO en memoria, así que este es su "
            "techo duro.\n"
            "  Arreglo mínimo: paginar el `.get()` de `_corpus()` (probado: "
            "60.000 filas de a 10.000 tardan 9,3 s).\n"
            "  Pero antes de eso, mirá si conviene: medido, a 5.000 chunks una "
            "consulta ya cuesta 89 ms contra los ~20 ms de embeber la pregunta, "
            "y a 20.000 son 419 ms. Pasado ese punto el problema no es cargar "
            "el corpus sino rankearlo en Python: ahí toca empujar la búsqueda al "
            "vector store. Ver `scripts/benchmark_escala.py`."
        ) from e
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


# ─── Modos de retrieval ───────────────────────────────────────────────────────
# Las tres etapas del pipeline, apilables, para poder MEDIR cuánto aporta cada una:
#   vector      → solo coseno. La línea de base.
#   hybrid      → + BM25 fusionado con RRF.
#   hybrid_mmr  → + reranking por diversidad. Es lo que corre en producción.
#
# Existen porque "el hybrid mejora el retrieval" era una creencia razonable sin
# un número al lado: el pipeline estaba cableado y no había forma de apagar una
# etapa para ver qué pasaba. Con esto, `eval/run_eval.py --modo X --solo-retrieval`
# produce la comparación entera SIN gastar un centavo ni una llamada al LLM —los
# embeddings y Chroma son locales—, así que se puede correr todas las veces que
# haga falta, incluso con la cuota diaria agotada.
MODOS = ("vector", "hybrid", "hybrid_mmr")

# El default es lo que está DESPLEGADO, y no se toca al agregar los modos. Un
# benchmark que de paso cambia el sistema medido no mide nada.
MODO_DEFAULT = "hybrid_mmr"


def _seleccionar(modo: str, q_emb, embs: list, sim: list[float],
                 bm_scores: list[float] | None, n_resultados: int) -> list[int]:
    """
    Elige qué índices del corpus se devuelven, según el modo.

    Recibe los vectores y scores YA calculados en vez de ir a buscarlos: así la
    política de selección queda separada del acceso a Chroma y se puede testear
    con tres vectores a mano, sin colección y sin modelo.

    `bm_scores` es `None` en modo `vector`, y eso es a propósito —ver `search()`.
    """
    if modo not in MODOS:
        raise ValueError(
            f"Modo de retrieval desconocido: {modo!r}. "
            f"Soportados: {', '.join(MODOS)}"
        )

    n_total = len(embs)
    n = min(n_resultados, n_total)
    rank_sem = _ranking_por_score(sim, descendente=True)

    if modo == "vector":
        return rank_sem[:n]

    # Señal léxica fusionada por RANGO (RRF): combina BM25 y coseno sin tener que
    # normalizar dos magnitudes incompatibles.
    rank_lex = _ranking_por_score(list(bm_scores), descendente=True)
    fusion = _rrf([rank_sem, rank_lex])
    por_fusion = sorted(fusion, key=lambda i: fusion[i], reverse=True)

    if modo == "hybrid":
        return por_fusion[:n]

    # Pool más grande que N para que MMR tenga entre qué elegir al diversificar.
    n_pool = min(max(n * config.MMR_POOL_FACTOR, n), n_total)
    candidatos = por_fusion[:n_pool]

    # La relevancia que usa MMR es la FUSIONADA, no el coseno: si no, todo el
    # trabajo del hybrid se pierde en el último paso y BM25 queda de adorno.
    embs_cand = [embs[i] for i in candidatos]
    relevancia = _normalizar([fusion[i] for i in candidatos])
    return [candidatos[j] for j in
            _mmr(q_emb, embs_cand, n, config.MMR_LAMBDA, relevancia)]


def search(pregunta: str, n_resultados: int = config.RETRIEVAL_N_RESULTS,
           modo: str = MODO_DEFAULT) -> list[dict]:
    """
    Devuelve los `n_resultados` chunks más relevantes y DIVERSOS para `pregunta`,
    combinando búsqueda semántica y léxica (BM25) vía RRF, y reordenando con MMR.

    Cada resultado: {texto, fuente, chunk, distancia, similitud}. `similitud` es
    el coseno (0..1) con la pregunta; lo usa el umbral de relevancia y el panel
    de transparencia del frontend. Se calcula SIEMPRE, en todos los modos: el
    umbral tiene que seguir funcionando igual sea cual sea la selección.

    `modo` es una herramienta de medición (ver MODOS). El default es producción.
    """
    corpus = _corpus()
    n_total = len(corpus["ids"])
    if n_total == 0:
        return []

    q_emb = np.asarray(_modelo().encode(pregunta), dtype=float)

    # Señal semántica: coseno de la pregunta contra cada chunk.
    sim = [_cos(q_emb, e) for e in corpus["embs"]]

    # El BM25 se construye SOLO si el modo lo va a usar. No es una micro-optimización:
    # el modo `vector` es la fila de referencia de la tabla comparativa, y si pagara
    # el costo del índice léxico para después descartarlo, la columna de latencia
    # estaría midiendo el hybrid en las tres filas.
    bm_scores = None if modo == "vector" else _bm25().get_scores(_tokenizar(pregunta))

    elegidos = _seleccionar(modo, q_emb, corpus["embs"], sim, bm_scores, n_resultados)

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
