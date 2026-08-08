"""
benchmark_escala.py — ¿Hasta dónde aguanta el retrieval en memoria?

Por qué existe. `rag/retrieval.py` admite su propio límite en el encabezado:

    "Nota de escala: a nivel portfolio (cientos de chunks) cargar toda la
    colección en memoria y rankearla en Python es barato y da control total. A
    gran escala convendría empujar el hybrid al vector store."

Eso está bien dicho pero no dice NADA accionable: "a gran escala" no es un
número. Este script lo convierte en uno. La pregunta que contesta no es "¿esto
escala?" (no, obviamente) sino **"¿a partir de cuántos chunks deja de servir, y
qué es lo primero que se rompe?"** — que es la única versión de la pregunta que
sirve para decidir algo.

CÓMO se mide, y por qué es legítimo hacerlo así: se usan embeddings ALEATORIOS de
384 dimensiones, no embeddings reales. Un vector aleatorio cuesta exactamente lo
mismo de rankear que uno con significado —el coseno son las mismas operaciones—,
y generar 50.000 embeddings de verdad tomaría ~20 minutos de CPU para medir algo
que no depende del contenido. Lo que este script NO mide, entonces, es la CALIDAD
del retrieval a escala (eso necesita un corpus real y un golden set); mide su
COSTO. Son dos preguntas distintas y esta es la del costo.

Cero cuota, cero costo: no toca Gemini ni descarga nada. Escribe una base de
Chroma temporal que borra al terminar.

Uso:
    python scripts/benchmark_escala.py
    python scripts/benchmark_escala.py --tamanos 1000,10000,50000
"""
import argparse
import random
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import retrieval  # noqa: E402

DIMENSIONES = 384          # las del modelo (paraphrase-multilingual-MiniLM-L12-v2)
PALABRAS_POR_CHUNK = 80    # config.CHUNK_SIZE_WORDS
TAMANOS = (1_000, 5_000, 20_000, 50_000)

# Vocabulario chico a propósito: BM25 tarda distinto según cuántos términos únicos
# haya, y un vocabulario realista de dominio (una mueblería) tiene cientos de
# palabras, no cientos de miles.
VOCABULARIO = [
    "mesa", "silla", "sillon", "ropero", "estante", "madera", "nogal", "roble",
    "tapizado", "lino", "envio", "entrega", "garantia", "plazo", "habiles",
    "showroom", "medida", "artesanal", "acabado", "natural", "patas", "cajones",
    "gratis", "interior", "caba", "devolucion", "cambio", "stock", "fabricacion",
    "mantenimiento", "humedad", "limpieza", "pano", "cuidado", "barniz",
]


def _texto_sintetico(rng: random.Random) -> str:
    return " ".join(rng.choice(VOCABULARIO) for _ in range(PALABRAS_POR_CHUNK))


def _cronometrar(fn, repeticiones: int = 5) -> float:
    """Mínimo de N corridas, en ms. El ruido del SO solo suma, nunca resta."""
    mejor = float("inf")
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        fn()
        mejor = min(mejor, (time.perf_counter() - t0) * 1000)
    return mejor


def _construir_coleccion(carpeta: Path, n: int, rng: random.Random):
    """Una colección de Chroma con `n` chunks y embeddings aleatorios."""
    cliente = chromadb.PersistentClient(path=str(carpeta))
    col = cliente.get_or_create_collection(f"escala-{n}")
    lote = 5_000
    for inicio in range(0, n, lote):
        fin = min(inicio + lote, n)
        col.add(
            ids=[f"c{i}" for i in range(inicio, fin)],
            documents=[_texto_sintetico(rng) for _ in range(inicio, fin)],
            embeddings=[np.random.rand(DIMENSIONES).tolist()
                        for _ in range(inicio, fin)],
            metadatas=[{"fuente": f"doc{i % 50}.txt", "chunk": i,
                        "seccion": f"seccion{i % 12}"} for i in range(inicio, fin)],
        )
    return col


def medir(n: int, carpeta: Path) -> dict:
    rng = random.Random(42)
    col = _construir_coleccion(carpeta, n, rng)

    # ── ARRANQUE: lo que paga el precalentado una vez por instancia ───────────
    t0 = time.perf_counter()
    data = col.get(include=["documents", "embeddings", "metadatas"])
    ms_get = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    embs = [np.asarray(e, dtype=float) for e in data["embeddings"]]
    ms_convertir = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    bm25 = BM25Okapi([retrieval._tokenizar(d) for d in data["documents"]])
    ms_bm25 = (time.perf_counter() - t0) * 1000

    # Memoria de los embeddings ya convertidos. float64 (8 bytes) porque
    # `_corpus()` hace `dtype=float`, que en numpy es float64 y no float32.
    mb_embs = n * DIMENSIONES * 8 / 1024 / 1024

    # ── POR CONSULTA: lo que paga cada visitante ─────────────────────────────
    consultas = [" ".join(rng.choice(VOCABULARIO) for _ in range(8))
                 for _ in range(5)]
    cosenos, bm_scores, seleccion = [], [], {m: [] for m in retrieval.MODOS}
    for q in consultas:
        q_emb = np.random.rand(DIMENSIONES)
        cosenos.append(_cronometrar(
            lambda qe=q_emb: [retrieval._cos(qe, e) for e in embs]))
        bm_scores.append(_cronometrar(
            lambda qq=q: bm25.get_scores(retrieval._tokenizar(qq))))

        sim = [retrieval._cos(q_emb, e) for e in embs]
        puntajes = bm25.get_scores(retrieval._tokenizar(q))
        for modo in retrieval.MODOS:
            sc = None if modo == "vector" else puntajes
            seleccion[modo].append(_cronometrar(
                lambda m=modo, s=sc, qe=q_emb, si=sim: retrieval._seleccionar(
                    m, qe, embs, si, s, 5)))

    mediana = statistics.median
    return {
        "n": n,
        "arranque_ms": ms_get + ms_convertir + ms_bm25,
        "get_ms": ms_get,
        "convertir_ms": ms_convertir,
        "bm25_build_ms": ms_bm25,
        "mb_embeddings": mb_embs,
        "coseno_ms": mediana(cosenos),
        "bm25_scores_ms": mediana(bm_scores),
        "seleccion_ms": {m: mediana(v) for m, v in seleccion.items()},
        "consulta_ms": (mediana(cosenos) + mediana(bm_scores)
                        + mediana(seleccion["hybrid_mmr"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mide el techo de escala del retrieval en memoria.")
    parser.add_argument("--tamanos", default=",".join(str(t) for t in TAMANOS),
                        help="Cantidades de chunks a medir, separadas por comas.")
    args = parser.parse_args()
    tamanos = [int(t) for t in args.tamanos.split(",")]

    carpeta = Path(tempfile.mkdtemp(prefix="bench-escala-"))
    filas = []
    try:
        for n in tamanos:
            print(f"  midiendo {n:,} chunks...", flush=True)
            filas.append(medir(n, carpeta))
    finally:
        shutil.rmtree(carpeta, ignore_errors=True)

    print("\n== ARRANQUE (una vez por instancia; lo paga el precalentado) ==\n")
    print(f"  {'chunks':>8} {'Chroma.get':>11} {'a numpy':>10} {'BM25':>10} "
          f"{'TOTAL':>10} {'RAM embs':>10}")
    print("  " + "─" * 64)
    for f in filas:
        print(f"  {f['n']:>8,} {f['get_ms']:>9.0f}ms {f['convertir_ms']:>8.0f}ms "
              f"{f['bm25_build_ms']:>8.0f}ms {f['arranque_ms']:>8.0f}ms "
              f"{f['mb_embeddings']:>8.1f}MB")

    print("\n== POR CONSULTA (lo paga cada visitante) ==\n")
    print(f"  {'chunks':>8} {'coseno':>10} {'BM25':>10} {'MMR':>10} {'TOTAL':>10}")
    print("  " + "─" * 54)
    for f in filas:
        print(f"  {f['n']:>8,} {f['coseno_ms']:>8.1f}ms {f['bm25_scores_ms']:>8.1f}ms "
              f"{f['seleccion_ms']['hybrid_mmr']:>8.1f}ms {f['consulta_ms']:>8.1f}ms")

    # Referencia contra la que se compara todo: el encode de la pregunta, que es
    # constante (no depende del corpus) y hoy domina la consulta.
    print("\n  Referencia: embeber la pregunta cuesta ~17-25 ms y NO depende del")
    print("  corpus. Mientras la columna TOTAL esté por debajo de eso, el tamaño")
    print("  del corpus es irrelevante para la latencia que siente el usuario.")


if __name__ == "__main__":
    main()
