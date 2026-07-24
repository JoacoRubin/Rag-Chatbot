"""
run_eval.py — Corre el golden set contra el RAG y reporta las métricas.

Uso:
    .venv/Scripts/python.exe eval/run_eval.py

Requisitos:
  - La colección tiene que estar ingestada (scripts/run_ingest.py).
  - GEMINI_API_KEY en el .env.

OJO (costo): hace UNA llamada real a Gemini por pregunta del golden set → consume
cuota gratis. Iterá el golden set en local; corré esto solo cuando quieras medir.
"""
import sys
from pathlib import Path

import yaml

# Raíz del proyecto en el path para importar `eval` como paquete al correr suelto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import metrics          # noqa: E402
from rag import generation, retrieval  # noqa: E402


def cargar_golden(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["casos"]


def main() -> None:
    casos = cargar_golden(Path(__file__).parent / "golden_set.yaml")
    modelo = retrieval._modelo()   # el MISMO modelo de embeddings del pipeline

    hits: list[bool] = []
    sims: list[float] = []

    print(f"Evaluando {len(casos)} casos...\n")
    for caso in casos:
        pregunta = caso["pregunta"]
        fuente_esperada = caso.get("fuente_esperada")
        esperada = caso["respuesta_esperada"]

        r = generation.answer(pregunta)
        fuentes = [s["fuente"] for s in r["sources"]]

        hit = metrics.retrieval_hit(fuentes, fuente_esperada)
        sim = metrics.cosine_similarity(modelo.encode(r["answer"]), modelo.encode(esperada))
        hits.append(hit)
        sims.append(sim)

        marca = "HIT " if hit else "MISS"
        print(f"[{marca}] sim={sim:.2f}  {pregunta}")

    print("\n== RESUMEN ==")
    for clave, valor in metrics.resumen(hits, sims).items():
        print(f"  {clave}: {valor}")


if __name__ == "__main__":
    main()
