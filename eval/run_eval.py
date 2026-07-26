"""
run_eval.py — Corre el golden set contra el RAG y reporta las métricas.

Uso:
    .venv/Scripts/python.exe eval/run_eval.py
    .venv/Scripts/python.exe eval/run_eval.py --judge    # + LLM-as-judge

Requisitos:
  - La colección tiene que estar ingestada (scripts/run_ingest.py).
  - GEMINI_API_KEY en el .env.

OJO (costo): hace UNA llamada real a Gemini por pregunta del golden set → consume
cuota gratis. Con --judge son DOS por pregunta (la del RAG + la del juez). Iterá
el golden set en local; corré esto solo cuando quieras medir.
"""
import argparse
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
    parser = argparse.ArgumentParser(description="Evalúa el RAG contra el golden set.")
    parser.add_argument(
        "--judge", action="store_true",
        help="Además del coseno, juzga cada respuesta con un LLM (duplica la cuota).",
    )
    args = parser.parse_args()

    casos = cargar_golden(Path(__file__).parent / "golden_set.yaml")
    modelo = retrieval._modelo()   # el MISMO modelo de embeddings del pipeline

    hits: list[bool] = []
    sims: list[float] = []
    puntajes: list[float] = []

    print(f"Evaluando {len(casos)} casos{' (con juez LLM)' if args.judge else ''}...\n")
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
        tipo = "[neg]" if fuente_esperada is None else "     "
        linea = f"[{marca}]{tipo} sim={sim:.2f}"

        if args.judge:
            from eval import judge          # import perezoso: solo si se pide
            v = judge.evaluar(pregunta, esperada, r["answer"])
            puntajes.append(v["puntaje"])
            linea += f"  juez={v['veredicto']:<11}"

        print(f"{linea}  {pregunta}")
        if args.judge and v["veredicto"] != "CORRECTA":
            print(f"           ↳ {v['motivo']}")

    print("\n== RESUMEN ==")
    reporte = metrics.resumen(hits, sims)
    if args.judge:
        reporte["juez_puntaje_promedio"] = round(sum(puntajes) / len(puntajes), 3)
        reporte["juez_correctas"] = f"{puntajes.count(1.0)}/{len(puntajes)}"
    for clave, valor in reporte.items():
        print(f"  {clave}: {valor}")

    # Nota metodológica: los casos [neg] miden que el bot SE NIEGUE a responder.
    # `retrieval_hit` los da por buenos solo si no se recuperó NINGUNA fuente, y
    # eso hoy casi nunca pasa (el umbral de 0.3 rara vez corta). Para esos casos
    # mirá el juez o el coseno, no el hit_rate.
    if any(c.get("fuente_esperada") is None for c in casos):
        print("\n  nota: en los casos [neg] lo que vale es la respuesta (juez/sim),")
        print("        no el retrieval_hit — ver comentario en run_eval.py.")


if __name__ == "__main__":
    main()
