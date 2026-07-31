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
import time
from pathlib import Path

import yaml

# Raíz del proyecto en el path para importar `eval` como paquete al correr suelto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import metrics          # noqa: E402
from rag import generation, retrieval  # noqa: E402


def cargar_golden(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["casos"]


# ─── Supervivencia al rate limit del tier gratis ──────────────────────────────
# El tier gratis permite 15 peticiones por MINUTO. Con --judge el eval hace dos
# llamadas por caso, así que revienta a mitad de corrida y se lleva puestos todos
# los resultados ya calculados. Un 429 acá no es un error: es CONTRAPRESIÓN. La
# respuesta correcta es esperar, no abortar.


def _es_transitorio(e: Exception) -> bool:
    """
    True si vale la pena reintentar: cuota agotada o corte de red.

    Son las dos formas en que el tier gratis dice "ahora no": un 429 explícito, o
    una conexión que se queda esperando y vence el timeout. Ninguna de las dos es
    un defecto del RAG, y las dos se arreglan volviendo a intentar.
    """
    texto = str(e).lower()
    return any(s in texto for s in
               ("429", "resource_exhausted", "timed out", "timeout", "connection"))


def _reintentar(fn, intentos: int = 6, dormir=time.sleep):
    """
    Ejecuta `fn` reintentando solo ante fallas TRANSITORIAS, con espera creciente.

    El backoff no es adorno: si la cuota está saturada, insistir cada un segundo
    la satura más. Un error real (una API key inválida, por ejemplo) no se arregla
    esperando, así que se propaga en el primer intento.

    `dormir` es inyectable para poder testear la lógica sin esperar de verdad.
    """
    for intento in range(intentos):
        try:
            return fn()
        except Exception as e:
            if not _es_transitorio(e) or intento == intentos - 1:
                raise
            dormir(5 * (intento + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa el RAG contra el golden set.")
    parser.add_argument(
        "--judge", action="store_true",
        help="Además del coseno, juzga cada respuesta con un LLM (duplica la cuota).",
    )
    parser.add_argument(
        "--pausa", type=float, default=9.0,
        help="Segundos entre casos. El tier gratis permite 15 peticiones por MINUTO "
             "y --judge gasta 2 por caso: con 9s se entra cómodo. Poné 0 si tenés "
             "una cuota más alta.",
    )
    args = parser.parse_args()

    casos = cargar_golden(Path(__file__).parent / "golden_set.yaml")
    modelo = retrieval._modelo()   # el MISMO modelo de embeddings del pipeline

    hits: list[bool | None] = []
    sims: list[float] = []
    puntajes: list[float] = []
    etiquetas: list[str] = []

    print(f"Evaluando {len(casos)} casos{' (con juez LLM)' if args.judge else ''}...\n")
    evaluados = 0
    try:
        for caso in casos:
            pregunta = caso["pregunta"]
            fuente_esperada = caso.get("fuente_esperada")
            requeridas = caso.get("fuentes_requeridas")
            dificultad = caso.get("dificultad", "facil")
            esperada = caso["respuesta_esperada"]

            r = _reintentar(lambda: generation.answer(pregunta))
            fuentes = [s["fuente"] for s in r["sources"]]

            hit = metrics.retrieval_hit(fuentes, fuente_esperada, requeridas)
            sim = metrics.cosine_similarity(modelo.encode(r["answer"]), modelo.encode(esperada))
            hits.append(hit)
            sims.append(sim)
            etiquetas.append(dificultad)

            marca = "n/a " if hit is None else ("HIT " if hit else "MISS")
            if requeridas:
                tipo = "[sin]"                       # síntesis: exige TODAS
            elif fuente_esperada is None:
                tipo = "[neg]"
            else:
                tipo = "[dif]" if dificultad == "dificil" else "     "
            linea = f"[{marca}]{tipo} sim={sim:.2f}"

            if args.judge:
                from eval import judge          # import perezoso: solo si se pide
                v = _reintentar(lambda: judge.evaluar(pregunta, esperada, r["answer"]))
                puntajes.append(v["puntaje"])
                linea += f"  juez={v['veredicto']:<11}"

            print(f"{linea}  {pregunta}", flush=True)
            if args.judge and v["veredicto"] != "CORRECTA":
                print(f"           ↳ {v['motivo']}", flush=True)

            evaluados += 1
            if args.pausa and evaluados < len(casos):
                time.sleep(args.pausa)
    except KeyboardInterrupt:
        print("\n[interrumpido]")
    except Exception as e:
        # Se reporta lo medido hasta acá en vez de perderlo. Una corrida parcial
        # con 8 casos dice mucho más que un stacktrace con cero.
        print(f"\n[ERROR] La corrida se cortó en el caso {evaluados + 1}: {e}")

    if not sims:
        sys.exit("No se evaluó ningún caso; no hay nada que resumir.")

    print(f"\n== RESUMEN ({evaluados}/{len(casos)} casos) ==")
    reporte = metrics.resumen(hits, sims)
    if args.judge:
        reporte["juez_puntaje_promedio"] = round(sum(puntajes) / len(puntajes), 3)
        reporte["juez_correctas"] = f"{puntajes.count(1.0)}/{len(puntajes)}"
    for clave, valor in reporte.items():
        print(f"  {clave}: {valor}")

    # Desglose por dificultad: los fáciles son test de REGRESIÓN (si bajan, algo
    # se rompió); los difíciles son la BRÚJULA (ahí está lo que falta mejorar).
    # Mezclados en un promedio único, ninguno de los dos se puede leer.
    por_dificultad = metrics.desglose(etiquetas, hits, sims)
    if len(por_dificultad) > 1:
        print("\n  por dificultad:")
        for etiqueta in sorted(por_dificultad):
            d = por_dificultad[etiqueta]
            print(f"    {etiqueta:8s} n={d['n']:<3} "
                  f"hit_rate={d['retrieval_hit_rate']:<6} "
                  f"sim={d['answer_similarity_promedio']}")

    # Nota metodológica: los casos [neg] miden que el bot SE NIEGUE a responder.
    # Salen como `n/a` en la columna del retrieval y quedan FUERA del hit rate:
    # el retrieval siempre devuelve K chunks (el umbral se aplica después, en la
    # generación), así que un negativo no puede acertarlo nunca. Lo que se mira
    # en esos casos es el juez o el coseno.
    if any(c.get("fuente_esperada") is None for c in casos):
        print("\n  nota: los casos [neg] salen n/a en retrieval y no entran al hit rate;")
        print("        ahí lo que vale es la respuesta (juez/sim).")


if __name__ == "__main__":
    main()
