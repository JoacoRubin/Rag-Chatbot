"""
ask.py — Pregunta al RAG por CLI (retrieval + LLM). Cierra el circuito completo.

Uso:
    python scripts/ask.py "¿cuántos días de vacaciones tengo?"
"""
import sys

from rag import generation


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Uso: python scripts/ask.py "tu pregunta"')

    pregunta = sys.argv[1]
    print(f'Pregunta: "{pregunta}"\n')

    r = generation.answer(pregunta)
    print("Respuesta:")
    print(f"  {r['answer']}\n")
    print("Fuentes (trazabilidad):", ", ".join(
        f"{s['fuente']}#chunk{s['chunk']}" for s in r["sources"]
    ))


if __name__ == "__main__":
    main()
