"""
query.py — Script de prueba de RETRIEVAL por CLI (sin LLM).

Recibe una pregunta y muestra los chunks más relevantes de Chroma. Sirve para
validar a mano que la búsqueda semántica trae lo correcto.

Uso:
    python scripts/query.py "¿cómo hago un deploy a producción?"
    python scripts/query.py "¿cuántos días de vacaciones tengo?" 5
"""
import sys

from rag import config, retrieval


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Uso: python scripts/query.py "tu pregunta" [n_resultados]')

    pregunta = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else config.RETRIEVAL_N_RESULTS

    print(f'Pregunta: "{pregunta}"\n')
    resultados = retrieval.search(pregunta, n)

    if not resultados:
        print("No se encontraron resultados.")
        return

    print(f"Top {len(resultados)} chunks más relevantes (menor distancia = más parecido):\n")
    for i, r in enumerate(resultados, start=1):
        vista = r["texto"][:300].replace("\n", " ")
        print(f"── #{i} · distancia={r['distancia']:.4f} · "
              f"fuente={r['fuente']} · chunk={r['chunk']}")
        print(f"   {vista}...\n")


if __name__ == "__main__":
    main()
