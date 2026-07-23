"""
query.py — Script de prueba de RETRIEVAL (Sprint 2).

Recibe una pregunta por línea de comandos, la embebe con el MISMO modelo que usó
la ingesta, busca en Chroma los chunks más parecidos y los imprime. NO llama al
LLM todavía: el objetivo de este sprint es validar a mano que la búsqueda
semántica trae los fragmentos correctos antes de sumar a Claude.

Uso:
    python query.py "¿cómo hago un deploy a producción?"
    python query.py "¿cuántos días de vacaciones tengo?" 5    # top-5 en vez de top-3
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

# ─── Configuración ────────────────────────────────────────────────────────────
# IMPORTANTE: estas tres constantes DEBEN coincidir con ingest.py. Si el modelo
# de embeddings no es el mismo con el que se ingestó, la búsqueda no tiene sentido
# (los vectores vivirían en espacios distintos).
# Nota de diseño: hoy este bloque se repite en ingest.py y acá. Cuando en el
# Sprint 3 aparezca el tercer consumidor (api/rag.py), recién ahí extraemos un
# config compartido. No se abstrae antes de tiempo (regla de tres).
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "documentos"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def search(question: str, n_results: int = 3) -> dict:
    """
    Busca en Chroma los `n_results` chunks más cercanos a `question`.

    Devuelve el resultado crudo de Chroma (documents, metadatas, distances).
    """
    from sentence_transformers import SentenceTransformer
    import chromadb

    # 1. Embebemos la pregunta con el MISMO modelo que la ingesta.
    modelo = SentenceTransformer(EMBEDDING_MODEL)
    embedding_pregunta = modelo.encode(question).tolist()

    # 2. Abrimos la base vectorial ya generada por ingest.py.
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        coleccion = client.get_collection(COLLECTION_NAME)
    except Exception:
        sys.exit(
            f"[ERROR] No existe la colección '{COLLECTION_NAME}'. "
            f"¿Corriste la ingesta? -> python ingest/ingest.py"
        )

    # 3. Le pedimos a Chroma los N vecinos más cercanos al vector de la pregunta.
    return coleccion.query(
        query_embeddings=[embedding_pregunta],
        n_results=n_results,
    )


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Uso: python query.py "tu pregunta" [n_resultados]')

    pregunta = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    print(f'Pregunta: "{pregunta}"\n')
    resultado = search(pregunta, n)

    # Chroma devuelve listas anidadas (una por cada pregunta); tomamos la [0].
    documentos = resultado["documents"][0]
    metadatas = resultado["metadatas"][0]
    distancias = resultado["distances"][0]

    if not documentos:
        print("No se encontraron resultados.")
        return

    print(f"Top {len(documentos)} chunks más relevantes (menor distancia = más parecido):\n")
    for i, (doc, meta, dist) in enumerate(zip(documentos, metadatas, distancias), start=1):
        vista = doc[:300].replace("\n", " ")
        print(f"── #{i} · distancia={dist:.4f} · fuente={meta['fuente']} · chunk={meta['chunk']}")
        print(f"   {vista}...\n")


if __name__ == "__main__":
    main()
