"""
generation.py — Genera la respuesta final del RAG (grounded).

Toma una pregunta, recupera contexto de Chroma (retrieval) y le pide a Gemini
que responda USANDO SOLO ese contexto. Si la respuesta no está en el contexto,
lo dice — no inventa. Ese "grounding" es el corazón del RAG.
"""
from functools import lru_cache

from google import genai
from google.genai import types

from . import config, retrieval

# Instrucción de sistema: le fija a Gemini las reglas del juego. Acá vive el
# grounding — es lo que evita que el modelo responda de su propio conocimiento.
INSTRUCCION_SISTEMA = (
    "Sos un asistente que responde preguntas basándote ÚNICA Y EXCLUSIVAMENTE en el "
    "contexto que se te proporciona. Reglas estrictas:\n"
    "- Si la respuesta está en el contexto, respondé de forma clara y concisa.\n"
    "- Si la respuesta NO está en el contexto, respondé exactamente: 'Esa información "
    "no está en los documentos disponibles.' No inventes ni uses conocimiento general.\n"
    "- Respondé siempre en español."
)


@lru_cache(maxsize=1)
def _cliente() -> genai.Client:
    """Crea el cliente de Gemini una sola vez."""
    if not config.GEMINI_API_KEY:
        raise RuntimeError(
            "Falta GEMINI_API_KEY en el .env "
            "(se saca gratis en https://aistudio.google.com/app/apikey)."
        )
    return genai.Client(api_key=config.GEMINI_API_KEY)


def _armar_contexto(chunks: list[dict]) -> str:
    """Une los chunks recuperados en un bloque de contexto, marcando la fuente."""
    return "\n\n".join(f"[Fuente: {c['fuente']}]\n{c['texto']}" for c in chunks)


def answer(pregunta: str, n_resultados: int = config.RETRIEVAL_N_RESULTS) -> dict:
    """
    Responde `pregunta` usando SOLO el contexto recuperado de los documentos.

    Devuelve: {"answer": str, "sources": [{"fuente", "chunk"}]}.
    """
    chunks = retrieval.search(pregunta, n_resultados)
    prompt = f"Contexto:\n{_armar_contexto(chunks)}\n\nPregunta: {pregunta}"

    respuesta = _cliente().models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=INSTRUCCION_SISTEMA),
    )

    return {
        "answer": (respuesta.text or "").strip(),
        "sources": [{"fuente": c["fuente"], "chunk": c["chunk"]} for c in chunks],
    }
