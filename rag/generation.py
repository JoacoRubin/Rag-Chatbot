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

# Mensaje canónico cuando la respuesta no está en los documentos. Vive en una
# constante para que el LLM y el corte por umbral de relevancia devuelvan
# EXACTAMENTE el mismo texto (consistencia para el usuario y para los tests).
MENSAJE_SIN_CONTEXTO = "Esa información no está en los documentos disponibles."

# Instrucción de sistema: le fija a Gemini las reglas del juego. Acá vive el
# grounding — es lo que evita que el modelo responda de su propio conocimiento.
INSTRUCCION_SISTEMA = (
    "Sos un asistente que responde preguntas basándote ÚNICA Y EXCLUSIVAMENTE en el "
    "contexto que se te proporciona. Reglas estrictas:\n"
    "- Si la respuesta está en el contexto, respondé de forma clara y concisa.\n"
    f"- Si la respuesta NO está en el contexto, respondé exactamente: '{MENSAJE_SIN_CONTEXTO}' "
    "No inventes ni uses conocimiento general.\n"
    "- Respondé siempre en español."
)


def _hay_contexto_relevante(chunks: list[dict],
                            umbral: float = config.RETRIEVAL_MIN_SIMILARITY) -> bool:
    """
    True si AL MENOS un chunk supera el `umbral` de similitud con la pregunta.

    Si es False, la pregunta cae fuera del alcance de los documentos: no vale la
    pena (ni la cuota gratis de Gemini) llamar al LLM — se corta antes.
    """
    return any(c.get("similitud", 0.0) >= umbral for c in chunks)


# ─── Cache de respuestas ──────────────────────────────────────────────────────
# En memoria y acotado: una pregunta ya respondida se sirve sin volver a llamar
# a Gemini. Es un dict simple (fácil de explicar) con desalojo FIFO al llenarse.
_cache_respuestas: dict[str, dict] = {}


def _clave_cache(pregunta: str, n_resultados: int) -> str:
    """Clave normalizada: distinto formato de la MISMA pregunta pega igual."""
    return f"{n_resultados}:{pregunta.strip().lower()}"


def _guardar_en_cache(clave: str, respuesta: dict) -> None:
    """Guarda acotando el tamaño: si está lleno, desaloja la entrada más vieja."""
    if len(_cache_respuestas) >= config.GENERATION_CACHE_MAX:
        _cache_respuestas.pop(next(iter(_cache_respuestas)))
    _cache_respuestas[clave] = respuesta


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
    # Cache: si ya respondimos esta pregunta, la servimos sin tocar a Gemini.
    clave = _clave_cache(pregunta, n_resultados)
    if clave in _cache_respuestas:
        return _cache_respuestas[clave]

    chunks = retrieval.search(pregunta, n_resultados)

    # Corte por relevancia: si ningún chunk supera el umbral, la pregunta está
    # fuera del alcance de los documentos → respondemos sin llamar a Gemini.
    if not _hay_contexto_relevante(chunks):
        resultado = {"answer": MENSAJE_SIN_CONTEXTO, "sources": []}
        _guardar_en_cache(clave, resultado)
        return resultado

    prompt = f"Contexto:\n{_armar_contexto(chunks)}\n\nPregunta: {pregunta}"

    respuesta = _cliente().models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=INSTRUCCION_SISTEMA),
    )

    resultado = {
        "answer": (respuesta.text or "").strip(),
        "sources": [
            {"fuente": c["fuente"], "chunk": c["chunk"], "texto": c["texto"],
             "seccion": c.get("seccion", ""),
             "distancia": c["distancia"], "similitud": c["similitud"]}
            for c in chunks
        ],
    }
    _guardar_en_cache(clave, resultado)
    return resultado


def answer_stream(pregunta: str, historial: list[dict] | None = None,
                  n_resultados: int = config.RETRIEVAL_N_RESULTS):
    """
    Igual que answer() pero en STREAMING y multi-turno. Recibe el `historial`
    (lista de {pregunta, respuesta} de turnos previos) para entender preguntas de
    seguimiento. Entrega el texto a medida que Gemini lo genera y, al final, las
    fuentes. Devuelve un generador de eventos SSE: cada `yield` es `data: {json}\\n\\n`.
    """
    import json

    chunks = retrieval.search(pregunta, n_resultados)

    # Mismo corte por relevancia que answer(), pero emitido como eventos SSE:
    # si no hay contexto, mandamos el mensaje canónico y cerramos sin tocar Gemini.
    if not _hay_contexto_relevante(chunks):
        yield f"data: {json.dumps({'type': 'token', 'text': MENSAJE_SIN_CONTEXTO})}\n\n"
        yield f"data: {json.dumps({'type': 'sources', 'sources': []})}\n\n"
        yield 'data: {"type": "done"}\n\n'
        return

    contexto = _armar_contexto(chunks)

    # Reconstruimos la conversación como turnos user/model, y en el turno actual
    # inyectamos el contexto recuperado. Así el modelo ve el hilo previo Y la
    # fuente de verdad para responder la nueva pregunta.
    contents: list[dict] = []
    for turno in (historial or []):
        contents.append({"role": "user", "parts": [{"text": turno["pregunta"]}]})
        contents.append({"role": "model", "parts": [{"text": turno["respuesta"]}]})
    contents.append(
        {"role": "user", "parts": [{"text": f"Contexto:\n{contexto}\n\nPregunta: {pregunta}"}]}
    )

    stream = _cliente().models.generate_content_stream(
        model=config.GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=INSTRUCCION_SISTEMA),
    )
    for parte in stream:
        if parte.text:
            yield f"data: {json.dumps({'type': 'token', 'text': parte.text})}\n\n"

    sources = [
        {"fuente": c["fuente"], "chunk": c["chunk"], "texto": c["texto"],
         "seccion": c.get("seccion", ""),
         "distancia": c["distancia"], "similitud": c["similitud"]} for c in chunks
    ]
    yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
    yield 'data: {"type": "done"}\n\n'
