"""
judge.py — LLM-as-judge: evalúa las respuestas del RAG con otro LLM.

¿Por qué hace falta, si ya tenemos `cosine_similarity`? Porque el coseno mide
PARECIDO DE TEXTO, no si la respuesta es correcta. Dos ejemplos que lo rompen:

  - "La garantía es de 5 años" vs "La garantía es de 1 año"  → coseno ALTÍSIMO
    (casi la misma frase) pero la respuesta está MAL. El coseno la aprueba.
  - "21 días hábiles" vs "Tenés tres semanas laborables de descanso al año"
    → coseno bajo (comparten pocas palabras) pero dicen lo MISMO. La reprueba.

El juez lee ambas y dictamina si son equivalentes EN CONTENIDO. Es la métrica
honesta. El coseno se queda como señal barata y rápida; el juez es el desempate.

Vive en `eval/` (herramienta de desarrollo), NO en `rag/`: no corre en producción
y por eso no gasta cuota de los usuarios. Se activa con `--judge` en run_eval.py.
"""
import json
import re
from functools import lru_cache

from google import genai
from google.genai import types

from rag import config

# Veredictos posibles y su puntaje. Tres niveles y no una nota continua: es más
# estable entre corridas y más fácil de justificar ante otra persona.
PUNTAJES = {"CORRECTA": 1.0, "PARCIAL": 0.5, "INCORRECTA": 0.0}

# Temperatura del JUEZ. Propia y fija en cero, deliberadamente separada de
# `config.GEMINI_TEMPERATURE`: la del RAG es una decisión de PRODUCTO, esta es una
# decisión de MEDICIÓN. Si mañana el producto sube la suya, el instrumento que lo
# mide no puede volverse más ruidoso por arrastre.
#
# Aclaración honesta sobre su alcance: esto reduce el ruido, no lo elimina. Se
# comprobó midiendo — con el RAG ya en temperatura 0, dos corridas idénticas del
# golden set siguieron difiriendo en 12 de 30 casos. La inferencia de un LLM en
# servidores compartidos no es determinista (batching dinámico + punto flotante
# no asociativo en GPU). La conclusión práctica es que este eval NO es un
# instrumento de precisión: un número suelto no alcanza, hace falta el rango.
JUEZ_TEMPERATURE = 0.0

INSTRUCCION_JUEZ = (
    "Sos un evaluador estricto de sistemas de preguntas y respuestas. Recibís una "
    "PREGUNTA, una respuesta ESPERADA (la verdad de referencia) y una respuesta "
    "OBTENIDA por el sistema. Tenés que dictaminar si la OBTENIDA es correcta.\n\n"
    "Criterio: compará el CONTENIDO, no la redacción. Distinta forma de decir lo "
    "mismo es CORRECTA. Pero cualquier dato numérico, plazo o condición que "
    "contradiga a la ESPERADA es INCORRECTA, por más parecido que suene el texto.\n\n"
    "Veredictos:\n"
    "- CORRECTA: dice lo mismo que la esperada, sin contradicciones ni datos inventados.\n"
    "- PARCIAL: acierta en parte pero omite información clave o agrega algo no verificable.\n"
    "- INCORRECTA: contradice la esperada, inventa datos, o no responde la pregunta.\n\n"
    'Respondé SOLO un objeto JSON, sin markdown ni texto alrededor:\n'
    '{"veredicto": "CORRECTA|PARCIAL|INCORRECTA", "motivo": "<una frase breve>"}'
)


def _parsear_veredicto(texto: str) -> dict:
    """
    Extrae el JSON del juez de forma defensiva.

    Los LLMs a veces envuelven el JSON en ```json ... ``` aunque les pidas que no.
    Función PURA: se testea sin gastar un centavo de cuota.
    """
    bloque = re.search(r"\{.*\}", texto or "", re.DOTALL)
    if not bloque:
        return {"veredicto": "INCORRECTA", "motivo": "el juez no devolvió JSON", "puntaje": 0.0}
    try:
        datos = json.loads(bloque.group(0))
    except json.JSONDecodeError:
        return {"veredicto": "INCORRECTA", "motivo": "JSON inválido del juez", "puntaje": 0.0}

    veredicto = str(datos.get("veredicto", "")).strip().upper()
    if veredicto not in PUNTAJES:
        veredicto = "INCORRECTA"
    return {
        "veredicto": veredicto,
        "motivo": str(datos.get("motivo", "")).strip(),
        "puntaje": PUNTAJES[veredicto],
    }


@lru_cache(maxsize=1)
def _cliente() -> genai.Client:
    """Cliente del juez, creado UNA vez por proceso.

    Antes se instanciaba uno nuevo en cada llamada, o sea un cliente HTTP por
    caso evaluado. Lleva el mismo timeout que el del RAG: una corrida del golden
    set no puede quedarse colgada por una request que nunca vuelve."""
    return genai.Client(
        api_key=config.GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=config.GEMINI_TIMEOUT_MS),
    )


def evaluar(pregunta: str, esperada: str, obtenida: str) -> dict:
    """
    Juzga una respuesta. Devuelve {"veredicto", "motivo", "puntaje"}.

    OJO (costo): una llamada a Gemini POR CASO, además de la que ya hizo el RAG.
    Correr el eval con --judge cuesta el DOBLE de cuota. Por eso es opt-in.
    """
    prompt = (
        f"PREGUNTA: {pregunta}\n\n"
        f"RESPUESTA ESPERADA: {esperada}\n\n"
        f"RESPUESTA OBTENIDA: {obtenida}"
    )
    respuesta = _cliente().models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=INSTRUCCION_JUEZ,
            temperature=JUEZ_TEMPERATURE,
        ),
    )
    return _parsear_veredicto(respuesta.text or "")
