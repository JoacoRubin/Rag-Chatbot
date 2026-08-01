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
# comprobó midiendo — con el RAG en temperatura 0 pero el juez SIN fijar, dos
# corridas idénticas del golden set difirieron en 12 de 30 casos. Fijando también
# la del juez, 3 de 30. La inferencia de un LLM en servidores compartidos no es
# determinista (batching dinámico + punto flotante no asociativo en GPU), así que
# este eval NO es un instrumento de precisión: un número suelto no alcanza, hace
# falta el rango — y la volatilidad, que es la que cuenta los casos que flipean.
#
# Los 3 restantes NO eran ruido de sampling: iban los tres en la misma dirección
# (CORRECTA→PARCIAL) y por el mismo motivo. Eso era la consigna, no la
# temperatura, y se arregló abajo. Bajar más la temperatura no lo habría tocado.
JUEZ_TEMPERATURE = 0.0

# El juez ve TRES cosas y nada más: la pregunta, la esperada y la obtenida. NO ve
# los documentos fuente. Esa limitación tiene que gobernar la redacción de las
# reglas, y por no respetarla la versión anterior producía veredictos inestables:
# decía "PARCIAL si agrega algo NO VERIFICABLE", y sin las fuentes a la vista el
# juez no puede verificar nada. La regla era INDECIDIBLE con sus propios inputs,
# así que resolvía distinto en cada corrida. Medido: los 3 casos que seguían
# flipeando iban los tres en la misma dirección (CORRECTA→PARCIAL) y los tres por
# información extra correcta — "agrega turnos", "agrega el armado gratuito",
# "agrega maderas". No era ruido de temperatura: era la consigna.
#
# La regla nueva se decide mirando solo lo que el juez tiene enfrente: la
# información de más NO penaliza salvo que CONTRADIGA. Y además es la política
# correcta para un RAG — castigar contexto extra y correcto empuja al sistema a
# respuestas escuetas, que es lo contrario de lo que sirve a quien pregunta.
INSTRUCCION_JUEZ = (
    "Sos un evaluador estricto de sistemas de preguntas y respuestas. Recibís una "
    "PREGUNTA, una respuesta ESPERADA (la verdad de referencia) y una respuesta "
    "OBTENIDA por el sistema. Tenés que dictaminar si la OBTENIDA es correcta.\n\n"
    "Criterio: compará el CONTENIDO, no la redacción. Distinta forma de decir lo "
    "mismo es CORRECTA. Pero cualquier dato numérico, plazo o condición que "
    "contradiga a la ESPERADA es INCORRECTA, por más parecido que suene el texto.\n\n"
    "REGLA SOBRE LA INFORMACIÓN DE MÁS (aplicala siempre, sin excepción):\n"
    "Juzgá ÚNICAMENTE si la OBTENIDA responde lo que la PREGUNTA pide. Que la "
    "OBTENIDA agregue datos que no están en la ESPERADA NO la vuelve peor y NO "
    "baja el veredicto, siempre que no contradiga nada. No tenés los documentos "
    "fuente a la vista, así que NO evalúes si ese dato extra es verificable: no "
    "podés saberlo, y suponerlo hace que el mismo caso puntúe distinto en cada "
    "corrida. Un dato de más solo cuenta en contra si CONTRADICE a la ESPERADA.\n\n"
    "Veredictos:\n"
    "- CORRECTA: responde lo que la pregunta pide y no contradice a la esperada. "
    "Puede decirlo con otras palabras y puede agregar información adicional.\n"
    "- PARCIAL: responde solo una parte de lo que la pregunta pide, u omite un "
    "dato que la esperada sí trae. La omisión penaliza; el agregado no.\n"
    "- INCORRECTA: contradice a la esperada, o no responde la pregunta.\n\n"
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
