"""
Tests de la contextualización de la consulta (rag/generation.py).

El bug que arregla, encontrado por el eval multi-turno: `answer_stream` le pasaba
el historial al LLM pero buscaba en Chroma con la pregunta CRUDA. Una pregunta de
seguimiento como "¿Y para la tapicería?" no tiene tema: sin la palabra "garantía"
el retrieval traía la sección de CUIDADO de la tapicería y el chunk con la
respuesta correcta nunca llegaba al prompt.

Lo traicionero del caso: el modelo NO alucinaba. Contestaba bien con el contexto
equivocado. Un fallo de retrieval disfrazado de fallo de generación.

La solución es la barata: anteponer la pregunta previa a la consulta. Cero
llamadas extra al LLM. La cara —reescribir la pregunta con el modelo— da mejor
calidad pero duplica la cuota en cada turno.
"""
from rag import config, generation


def test_sin_historial_la_consulta_no_se_toca():
    assert generation._query_para_retrieval("¿Hacen envíos?", None) == "¿Hacen envíos?"
    assert generation._query_para_retrieval("¿Hacen envíos?", []) == "¿Hacen envíos?"


def test_antepone_la_pregunta_previa():
    historial = [{"pregunta": "¿Cuánta garantía tiene la estructura?",
                  "respuesta": "5 años."}]
    q = generation._query_para_retrieval("¿Y para la tapicería?", historial)
    assert "garantía" in q
    assert "¿Y para la tapicería?" in q


def test_la_pregunta_actual_siempre_sobrevive_entera():
    """No se reemplaza la consulta: se COMPLEMENTA. Si la actual se perdiera,
    una pregunta de seguimiento autónoma empeoraría en vez de mejorar."""
    historial = [{"pregunta": "algo previo", "respuesta": "x"}]
    q = generation._query_para_retrieval("¿Cuánto sale el envío a Mendoza?", historial)
    assert "¿Cuánto sale el envío a Mendoza?" in q


def test_no_usa_la_respuesta_del_historial():
    """Solo la PREGUNTA previa. Las respuestas son largas y dominarían el
    embedding; además las escribe el cliente, así que serviría para dirigir el
    retrieval hacia donde quiera."""
    historial = [{"pregunta": "corto", "respuesta": "PALABRAINYECTADA " * 20}]
    q = generation._query_para_retrieval("¿y eso?", historial)
    assert "PALABRAINYECTADA" not in q


def test_solo_toma_los_ultimos_turnos():
    historial = [{"pregunta": f"pregunta{i}", "respuesta": "x"} for i in range(10)]
    q = generation._query_para_retrieval("¿y?", historial)
    assert "pregunta9" in q
    assert "pregunta0" not in q


def test_acota_el_largo_de_la_consulta():
    """Una consulta gigante diluye el embedding: deja de parecerse a nada."""
    historial = [{"pregunta": "x" * 5000, "respuesta": "y"}]
    q = generation._query_para_retrieval("¿y para la tapicería?", historial)
    assert len(q) < config.MAX_QUERY_CONTEXTO_CHARS + 200


def test_ignora_turnos_sin_pregunta():
    historial = [{"pregunta": "   ", "respuesta": "x"}]
    assert generation._query_para_retrieval("¿hola?", historial) == "¿hola?"
