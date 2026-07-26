"""
Tests del LLM-as-judge.

Solo la parte PURA: el parseo del veredicto. La llamada a Gemini no se testea acá
(gastaría cuota); lo que sí se blinda es que ninguna salida rara del juez rompa
la corrida del eval a mitad de camino.
"""
from eval.judge import PUNTAJES, _parsear_veredicto


def test_parsea_json_limpio():
    v = _parsear_veredicto('{"veredicto": "CORRECTA", "motivo": "dice lo mismo"}')
    assert v["veredicto"] == "CORRECTA"
    assert v["puntaje"] == 1.0
    assert v["motivo"] == "dice lo mismo"


def test_parsea_json_envuelto_en_markdown():
    """Los LLMs meten ```json aunque les pidas que no. No puede romper."""
    salida = '```json\n{"veredicto": "PARCIAL", "motivo": "omite el plazo"}\n```'
    v = _parsear_veredicto(salida)
    assert v["veredicto"] == "PARCIAL"
    assert v["puntaje"] == 0.5


def test_parsea_json_con_texto_alrededor():
    salida = 'Acá va mi evaluación: {"veredicto": "INCORRECTA", "motivo": "contradice"} listo.'
    assert _parsear_veredicto(salida)["veredicto"] == "INCORRECTA"


def test_veredicto_desconocido_cae_a_incorrecta():
    """Ante la duda, reprobar: un eval optimista no sirve para nada."""
    v = _parsear_veredicto('{"veredicto": "MAS O MENOS", "motivo": "eh"}')
    assert v["veredicto"] == "INCORRECTA"
    assert v["puntaje"] == 0.0


def test_sin_json_no_rompe():
    v = _parsear_veredicto("No sé qué responder.")
    assert v["veredicto"] == "INCORRECTA"
    assert v["puntaje"] == 0.0


def test_json_malformado_no_rompe():
    v = _parsear_veredicto('{"veredicto": "CORRECTA", motivo: falta comilla}')
    assert v["veredicto"] == "INCORRECTA"


def test_texto_vacio_o_none_no_rompe():
    assert _parsear_veredicto("")["puntaje"] == 0.0
    assert _parsear_veredicto(None)["puntaje"] == 0.0


def test_veredicto_en_minusculas_se_normaliza():
    assert _parsear_veredicto('{"veredicto": "correcta"}')["veredicto"] == "CORRECTA"


def test_los_tres_veredictos_tienen_puntaje():
    assert PUNTAJES == {"CORRECTA": 1.0, "PARCIAL": 0.5, "INCORRECTA": 0.0}
