"""
Tests del LLM-as-judge.

Solo la parte PURA: el parseo del veredicto. La llamada a Gemini no se testea acá
(gastaría cuota); lo que sí se blinda es que ninguna salida rara del juez rompa
la corrida del eval a mitad de camino.
"""
from eval import judge
from eval.judge import PUNTAJES, _parsear_veredicto


# ─── Determinismo del juez ────────────────────────────────────────────────────
# El juez es OTRO LLM, con su propio ruido, apilado encima del ruido del sistema
# que mide. Sin temperatura fija, dos corridas del mismo golden set dan veredictos
# distintos y no se puede saber si un cambio en el promedio es una mejora o el
# instrumento temblando.
#
# Su temperatura es una decisión de MEDICIÓN, no de producto: aunque el RAG suba
# la suya (`config.GEMINI_TEMPERATURE`), el juez tiene que seguir en cero. Por eso
# vive acá y no se lee de la config del RAG.


def test_el_juez_mide_con_temperatura_cero(monkeypatch):
    capturado = {}

    class _FakeModels:
        def generate_content(self, **kw):
            capturado.update(kw)
            return type("R", (), {"text": '{"veredicto":"CORRECTA","motivo":"x"}'})()

    monkeypatch.setattr(judge, "_cliente",
                        lambda: type("C", (), {"models": _FakeModels()})())
    judge.evaluar("¿pregunta?", "esperada", "obtenida")

    assert capturado["config"].temperature == 0.0
    assert judge.JUEZ_TEMPERATURE == 0.0


def test_el_juez_no_hereda_la_temperatura_del_producto(monkeypatch):
    """Si el RAG sube su temperatura, la medición no puede volverse más ruidosa."""
    monkeypatch.setattr(judge.config, "GEMINI_TEMPERATURE", 1.5)
    assert judge.JUEZ_TEMPERATURE == 0.0


def test_el_cliente_del_juez_se_crea_una_sola_vez(monkeypatch):
    """Antes se instanciaba un cliente HTTP nuevo por CASO evaluado."""
    creados = []
    monkeypatch.setattr(judge.genai, "Client", lambda **kw: creados.append(kw) or object())
    monkeypatch.setattr(judge.config, "GEMINI_API_KEY", "k")
    judge._cliente.cache_clear()
    judge._cliente()
    judge._cliente()
    judge._cliente.cache_clear()
    assert len(creados) == 1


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


# ─── La consigna tiene que ser DECIDIBLE con lo que el juez ve ────────────────
# El juez recibe pregunta + esperada + obtenida. NUNCA los documentos fuente. Una
# regla que le pida evaluar si un dato extra es "verificable" le exige información
# que no tiene, y ahí el veredicto se vuelve una moneda: medido, 3 casos flipeaban
# entre corridas y los 3 eran por información adicional correcta.
#
# Estos tests no miden la calidad del juez (eso necesita cuota). Blindan la
# DECISIÓN: que la regla siga escrita en términos de lo que el juez puede ver.


def test_la_consigna_dice_que_el_agregado_no_penaliza():
    instruccion = judge.INSTRUCCION_JUEZ.lower()
    assert "no baja el veredicto" in instruccion
    assert "contradice" in instruccion


def test_la_consigna_no_le_pide_juzgar_lo_que_no_puede_ver():
    """La regla vieja pedía detectar lo 'no verificable' sin darle las fuentes.
    Si vuelve a aparecer esa exigencia, el ruido vuelve con ella."""
    instruccion = judge.INSTRUCCION_JUEZ.lower()
    assert "no evalúes si ese dato extra es verificable" in instruccion


def test_la_omision_sigue_penalizando():
    """Aflojar con el agregado no puede volverse aflojar con todo: si omitir
    dejara de bajar el veredicto, PARCIAL no distinguiría nada."""
    assert "omisión penaliza" in judge.INSTRUCCION_JUEZ.lower()
