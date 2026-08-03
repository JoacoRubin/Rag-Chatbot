"""
Tests del LLM-as-judge.

Solo la parte PURA: el parseo del veredicto. La llamada a Gemini no se testea acá
(gastaría cuota); lo que sí se blinda es que ninguna salida rara del juez rompa
la corrida del eval a mitad de camino.
"""
from eval import judge
from eval.judge import ILEGIBLE, PUNTAJES, _parsear_veredicto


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


# ─── «No pude medir» NO es «el sistema falló» ─────────────────────────────────
# El bug que estos tests fijan, encontrado en una corrida real: el juez devolvió
# algo que no era JSON y el harness anotó INCORRECTA con puntaje 0.0. O sea que un
# fallo del INSTRUMENTO entró al promedio como una respuesta mal del RAG, y salió
# publicado como `juez_correctas: 33/35`.
#
# Es el mismo error de categoría que `_es_transitorio` ya cazó del otro lado: allá
# una corrida rota se veía como una corrida corta, acá una medición que no ocurrió
# se ve como una medición negativa. La forma correcta ya existe en este proyecto —
# `dato_hit` devuelve None cuando el caso no aplica y queda FUERA del promedio.
#
# Y la protección contra el riesgo opuesto —que un juez roto encoja el denominador
# y deje un promedio lindo— no es contar los fallos como reprobados: es contarlos
# aparte y publicarlos. Un hueco escondido miente; un hueco a la vista informa.


def test_veredicto_fuera_del_menu_no_es_un_veredicto():
    """El juez contestó en formato pero eligió una etiqueta que no existe. No dice
    nada sobre si la respuesta del RAG estaba bien: es un fallo de la medición."""
    v = _parsear_veredicto('{"veredicto": "MAS O MENOS", "motivo": "eh"}')
    assert v["veredicto"] == ILEGIBLE
    assert v["puntaje"] is None


def test_sin_json_no_puntua_como_respuesta_mal():
    v = _parsear_veredicto("No sé qué responder.")
    assert v["veredicto"] == ILEGIBLE
    assert v["puntaje"] is None


def test_json_malformado_no_puntua_como_respuesta_mal():
    """El caso REAL que motivó todo esto: el juez cortó el JSON a mitad."""
    v = _parsear_veredicto('{"veredicto": "CORRECTA", motivo: falta comilla}')
    assert v["veredicto"] == ILEGIBLE
    assert v["puntaje"] is None


def test_texto_vacio_o_none_no_rompe():
    assert _parsear_veredicto("")["puntaje"] is None
    assert _parsear_veredicto(None)["puntaje"] is None


def test_el_motivo_dice_que_fallo_el_juez_no_la_respuesta():
    """Lo lee una persona en la salida del harness. Si dice 'INCORRECTA' a secas,
    esa persona sale a arreglar un RAG que no tenía nada roto."""
    assert "juez" in _parsear_veredicto("cualquier cosa")["motivo"].lower()


def test_una_respuesta_mal_de_verdad_sigue_puntuando_cero():
    """El arreglo no puede volver optimista al eval: un INCORRECTA legítimo —el
    juez dictaminó y dictaminó mal— sigue valiendo 0.0 y entra al promedio."""
    v = _parsear_veredicto('{"veredicto": "INCORRECTA", "motivo": "contradice el plazo"}')
    assert v["veredicto"] == "INCORRECTA"
    assert v["puntaje"] == 0.0


def test_veredicto_en_minusculas_se_normaliza():
    assert _parsear_veredicto('{"veredicto": "correcta"}')["veredicto"] == "CORRECTA"


def test_los_tres_veredictos_tienen_puntaje():
    assert PUNTAJES == {"CORRECTA": 1.0, "PARCIAL": 0.5, "INCORRECTA": 0.0}
    assert ILEGIBLE not in PUNTAJES     # no es un veredicto: es la ausencia de uno


# ─── Un reintento antes de dar la medición por perdida ────────────────────────


def _juez_falso(monkeypatch, *respuestas):
    """Devuelve las respuestas dadas, una por llamada. Cuenta cuántas hubo."""
    llamadas = {"n": 0}

    class _FakeModels:
        def generate_content(self, **kw):
            i = min(llamadas["n"], len(respuestas) - 1)
            llamadas["n"] += 1
            return type("R", (), {"text": respuestas[i]})()

    monkeypatch.setattr(judge, "_cliente",
                        lambda: type("C", (), {"models": _FakeModels()})())
    return llamadas


def test_si_el_juez_no_se_entiende_se_le_pregunta_una_vez_mas(monkeypatch):
    """Una salida ilegible deja un HUECO en la medición, y un hueco cuesta más que
    la consulta que lo tapa: la alternativa es un caso sin evaluar en el reporte."""
    llamadas = _juez_falso(monkeypatch, "no es json",
                           '{"veredicto":"CORRECTA","motivo":"ok"}')
    v = judge.evaluar("¿p?", "esperada", "obtenida")
    assert llamadas["n"] == 2
    assert v["veredicto"] == "CORRECTA"


def test_no_se_insiste_para_siempre(monkeypatch):
    """Un reintento, no un bucle: si el juez está roto de verdad, cada intento es
    cuota quemada y el resultado va a ser el mismo."""
    llamadas = _juez_falso(monkeypatch, "no es json")
    v = judge.evaluar("¿p?", "esperada", "obtenida")
    assert llamadas["n"] == 2
    assert v["veredicto"] == ILEGIBLE


def test_un_veredicto_legible_no_gasta_una_segunda_consulta(monkeypatch):
    llamadas = _juez_falso(monkeypatch, '{"veredicto":"PARCIAL","motivo":"omite"}')
    judge.evaluar("¿p?", "esperada", "obtenida")
    assert llamadas["n"] == 1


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
