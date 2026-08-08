"""
El loop de dos llamadas del router, con el cliente de Gemini monkeypatcheado.

`tests/test_router.py` cubre las piezas puras (declaración y despachador). Acá se
cubre lo que las une: que el catálogo SALGA del prompt, que la herramienta se
ejecute, que la segunda llamada reciba los productos filtrados y que los tokens
de las DOS llamadas se sumen.

Ese último punto es el que decide si el router se adopta o no. Se justifica con
un ahorro de tokens medido, así que una telemetría que reporte solo la segunda
llamada inflaría el ahorro y la decisión se tomaría sobre un número que no es.

Cero cuota: no se llama a Gemini.
"""
import pytest

from rag import generation, router

CHUNKS = [{"texto": "La garantía de la estructura es de 5 años.",
           "fuente": "03-garantia-y-cuidado.txt", "chunk": 0,
           "seccion": "1. COBERTURA DE LA GARANTÍA", "similitud": 0.7,
           "distancia": 0.3}]

PRODUCTOS = [
    {"nombre": "Butaca Mendoza", "categoria": "Sillas", "precio": 95000,
     "disponible": True},
    {"nombre": "Sillón Copacabana", "categoria": "Sofás", "precio": 320000,
     "disponible": True},
    {"nombre": "Sofá Patagonia", "categoria": "Sofás", "precio": 210000,
     "disponible": False},
]


class _Uso:
    def __init__(self, entrada, salida):
        self.prompt_token_count = entrada
        self.candidates_token_count = salida
        self.total_token_count = entrada + salida


class _Llamada:
    """Un `function_call` como el que devuelve el SDK."""

    def __init__(self, nombre, args):
        self.name = nombre
        self.args = args


class _Respuesta:
    def __init__(self, texto=None, llamadas=None, uso=None):
        self.text = texto
        self.function_calls = llamadas
        self.usage_metadata = uso
        # El turno del modelo se reenvía tal cual: acá alcanza con un centinela.
        self.candidates = [type("C", (), {"content": "turno-modelo"})()]


class _ClienteFalso:
    """Devuelve las respuestas preparadas, en orden, y guarda lo que recibió."""

    def __init__(self, respuestas):
        self._respuestas = list(respuestas)
        self.recibido = []
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.recibido.append({"contents": contents, "config": config})
        return self._respuestas.pop(0)


@pytest.fixture
def cliente(monkeypatch):
    def _montar(respuestas):
        falso = _ClienteFalso(respuestas)
        monkeypatch.setattr(generation, "_cliente", lambda: falso)
        return falso
    return _montar


def _texto_del_prompt(llamada) -> str:
    """El prompt de una llamada, como string."""
    return "".join(p.text or "" for p in llamada["contents"][0].parts)


# ─── El catálogo sale del prompt ──────────────────────────────────────────────


def test_el_catalogo_NO_viaja_en_el_prompt_de_la_primera_llamada(cliente):
    """
    EL ahorro que justifica el router. Medido sobre este corpus: el catálogo
    formateado ocupa el 69% del prompt y solo el 14% de las preguntas lo necesita.
    """
    falso = cliente([_Respuesta(texto="5 años.", uso=_Uso(400, 90))])
    generation._responder_con_router(
        "¿Cuánto dura la garantía?", CHUNKS, "", PRODUCTOS, {})

    prompt = _texto_del_prompt(falso.recibido[0])
    assert "Copacabana" not in prompt
    assert "320000" not in prompt
    assert "garantía" in prompt.lower()      # los documentos SÍ siguen yendo


def test_la_herramienta_se_declara_en_la_primera_llamada(cliente):
    falso = cliente([_Respuesta(texto="ok", uso=_Uso(400, 90))])
    generation._responder_con_router("hola", CHUNKS, "", PRODUCTOS, {})
    herramientas = falso.recibido[0]["config"].tools
    assert herramientas[0].function_declarations[0].name == router.HERRAMIENTA_CATALOGO


def test_sin_catalogo_no_hay_router_y_se_cae_al_camino_de_siempre(cliente):
    """
    `None` significa "no había herramienta que ofrecer", no "el router falló".
    Con el catálogo apagado o caído, declarar una herramienta que no puede
    responder nada gastaría dos llamadas para terminar usando solo documentos.
    """
    cliente([])
    assert generation._responder_con_router("hola", CHUNKS, "", [], {}) is None


# ─── Una sola llamada cuando la pregunta no es de productos ───────────────────


def test_si_el_modelo_no_pide_la_herramienta_hay_UNA_sola_llamada(cliente):
    falso = cliente([_Respuesta(texto="La garantía es de 5 años.", uso=_Uso(400, 90))])
    tel = {}
    texto = generation._responder_con_router(
        "¿Cuánto dura la garantía?", CHUNKS, "", PRODUCTOS, tel)

    assert texto == "La garantía es de 5 años."
    assert len(falso.recibido) == 1
    assert tel["llm_llamadas"] == 1
    assert tel["router_uso_herramienta"] is False


# ─── Dos llamadas cuando sí la pide ───────────────────────────────────────────


def test_se_ejecuta_la_herramienta_y_la_segunda_llamada_recibe_lo_filtrado(cliente):
    """
    El caso que motivó el router. El sofá más barato de la categoría está
    AGOTADO, así que la respuesta correcta exige filtrar ANTES de ordenar — y eso
    lo hace la app con un `sorted()`, no el modelo por inferencia.
    """
    falso = cliente([
        _Respuesta(llamadas=[_Llamada(router.HERRAMIENTA_CATALOGO, {
            "categoria": "Sofás", "solo_con_stock": True, "orden": "precio_asc"})],
            uso=_Uso(500, 40)),
        _Respuesta(texto="El Sillón Copacabana, $320.000.", uso=_Uso(300, 60)),
    ])
    tel = {}
    texto = generation._responder_con_router(
        "¿El sofá más barato con stock?", CHUNKS, "", PRODUCTOS, tel)

    assert texto == "El Sillón Copacabana, $320.000."
    assert len(falso.recibido) == 2
    assert tel["llm_llamadas"] == 2
    assert tel["router_n_productos"] == 1

    # La segunda llamada lleva el turno del modelo + la respuesta de la función.
    segunda = falso.recibido[1]["contents"]
    devuelto = segunda[-1].parts[0].function_response.response
    assert [p["nombre"] for p in devuelto["productos"]] == ["Sillón Copacabana"]


def test_los_tokens_de_las_DOS_llamadas_se_suman(cliente):
    """
    Si la segunda pisara a la primera, el router mediría 300 tokens donde gastó
    800 — y el ahorro que lo justifica saldría inflado justo en el número que se
    usa para decidir si adoptarlo.
    """
    cliente([
        _Respuesta(llamadas=[_Llamada(router.HERRAMIENTA_CATALOGO, {})],
                   uso=_Uso(500, 40)),
        _Respuesta(texto="listo", uso=_Uso(300, 60)),
    ])
    tel = {}
    generation._responder_con_router("¿qué sofás hay?", CHUNKS, "", PRODUCTOS, tel)

    assert tel["tokens_in"] == 800
    assert tel["tokens_out"] == 100


def test_se_cronometran_las_dos_llamadas_por_separado(cliente):
    """`llm_ms` y `llm2_ms` aparte: sin eso no se sabe cuál de las dos tarda."""
    cliente([
        _Respuesta(llamadas=[_Llamada(router.HERRAMIENTA_CATALOGO, {})],
                   uso=_Uso(500, 40)),
        _Respuesta(texto="listo", uso=_Uso(300, 60)),
    ])
    tel = {}
    generation._responder_con_router("¿qué sofás hay?", CHUNKS, "", PRODUCTOS, tel)
    assert "llm_ms" in tel and "llm2_ms" in tel


def test_una_herramienta_alucinada_no_tumba_la_respuesta(cliente):
    """
    El modelo puede inventar un nombre de función. El error vuelve como
    `function_response` y el segundo turno le da la chance de responder igual —
    que es exactamente para lo que sirve tener dos turnos.
    """
    falso = cliente([
        _Respuesta(llamadas=[_Llamada("borrar_todo", {})], uso=_Uso(500, 40)),
        _Respuesta(texto="Perdón, no pude consultar el catálogo.", uso=_Uso(300, 60)),
    ])
    texto = generation._responder_con_router("hola", CHUNKS, "", PRODUCTOS, {})

    assert texto == "Perdón, no pude consultar el catálogo."
    enviado = falso.recibido[1]["contents"][-1].parts[0].function_response.response
    assert "error" in enviado


# ─── El tercer estado del catálogo en el prompt ───────────────────────────────
# EL bug que la medición encontró y que 444 tests no vieron.
#
# `_armar_prompt` conocía dos estados: catálogo presente, o `AVISO_SIN_CATALOGO`
# —un texto que le PROHÍBE al modelo responder sobre productos, y que existe por
# un motivo medido: sin él Gemini inventaba productos y precios plausibles—.
#
# Con el router, pasarle catálogo vacío disparaba ese aviso. O sea que al modelo
# se le ordenaba declinar las preguntas de producto... y después se esperaba que
# pidiera la herramienta. Medido sobre el golden set: llamó a la herramienta
# CERO veces en 41 preguntas, y la similitud de los casos difíciles cayó de
# 0.800 a 0.663 porque las preguntas de catálogo se respondieron sin catálogo.
#
# Los tests no lo vieron porque mockean la decisión del modelo: verifican qué
# hace la app CUANDO el modelo pide la herramienta, no si el prompt lo empuja a
# pedirla. Eso solo lo dice una corrida real.


def test_con_router_el_prompt_NO_prohibe_responder_sobre_productos(cliente):
    falso = cliente([_Respuesta(texto="ok", uso=_Uso(400, 90))])
    generation._responder_con_router("¿qué sofás hay?", CHUNKS, "", PRODUCTOS, {})

    prompt = _texto_del_prompt(falso.recibido[0])
    assert generation.AVISO_SIN_CATALOGO not in prompt, (
        "El prompt le está diciendo al modelo que NO hay catálogo y que tiene "
        "prohibido responder sobre productos. Con router eso es falso: el "
        "catálogo existe, se pide con la herramienta.")


def test_con_router_el_prompt_le_dice_que_use_la_herramienta(cliente):
    """
    Una sección ausente no es una instrucción — la misma lección que motivó
    `AVISO_SIN_CATALOGO`, aplicada al caso opuesto. Que el catálogo no esté en el
    texto no le dice al modelo que lo pida: hay que decírselo.
    """
    falso = cliente([_Respuesta(texto="ok", uso=_Uso(400, 90))])
    generation._responder_con_router("¿qué sofás hay?", CHUNKS, "", PRODUCTOS, {})

    prompt = _texto_del_prompt(falso.recibido[0])
    assert router.HERRAMIENTA_CATALOGO in prompt


def test_sin_router_el_aviso_de_siempre_sigue_intacto():
    """
    El camino viejo no se toca. Ese aviso frena una alucinación REAL y medida
    (Gemini inventando "Ropero Roble 3 Puertas, $720.000"): perderlo por hacer
    lugar al router sería cambiar un bug por otro peor.
    """
    prompt = generation._armar_prompt("¿qué sofás hay?", CHUNKS, "", "")
    assert generation.AVISO_SIN_CATALOGO in prompt
