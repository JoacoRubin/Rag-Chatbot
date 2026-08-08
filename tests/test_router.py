"""
El router: qué herramienta declara el LLM y cómo se ejecuta lo que pide.

Por qué existe. Medido sobre este corpus: el catálogo formateado son 4.378
caracteres (~1.094 tokens) y ocupa el **69% del prompt**, mientras que solo el
**14% de las preguntas** del golden set son sobre productos. O sea que a alguien
que pregunta "¿qué garantía tiene la tapicería?" se le mandaba igual la lista
entera de precios y stock.

El router lo invierte: el catálogo sale del prompt y se declara como una
HERRAMIENTA. El modelo la pide solo cuando la pregunta la necesita, la app
ejecuta la consulta determinística (`catalog.consultar`) y recién ahí viajan los
productos —ya filtrados— a la segunda llamada.

Este archivo cubre las piezas SIN LLM: armar la declaración y despachar lo que el
modelo pidió. El loop de dos llamadas se testea aparte, con el cliente
monkeypatcheado. Cero cuota.

TDD: se escriben ANTES de rag/router.py (arrancan en rojo).
"""
import pytest

from rag import router

PRODUCTOS = [
    {"nombre": "Butaca Mendoza", "categoria": "Sillas", "precio": 95000,
     "disponible": True},
    {"nombre": "Sillón Copacabana", "categoria": "Sofás", "precio": 320000,
     "disponible": True},
    {"nombre": "Sofá Patagonia", "categoria": "Sofás", "precio": 210000,
     "disponible": False},
]


# ─── La declaración que ve el modelo ──────────────────────────────────────────


def test_la_herramienta_se_llama_como_espera_el_despachador():
    """
    El nombre viaja al modelo y vuelve en el `function_call`. Si la declaración y
    el despachador no coinciden, el modelo pide una herramienta que la app no
    sabe ejecutar — y falla recién en producción, con el catálogo caído.
    """
    decl = router.declaracion(PRODUCTOS)
    assert decl.function_declarations[0].name == router.HERRAMIENTA_CATALOGO


def test_la_descripcion_publica_las_categorias_que_EXISTEN():
    """
    Sin la lista, el modelo inventa categorías que no matchean nada y el bot
    termina diciendo "no tenemos sillones" teniendo dos. Se derivan del catálogo
    vivo, no de una lista fija que quedaría vieja.
    """
    texto = router.declaracion(PRODUCTOS).function_declarations[0].description
    assert "Sillas" in texto and "Sofás" in texto


def test_los_parametros_declarados_son_los_que_sabe_ejecutar():
    props = router.declaracion(PRODUCTOS).function_declarations[0] \
        .parameters_json_schema["properties"]
    assert set(props) == {"categoria", "solo_con_stock", "orden", "limite"}


def test_el_orden_se_declara_como_enum_y_no_como_texto_libre():
    """
    Un `orden` de texto libre invita al modelo a inventar "mas_barato" o
    "ascendente", que `consultar` ignora en silencio — y el usuario recibe una
    lista sin ordenar sin que nada avise. El enum le da los valores válidos.
    """
    props = router.declaracion(PRODUCTOS).function_declarations[0] \
        .parameters_json_schema["properties"]
    assert set(props["orden"]["enum"]) == set(router.catalog.CONSULTA_ORDENES)


def test_sin_productos_no_se_declara_herramienta():
    """
    Si el catálogo está caído o apagado, declarar la herramienta sería ofrecerle
    al modelo algo que no puede responder nada. Mejor que ni la vea: así contesta
    con los documentos en vez de pedir una consulta que va a volver vacía.
    """
    assert router.declaracion([]) is None


# ─── El despachador ───────────────────────────────────────────────────────────


def test_ejecuta_la_consulta_con_los_argumentos_del_modelo():
    r = router.ejecutar(router.HERRAMIENTA_CATALOGO,
                        {"categoria": "Sofás", "solo_con_stock": True},
                        PRODUCTOS)
    assert [p["nombre"] for p in r["productos"]] == ["Sillón Copacabana"]


def test_el_resultado_dice_cuantos_encontro():
    """
    El `n` va explícito para el modelo. Una lista vacía sin contexto se puede
    leer como "falló la herramienta"; un `n: 0` dice "se consultó y no hay".
    """
    assert router.ejecutar(router.HERRAMIENTA_CATALOGO,
                           {"categoria": "Hamacas"}, PRODUCTOS)["n"] == 0


def test_una_herramienta_desconocida_no_rompe_la_request():
    """
    El modelo puede alucinar un nombre de función. Eso NO puede tumbar la
    respuesta: se devuelve un error que el modelo puede leer y sortear.
    """
    r = router.ejecutar("borrar_base_de_datos", {}, PRODUCTOS)
    assert "error" in r
    assert "productos" not in r


def test_argumentos_de_mas_no_rompen_la_ejecucion():
    """
    Un LLM manda campos que nadie declaró. Se ignoran: pasarlos a `consultar`
    reventaría con TypeError adentro de la request.
    """
    r = router.ejecutar(router.HERRAMIENTA_CATALOGO,
                        {"categoria": "Sofás", "color": "verde", "urgente": True},
                        PRODUCTOS)
    assert r["n"] == 2


def test_los_productos_devueltos_van_recortados_a_lo_que_sirve():
    """
    Lo que vuelve viaja al prompt de la SEGUNDA llamada, así que mandar el
    producto entero —con `detalles`, `imagenUrl`, `createdAt`— devolvería por la
    ventana los tokens que el router vino a ahorrar.
    """
    r = router.ejecutar(router.HERRAMIENTA_CATALOGO, {}, [{
        "nombre": "X", "categoria": "Sillas", "precio": 1, "disponible": True,
        "descripcion": "d", "imagenUrl": "/x.png", "createdAt": "2020",
        "detalles": {"Medidas": "1x1"}, "id": "abc",
    }])
    assert set(r["productos"][0]) <= router.CAMPOS_QUE_VIAJAN


@pytest.mark.parametrize("args", [None, {}])
def test_sin_argumentos_devuelve_el_catalogo_acotado(args):
    r = router.ejecutar(router.HERRAMIENTA_CATALOGO, args, PRODUCTOS)
    assert r["n"] == 3
