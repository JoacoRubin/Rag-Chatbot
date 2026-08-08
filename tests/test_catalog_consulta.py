"""
La consulta determinística del catálogo: la mitad del router que NO es el LLM.

Por qué existe. Hasta ahora el catálogo ENTERO viajaba dentro del prompt en cada
pregunta, y ordenar por precio o filtrar por stock quedaba a cargo de Gemini. Eso
es pedirle a un modelo de lenguaje que haga aritmética y ordenamiento — la clase
de tarea donde falla de maneras difíciles de detectar, porque la respuesta SUENA
bien. "El sillón más barato con stock" es exactamente ese caso.

El router invierte los roles: el LLM decide QUÉ preguntar (categoría, si exige
stock, cómo ordenar) y **la aplicación ejecuta la consulta**. Ordenar 11 productos
por precio es un `sorted()`, no una tarea de inferencia.

Estas funciones son puras: reciben la lista de productos y devuelven otra. Sin
LLM, sin red, cero cuota.

TDD: se escriben ANTES de `catalog.consultar` (arrancan en rojo).
"""
import pytest

from rag import catalog

PRODUCTOS = [
    {"nombre": "Butaca Mendoza", "categoria": "Sillas", "precio": 95000,
     "disponible": True},
    {"nombre": "Sillón Copacabana", "categoria": "Sofás", "precio": 320000,
     "disponible": True},
    {"nombre": "Sofá Patagonia", "categoria": "Sofás", "precio": 210000,
     "disponible": False},
    {"nombre": "Mesa Belgrano", "categoria": "Mesas", "precio": 150000,
     "disponible": True},
    {"nombre": "Silla Tucumán", "categoria": "Sillas", "precio": 48000,
     "disponible": True},
]


def _nombres(resultado):
    return [p["nombre"] for p in resultado]


# ─── Filtros ──────────────────────────────────────────────────────────────────


def test_sin_filtros_devuelve_todo():
    assert len(catalog.consultar(PRODUCTOS)) == len(PRODUCTOS)


def test_filtra_por_categoria_sin_importar_mayusculas_ni_acentos():
    """
    El LLM va a escribir "sofas", "Sofás" o "SOFA" según le pinte. Un filtro
    sensible a la tilde devolvería vacío y el bot diría "no tenemos sofás"
    teniendo dos — un fallo que se lee como falta de stock, no como bug.
    """
    for escrito in ("Sofás", "sofas", "SOFAS", "sofá"):
        assert len(catalog.consultar(PRODUCTOS, categoria=escrito)) == 2, escrito


def test_una_categoria_inexistente_devuelve_vacio_y_no_todo():
    """
    Devolver todo ante un filtro que no matchea es el peor default posible: el
    modelo pidió sillones y recibiría mesas, sin ninguna señal de que el filtro
    no se aplicó.
    """
    assert catalog.consultar(PRODUCTOS, categoria="Hamacas") == []


def test_solo_con_stock_excluye_lo_agotado():
    """
    La regla de negocio que el prompt ya intentaba sostener por texto: nunca
    ofrecer como disponible algo agotado. Acá deja de depender de que el modelo
    lea bien y pasa a ser un filtro.
    """
    resultado = catalog.consultar(PRODUCTOS, solo_con_stock=True)
    assert "Sofá Patagonia" not in _nombres(resultado)
    assert len(resultado) == 4


def test_los_filtros_se_combinan():
    resultado = catalog.consultar(PRODUCTOS, categoria="Sofás", solo_con_stock=True)
    assert _nombres(resultado) == ["Sillón Copacabana"]


# ─── Orden ────────────────────────────────────────────────────────────────────


def test_orden_por_precio_ascendente():
    assert _nombres(catalog.consultar(PRODUCTOS, orden="precio_asc"))[0] == "Silla Tucumán"


def test_orden_por_precio_descendente():
    assert _nombres(catalog.consultar(PRODUCTOS, orden="precio_desc"))[0] == "Sillón Copacabana"


def test_el_mas_barato_CON_STOCK_no_es_el_mas_barato_a_secas():
    """
    EL caso que motivó todo el router.

    "El sofá más barato que tenga stock" son dos operaciones encadenadas —filtrar
    y después ordenar— y el resultado correcto NO es el primero de la lista
    ordenada sin filtrar. Metiendo el catálogo entero en el prompt, esto queda
    a criterio del modelo; acá es un `sorted()` sobre un filtro.
    """
    resultado = catalog.consultar(PRODUCTOS, categoria="Sofás",
                                  solo_con_stock=True, orden="precio_asc")
    assert _nombres(resultado) == ["Sillón Copacabana"], (
        "El más barato de la categoría es el Patagonia ($210.000), pero está "
        "AGOTADO: la respuesta correcta es el Copacabana ($320.000).")


def test_un_orden_desconocido_no_rompe_ni_reordena_al_azar():
    """
    El LLM puede inventar un valor. Ante uno que no existe se devuelve el orden
    natural en vez de explotar: la consulta sigue siendo útil aunque el
    ordenamiento no se haya podido aplicar.
    """
    assert _nombres(catalog.consultar(PRODUCTOS, orden="por_simpatia")) == _nombres(
        catalog.consultar(PRODUCTOS))


def test_los_productos_sin_precio_no_rompen_el_orden():
    """La API es externa: un campo faltante no puede tumbar la consulta."""
    con_hueco = PRODUCTOS + [{"nombre": "Sin precio", "categoria": "Mesas"}]
    assert len(catalog.consultar(con_hueco, orden="precio_asc")) == 6


# ─── Límite ───────────────────────────────────────────────────────────────────


def test_el_limite_recorta_despues_de_ordenar():
    """
    Recortar ANTES de ordenar daría los N primeros de la lista original y después
    los ordenaría entre sí: el "más barato" saldría de una muestra arbitraria.
    """
    resultado = catalog.consultar(PRODUCTOS, orden="precio_asc", limite=2)
    assert _nombres(resultado) == ["Silla Tucumán", "Butaca Mendoza"]


def test_el_limite_tiene_un_techo_duro():
    """
    Es defensa de cuota: cada producto devuelto viaja al prompt de la segunda
    llamada. Un `limite=9999` inventado por el modelo mandaría el catálogo entero
    al LLM y borraría el ahorro que justifica el router.
    """
    assert len(catalog.consultar(PRODUCTOS, limite=9999)) <= catalog.CONSULTA_MAX_ITEMS


def test_un_limite_absurdo_no_devuelve_lista_vacia():
    assert catalog.consultar(PRODUCTOS, limite=0) != []
    assert catalog.consultar(PRODUCTOS, limite=-3) != []


# ─── Contrato con el LLM ──────────────────────────────────────────────────────


def test_las_categorias_se_publican_para_el_modelo():
    """
    El modelo tiene que saber qué categorías EXISTEN o va a inventar filtros que
    no matchean nada. Se derivan del catálogo vivo, no de una lista hardcodeada
    que quedaría vieja al primer producto nuevo.
    """
    assert set(catalog.categorias(PRODUCTOS)) == {"Sillas", "Sofás", "Mesas"}


def test_las_categorias_salen_ordenadas_y_sin_repetir():
    assert catalog.categorias(PRODUCTOS) == sorted(set(catalog.categorias(PRODUCTOS)))


@pytest.mark.parametrize("orden", ["precio_asc", "precio_desc"])
def test_los_ordenes_declarados_son_los_soportados(orden):
    assert orden in catalog.CONSULTA_ORDENES
