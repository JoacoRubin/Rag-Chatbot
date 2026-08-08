"""
Tests de los MODOS de retrieval (vector / hybrid / hybrid_mmr).

Por qué existen los modos: hasta ahora `search()` estaba cableado a hybrid+MMR,
así que la pregunta "¿cuánto aporta cada etapa?" no se podía contestar con una
medición — solo con el argumento de que el paper dice que sirve. Poder apagar
BM25 y MMR por separado convierte esa creencia en tres filas de una tabla.

La selección se extrajo a `_seleccionar`, que recibe vectores y scores ya
calculados: no toca Chroma ni el modelo, así que estos tests corren en
milisegundos y sin cuota. La búsqueda completa se sigue validando con
`eval/run_eval.py --solo-retrieval`.

TDD: se escriben ANTES de la implementación (arrancan en rojo).
"""
import numpy as np
import pytest

from rag.retrieval import MODOS, _seleccionar

# Escenario compartido: la query apunta a [1, 0].
#   d0 → idéntico a la query (campeón SEMÁNTICO)
#   d1 → ortogonal, coseno 0 (invisible para la semántica)
#   d2 → intermedio
QUERY = np.array([1.0, 0.0])
DOCS = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.5, 0.5])]
SIM = [1.0, 0.0, 0.7071]
# d1 es el campeón LÉXICO: la palabra exacta está ahí y en ningún otro lado.
# Es el caso que justifica tener hybrid search — un código de producto que la
# semántica no puede ver.
BM25 = [0.0, 10.0, 0.0]


def test_modo_vector_deja_afuera_al_campeon_lexico():
    """Sin BM25, d1 es invisible: coseno 0 lo manda al último puesto."""
    assert _seleccionar("vector", QUERY, DOCS, SIM, None, 2) == [0, 2]


def test_modo_hybrid_rescata_al_campeon_lexico():
    """La fusión RRF lo sube: ese rescate es TODO el aporte de la señal léxica."""
    assert 1 in _seleccionar("hybrid", QUERY, DOCS, SIM, BM25, 2)


def test_modo_vector_no_necesita_scores_lexicos():
    """
    No es cosmético: es lo que hace honesta la columna de latencia de la tabla.

    Si el modo `vector` calculara el BM25 igual y después lo descartara, estaría
    pagando el costo del hybrid sin usarlo, y la comparación mediría dos veces la
    misma cuenta. Aceptar `None` obliga a que quien llama no lo construya.
    """
    assert _seleccionar("vector", QUERY, DOCS, SIM, None, 1) == [0]


# ─── MMR: la etapa de diversidad ──────────────────────────────────────────────
# Escenario aparte, porque para ver lo que hace MMR hacen falta CLONES: d0 y d1
# son el mismo vector. Sin MMR los dos entran (son los dos más relevantes) y el
# contexto trae dos veces lo mismo; con MMR el segundo puesto se lo lleva el
# diverso. Esa es la diferencia que la tabla tiene que poder mostrar.
DOCS_CLONES = [np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0])]
SIM_CLONES = [1.0, 1.0, 0.0]
BM25_CLONES = [0.0, 0.0, 0.0]


def test_modo_hybrid_se_queda_con_los_dos_clones():
    elegidos = _seleccionar("hybrid", QUERY, DOCS_CLONES, SIM_CLONES, BM25_CLONES, 2)
    assert elegidos == [0, 1], "sin MMR nada penaliza la redundancia"


def test_modo_hybrid_mmr_cambia_el_clon_por_el_diverso():
    elegidos = _seleccionar("hybrid_mmr", QUERY, DOCS_CLONES, SIM_CLONES, BM25_CLONES, 2)
    assert 2 in elegidos, "MMR tiene que sacar el duplicado y traer el diverso"
    assert 1 not in elegidos


# ─── Contrato del parámetro ───────────────────────────────────────────────────


def test_el_default_es_hybrid_mmr():
    """
    EL test que protege producción.

    Agregar modos es una herramienta de MEDICIÓN; no puede cambiar lo que corre.
    Si el default se moviera, la tabla compararía contra un baseline que ya no es
    el sistema desplegado — y encima el golden set entero cambiaría de valor sin
    que nadie tocara el retrieval.
    """
    con_default = _seleccionar("hybrid_mmr", QUERY, DOCS_CLONES, SIM_CLONES,
                               BM25_CLONES, 2)
    from rag import retrieval
    assert retrieval.MODO_DEFAULT == "hybrid_mmr"
    assert _seleccionar(retrieval.MODO_DEFAULT, QUERY, DOCS_CLONES, SIM_CLONES,
                        BM25_CLONES, 2) == con_default


def test_un_modo_desconocido_falla_fuerte():
    """
    Nada de caerse al default en silencio.

    Un typo en `--modo hibrido` que devolviera hybrid_mmr produciría una fila de
    la tabla con el nombre de un modo y los números de otro. Un benchmark que
    miente es peor que no tenerlo.
    """
    with pytest.raises(ValueError, match="hibrido"):
        _seleccionar("hibrido", QUERY, DOCS, SIM, BM25, 2)


def test_modos_declara_exactamente_los_tres_soportados():
    assert MODOS == ("vector", "hybrid", "hybrid_mmr")


def test_ningun_modo_devuelve_mas_de_los_que_hay():
    for modo in MODOS:
        scores = None if modo == "vector" else BM25
        assert len(_seleccionar(modo, QUERY, DOCS, SIM, scores, 99)) == len(DOCS)
