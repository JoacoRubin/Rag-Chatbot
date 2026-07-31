"""
Tests de la matemática del retrieval: similitud coseno y MMR.

No tocan Chroma ni el modelo de embeddings (son funciones puras sobre vectores),
así que corren en milisegundos y sin gastar nada. Blindan el reranking antes de
que le agreguemos el umbral de relevancia.
"""
import numpy as np

from rag.retrieval import _cos, _mmr


def test_cos_vectores_identicos_es_uno():
    v = np.array([1.0, 2.0, 3.0])
    assert abs(_cos(v, v) - 1.0) < 1e-6


def test_cos_ortogonales_es_cero():
    assert abs(_cos(np.array([1.0, 0.0]), np.array([0.0, 1.0]))) < 1e-6


def test_cos_opuestos_es_menos_uno():
    assert abs(_cos(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) + 1.0) < 1e-6


def test_mmr_primer_elegido_es_el_mas_relevante():
    query = np.array([1.0, 0.0])
    docs = [np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([0.9, 0.1])]
    # El índice 1 es idéntico a la query → debe salir primero.
    assert _mmr(query, docs, n=1, lambda_=0.6)[0] == 1


def test_mmr_con_diversidad_evita_el_duplicado():
    query = np.array([1.0, 0.0])
    # d0 y d1 son idénticos (redundantes); d2 es diverso.
    docs = [np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    # lambda_=0 → pura diversidad tras el primer pick: debe evitar el clon (índice 1).
    elegidos = _mmr(query, docs, n=2, lambda_=0.0)
    assert elegidos == [0, 2]


def test_mmr_pura_relevancia_ignora_diversidad():
    query = np.array([1.0, 0.0])
    docs = [np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    # lambda_=1 → solo relevancia: el segundo pick es el otro clon relevante (índice 1).
    assert _mmr(query, docs, n=2, lambda_=1.0) == [0, 1]


def test_mmr_no_devuelve_mas_de_los_que_hay():
    query = np.array([1.0, 0.0])
    docs = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    assert len(_mmr(query, docs, n=5, lambda_=0.6)) == 2


# ─── MMR con la relevancia FUSIONADA del hybrid ───────────────────────────────
# El bug que esto arregla, encontrado midiendo: `search()` calculaba RRF(semántico,
# BM25) para armar el pool y después llamaba a `_mmr` pasándole SOLO embeddings.
# MMR recalculaba la relevancia como coseno crudo y tiraba la fusión. Resultado:
# BM25 no influía en la selección final —solo decidía quién entraba al pool— y el
# hybrid search quedaba decorativo.
#
# Caso real medido: el chunk con la respuesta salía 1º en BM25 y 1º en RRF, entraba
# al pool... y MMR lo descartaba. Justo el caso de uso que justifica el hybrid.

from rag.retrieval import _normalizar  # noqa: E402


def test_normalizar_lleva_a_cero_uno():
    assert _normalizar([1.0, 3.0, 2.0]) == [0.0, 1.0, 0.5]


def test_normalizar_valores_iguales_no_divide_por_cero():
    assert _normalizar([5.0, 5.0]) == [1.0, 1.0]


def test_normalizar_lista_vacia():
    assert _normalizar([]) == []


def test_mmr_usa_la_relevancia_fusionada_si_se_la_pasan():
    """El doc 1 es el peor por coseno pero el mejor según la fusión: gana él."""
    query = np.array([1.0, 0.0])
    docs = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]   # 0 idéntico, 1 ortogonal
    assert _mmr(query, docs, n=1, lambda_=1.0) == [0]                       # sin fusión
    assert _mmr(query, docs, n=1, lambda_=1.0, relevancia=[0.0, 1.0]) == [1]  # con fusión


def test_sin_relevancia_explicita_sigue_usando_el_coseno():
    """Compatibilidad: quien no pase la fusión mantiene el comportamiento viejo."""
    query = np.array([1.0, 0.0])
    docs = [np.array([0.0, 1.0]), np.array([1.0, 0.0])]
    assert _mmr(query, docs, n=1, lambda_=0.6)[0] == 1


def test_la_relevancia_fusionada_convive_con_la_diversidad():
    """Con lambda 0 manda la diversidad, aunque la fusión diga otra cosa."""
    query = np.array([1.0, 0.0])
    docs = [np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    elegidos = _mmr(query, docs, n=2, lambda_=0.0, relevancia=[1.0, 0.9, 0.0])
    assert 2 in elegidos, "el duplicado tiene que perder contra el diverso"
