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
