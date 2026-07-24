"""
Tests de las piezas puras del hybrid search (Tier 2.4).

El tokenizador y la fusión RRF no tocan Chroma ni el modelo: son funciones puras,
testeables gratis. La búsqueda hybrid completa (search) necesita la colección y
se valida con la evaluación (eval/run_eval.py).

TDD: se escriben ANTES de la implementación (arrancan en rojo).
"""
import pytest

from rag.retrieval import _ranking_por_score, _rrf, _tokenizar


def test_tokenizar_pasa_a_minusculas_y_separa_palabras():
    assert _tokenizar("Ropero Nórdico-2024, ¡oferta!") == ["ropero", "nórdico", "2024", "oferta"]


def test_ranking_por_score_ordena_de_mayor_a_menor():
    assert _ranking_por_score([0.1, 0.9, 0.5]) == [1, 2, 0]


def test_rrf_gana_el_indice_bien_rankeado_en_ambas_listas():
    # El índice 2 sale primero en las dos listas → debe ganar la fusión.
    fusion = _rrf([[2, 0, 1], [2, 1, 0]])
    assert max(fusion, key=fusion.get) == 2


def test_rrf_suma_las_contribuciones_de_cada_lista():
    # Índice 0, primero (rango 0) en dos listas: 1/(k+0) + 1/(k+0) con k=60.
    fusion = _rrf([[0], [0]], k=60)
    assert fusion[0] == pytest.approx(2 / 60)
