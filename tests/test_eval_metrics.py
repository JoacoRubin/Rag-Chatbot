"""
Tests de las métricas de evaluación (Tier 1.1).

Son funciones PURAS (matemática sobre listas y vectores): no tocan Chroma, ni el
modelo, ni Gemini. Por eso corren gratis y en milisegundos. La corrida real del
golden set contra el RAG vive en eval/run_eval.py (esa sí consume cuota).

TDD: se escriben ANTES de eval/metrics.py (arrancan en rojo).
"""
from eval.metrics import cosine_similarity, hit_rate, resumen, retrieval_hit


def test_retrieval_hit_true_cuando_la_fuente_esperada_esta():
    assert retrieval_hit(["a.txt", "b.txt"], "b.txt") is True


def test_retrieval_hit_false_cuando_la_fuente_no_esta():
    assert retrieval_hit(["a.txt"], "b.txt") is False


def test_caso_negativo_acierta_si_no_se_recupero_nada():
    # fuente_esperada=None marca una pregunta fuera de los documentos: el acierto
    # es NO haber traído fuentes (el umbral de relevancia cortó).
    assert retrieval_hit([], None) is True
    assert retrieval_hit(["a.txt"], None) is False


def test_hit_rate_calcula_la_fraccion():
    assert hit_rate([True, True, False, False]) == 0.5
    assert hit_rate([True, True]) == 1.0
    assert hit_rate([]) == 0.0


def test_cosine_identicos_es_uno_y_ortogonales_cero():
    assert abs(cosine_similarity([1, 2, 3], [1, 2, 3]) - 1.0) < 1e-6
    assert abs(cosine_similarity([1, 0], [0, 1])) < 1e-6


def test_resumen_agrega_hits_y_similitudes():
    r = resumen([True, False], [0.8, 0.6])
    assert r["n"] == 2
    assert r["retrieval_hit_rate"] == 0.5
    assert r["answer_similarity_promedio"] == 0.7
