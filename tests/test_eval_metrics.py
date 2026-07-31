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


# ─── Varias fuentes aceptables ────────────────────────────────────────────────
# Un corpus real tiene redundancia legítima: un FAQ resume lo que dicen las
# políticas. Si la respuesta vive de verdad en dos documentos, recuperar
# cualquiera de los dos es un acierto — exigir uno puntual mide la casualidad de
# cuál quedó primero, no la calidad del retrieval.


def test_acepta_una_lista_de_fuentes_validas():
    assert retrieval_hit(["faq.txt"], ["politica.txt", "faq.txt"]) is True


def test_falla_si_no_esta_ninguna_de_las_fuentes_validas():
    assert retrieval_hit(["otra.txt"], ["politica.txt", "faq.txt"]) is False


# ─── Casos negativos: NO APLICA, que no es lo mismo que fallar ────────────────


def test_el_caso_negativo_no_aplica_al_hit_rate():
    """El retrieval SIEMPRE devuelve K chunks: el umbral se aplica después, en la
    generación. Así que un caso negativo nunca puede 'acertar' el retrieval —
    contarlo como MISS ensucia la métrica con un fracaso imposible de evitar.
    Lo que se mide en un negativo es la RESPUESTA (el juez), no el retrieval."""
    assert retrieval_hit(["a.txt"], None) is None
    assert retrieval_hit([], None) is None


def test_hit_rate_calcula_la_fraccion():
    assert hit_rate([True, True, False, False]) == 0.5
    assert hit_rate([True, True]) == 1.0
    assert hit_rate([]) == 0.0


def test_hit_rate_ignora_los_no_aplica():
    assert hit_rate([True, None, False, None]) == 0.5
    assert hit_rate([True, True, None]) == 1.0


def test_hit_rate_sin_casos_aplicables_no_divide_por_cero():
    assert hit_rate([None, None]) == 0.0


def test_cosine_identicos_es_uno_y_ortogonales_cero():
    assert abs(cosine_similarity([1, 2, 3], [1, 2, 3]) - 1.0) < 1e-6
    assert abs(cosine_similarity([1, 0], [0, 1])) < 1e-6


def test_resumen_agrega_hits_y_similitudes():
    r = resumen([True, False], [0.8, 0.6])
    assert r["n"] == 2
    assert r["retrieval_hit_rate"] == 0.5
    assert r["answer_similarity_promedio"] == 0.7


def test_el_resumen_excluye_los_no_aplica_del_hit_rate():
    """El bug que esto arregla: con 9 aciertos, 2 fallos y 2 negativos, el hit
    rate informado era 9/13 = 0.69. Los negativos no podían acertar nunca: el
    número real es 9/11 = 0.82. Una métrica que castiga lo imposible miente."""
    r = resumen([True] * 9 + [False] * 2 + [None] * 2, [0.9] * 13)
    assert r["retrieval_hit_rate"] == 0.818
    assert r["n"] == 13
    assert r["n_con_fuente_esperada"] == 11
