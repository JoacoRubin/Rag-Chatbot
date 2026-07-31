"""
Tests de las métricas de evaluación (Tier 1.1).

Son funciones PURAS (matemática sobre listas y vectores): no tocan Chroma, ni el
modelo, ni Gemini. Por eso corren gratis y en milisegundos. La corrida real del
golden set contra el RAG vive en eval/run_eval.py (esa sí consume cuota).

TDD: se escriben ANTES de eval/metrics.py (arrancan en rojo).
"""
from eval.metrics import (cosine_similarity, desglose, dispersion, hit_rate,
                          resumen, retrieval_hit, seccion_hit)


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


# ─── Síntesis: TODAS las fuentes, no cualquiera ───────────────────────────────
# Una pregunta que exige combinar dos documentos no se aprueba recuperando uno.
# `fuente_esperada` significa "basta con una" (redundancia legítima del corpus);
# `fuentes_requeridas` significa "tienen que estar todas". Sin esta distinción,
# un caso de síntesis se aprueba a medias y la métrica no mide lo que promete.


def test_sintesis_exige_todas_las_fuentes():
    assert retrieval_hit(["a.txt", "b.txt"], fuentes_requeridas=["a.txt", "b.txt"]) is True


def test_sintesis_falla_si_falta_una_fuente():
    assert retrieval_hit(["a.txt"], fuentes_requeridas=["a.txt", "b.txt"]) is False


def test_sintesis_tolera_fuentes_de_mas():
    """Traer contexto extra no es un error: lo que importa es que estén las dos."""
    assert retrieval_hit(["a.txt", "z.txt", "b.txt"],
                         fuentes_requeridas=["a.txt", "b.txt"]) is True


def test_las_requeridas_tienen_prioridad_sobre_las_aceptables():
    assert retrieval_hit(["a.txt"], fuente_esperada=["a.txt"],
                         fuentes_requeridas=["a.txt", "b.txt"]) is False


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


# ─── Sección: la señal fina que el hit de archivo esconde ─────────────────────


def test_seccion_hit_encuentra_la_seccion():
    assert seccion_hit(["1. COBERTURA DE LA GARANTÍA", "4. TAPICERÍA"],
                       "COBERTURA DE LA GARANTÍA") is True


def test_seccion_hit_falla_si_trajo_otra_seccion_del_mismo_archivo():
    """El caso real que lo motivó: archivo correcto, sección equivocada,
    respuesta mal. `retrieval_hit` daba HIT y tapaba el problema."""
    assert seccion_hit(["4. TAPICERÍA", "2. QUÉ NO CUBRE LA GARANTÍA"],
                       "COBERTURA DE LA GARANTÍA") is False


def test_seccion_hit_no_aplica_sin_seccion_esperada():
    assert seccion_hit(["lo que sea"], None) is None
    assert seccion_hit(["lo que sea"], "") is None


def test_seccion_hit_acepta_una_lista():
    """El FAQ resume las políticas: la respuesta vive en la sección de la
    política Y en la del FAQ. Cualquiera de las dos es un acierto."""
    assert seccion_hit(["ENVÍOS"], ["2. COSTOS DE ENVÍO", "ENVÍOS"]) is True
    assert seccion_hit(["2. CAMBIOS"], ["2. COSTOS DE ENVÍO", "ENVÍOS"]) is False


def test_seccion_hit_tolera_secciones_vacias():
    assert seccion_hit(["", None, "1. COBERTURA"], "COBERTURA") is True


# ─── Dispersión entre corridas ────────────────────────────────────────────────
# Medido en este proyecto: dos corridas idénticas del mismo golden set, con
# temperatura 0, difieren. Un número suelto invita a leer como mejora lo que es
# ruido; el rango dice a partir de qué diferencia empieza a significar algo.


def test_dispersion_reporta_promedio_y_rango():
    d = dispersion([0.93, 0.97, 0.95])
    assert d["n"] == 3
    assert d["promedio"] == 0.95
    assert d["min"] == 0.93
    assert d["max"] == 0.97
    assert d["rango"] == 0.04


def test_una_sola_corrida_tiene_rango_cero():
    """Con una sola medición no se sabe nada de la dispersión, y el rango 0 lo
    dice honestamente: no es 'estable', es 'no medido'."""
    assert dispersion([0.9])["rango"] == 0.0


def test_dispersion_sin_datos_no_rompe():
    assert dispersion([]) == {"n": 0}


# ─── Desglose por dificultad ──────────────────────────────────────────────────
# Un promedio único mezcla dos preguntas distintas: "¿rompí algo que andaba?" y
# "¿cuánto me falta en lo difícil?". Separadas, el mismo número informa el doble.


def test_desglose_separa_los_grupos():
    d = desglose(["facil", "facil", "dificil"], [True, True, False], [0.9, 0.9, 0.5])
    assert d["facil"]["retrieval_hit_rate"] == 1.0
    assert d["dificil"]["retrieval_hit_rate"] == 0.0
    assert d["facil"]["n"] == 2
    assert d["dificil"]["n"] == 1


def test_el_desglose_respeta_los_no_aplica():
    d = desglose(["dificil", "dificil"], [None, True], [1.0, 0.8])
    assert d["dificil"]["n"] == 2
    assert d["dificil"]["n_con_fuente_esperada"] == 1
    assert d["dificil"]["retrieval_hit_rate"] == 1.0


def test_desglose_vacio_no_rompe():
    assert desglose([], [], []) == {}


def test_el_resumen_excluye_los_no_aplica_del_hit_rate():
    """El bug que esto arregla: con 9 aciertos, 2 fallos y 2 negativos, el hit
    rate informado era 9/13 = 0.69. Los negativos no podían acertar nunca: el
    número real es 9/11 = 0.82. Una métrica que castiga lo imposible miente."""
    r = resumen([True] * 9 + [False] * 2 + [None] * 2, [0.9] * 13)
    assert r["retrieval_hit_rate"] == 0.818
    assert r["n"] == 13
    assert r["n_con_fuente_esperada"] == 11
