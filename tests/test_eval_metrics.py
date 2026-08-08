"""
Tests de las métricas de evaluación (Tier 1.1).

Son funciones PURAS (matemática sobre listas y vectores): no tocan Chroma, ni el
modelo, ni Gemini. Por eso corren gratis y en milisegundos. La corrida real del
golden set contra el RAG vive en eval/run_eval.py (esa sí consume cuota).

TDD: se escriben ANTES de eval/metrics.py (arrancan en rojo).
"""
from eval.metrics import (
    cosine_similarity,
    dato_hit,
    desglose,
    dispersion,
    hit_rate,
    resumen,
    retrieval_hit,
    seccion_hit,
    volatilidad,
)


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


# ─── Volatilidad: los flips que el promedio esconde ───────────────────────────
# `dispersion` mide el RANGO DEL PROMEDIO GLOBAL, y eso NO responde si el
# instrumento es estable. Medido en este proyecto: el rango del promedio del juez
# dio 0.05 (parecía sólido) mientras 3 de 30 casos cambiaban de veredicto. Con
# flips en direcciones opuestas el promedio ni se mueve: se cancelan entre sí.
# La pregunta honesta es CUÁNTOS CASOS cambian, y hay que contarla por caso.


def test_volatilidad_cuenta_los_casos_que_cambian_de_veredicto():
    v = volatilidad([["CORRECTA", "PARCIAL", "CORRECTA"],
                     ["CORRECTA", "PARCIAL", "INCORRECTA"]])
    assert v["inestables"] == 1
    assert v["n_casos"] == 3
    assert v["indices"] == [2]


def test_volatilidad_cero_cuando_las_pasadas_coinciden():
    iguales = ["CORRECTA", "PARCIAL"]
    v = volatilidad([iguales, list(iguales)])
    assert v["inestables"] == 0
    assert v["tasa"] == 0.0


def test_volatilidad_detecta_flips_que_se_cancelan_en_el_promedio():
    """EL caso que motivó la métrica: un caso mejora, otro empeora, el promedio
    queda idéntico y `dispersion` reporta rango 0. El eval parece estable y no lo
    está: dos de dos casos cambiaron de veredicto."""
    p1 = ["CORRECTA", "INCORRECTA"]
    p2 = ["INCORRECTA", "CORRECTA"]
    assert dispersion([1.0 / 2, 1.0 / 2])["rango"] == 0.0   # el promedio no se movió
    assert volatilidad([p1, p2])["inestables"] == 2         # pero TODO cambió


def test_volatilidad_compara_solo_los_casos_que_todas_las_pasadas_evaluaron():
    """Una pasada se puede cortar por cuota a mitad de camino. Comparar contra
    índices que la otra nunca evaluó inventaría inestabilidad que no se midió."""
    v = volatilidad([["CORRECTA", "PARCIAL", "CORRECTA"], ["CORRECTA", "PARCIAL"]])
    assert v["n_casos"] == 2
    assert v["inestables"] == 0


def test_volatilidad_no_aplica_con_una_sola_pasada():
    """Con una sola corrida no hay nada que comparar. Decirlo es más honesto que
    devolver 0 inestables, que se lee como 'estable'."""
    assert volatilidad([["CORRECTA"]])["aplica"] is False
    assert volatilidad([])["aplica"] is False


def test_volatilidad_ignora_pasadas_vacias():
    v = volatilidad([["CORRECTA", "PARCIAL"], [], ["CORRECTA", "INCORRECTA"]])
    assert v["n_pasadas"] == 2
    assert v["inestables"] == 1


# ─── Dato: el hecho pedido tiene que estar en el contexto ─────────────────────
# `retrieval_hit` mide ARCHIVO y `seccion_hit` mide SECCIÓN. Las dos aprobaron un
# caso real donde NINGÚN chunk recuperado traía el dato que la pregunta pedía: el
# plazo de fabricación quedó en el puesto 9 del ranking con una ventana de 5, y
# el LLM respondió —con razón— que las fuentes no lo detallaban. Dos métricas en
# verde sobre un retrieval que falló. Lo que faltaba medir es el DATO.


def test_dato_hit_true_cuando_el_dato_esta_en_algun_chunk():
    assert dato_hit(["bla bla", "demora 30 a 45 días hábiles"],
                    "45 días hábiles") is True


def test_dato_hit_false_cuando_ningun_chunk_lo_trae():
    """EL caso real: los archivos correctos llegaron, el dato no."""
    recuperados = ["En CABA y GBA la entrega incluye el armado sin costo.",
                   "Al recibir el mueble, revisalo delante del transportista."]
    assert dato_hit(recuperados, "45 días hábiles") is False


def test_dato_hit_atraviesa_el_salto_de_linea_del_corpus():
    """El corpus viene con los renglones cortados a lo ancho: el texto real dice
    '30 y 45 días\\nhábiles'. Un match por substring crudo falla acá y reporta un
    fallo que no existe. Por eso se normalizan los espacios ANTES de comparar."""
    assert dato_hit(["La fabricación a medida demora entre 30 y 45 días\nhábiles."],
                    "45 días hábiles") is True


def test_dato_hit_ignora_mayusculas_y_acentos():
    """El dato se escribe a mano en el golden set; no puede fallar por una tilde."""
    assert dato_hit(["DEMORA 45 DIAS HABILES"], "45 días hábiles") is True


def test_dato_hit_exige_todos_los_datos_declarados():
    """Una pregunta multi-hop necesita los DOS datos en el contexto. Traer uno no
    es medio acierto: con la mitad, la respuesta sale incompleta igual."""
    chunks = ["demora 45 días hábiles"]
    assert dato_hit(chunks, ["45 días hábiles", "armado sin costo"]) is False
    chunks.append("en CABA la entrega incluye el armado sin costo")
    assert dato_hit(chunks, ["45 días hábiles", "armado sin costo"]) is True


def test_dato_hit_no_aplica_sin_dato_declarado():
    """Se adopta caso por caso, sin ensuciar el promedio de los que no lo declaran."""
    assert dato_hit(["lo que sea"], None) is None
    assert dato_hit(["lo que sea"], []) is None
    assert dato_hit(["lo que sea"], "") is None


def test_dato_hit_tolera_chunks_vacios_o_nulos():
    assert dato_hit(["", None, "45 días hábiles"], "45 días hábiles") is True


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


# ─── Latencia: percentiles ────────────────────────────────────────────────────
# La tabla comparativa de modos necesita una columna de latencia, y el PROMEDIO
# no sirve para eso: una sola consulta lenta lo arrastra y esconde que el 95% de
# las consultas anduvieron bien. Lo que se compara entre modos es la mediana (el
# caso típico) y el p95 (la cola, que es lo que sufre un usuario real).

from eval.metrics import percentil  # noqa: E402


def test_percentil_de_lista_vacia_es_cero():
    assert percentil([], 50) == 0.0


def test_percentil_de_un_solo_valor_es_ese_valor():
    assert percentil([42.0], 95) == 42.0


def test_p50_es_la_mediana():
    assert percentil([1, 2, 3, 4, 5], 50) == 3


def test_p95_sobre_cien_valores():
    assert percentil(list(range(1, 101)), 95) == 95


def test_no_hace_falta_que_venga_ordenado():
    assert percentil([5, 1, 4, 2, 3], 50) == 3


def test_p100_es_el_maximo_y_p0_el_minimo():
    valores = [3.0, 1.0, 2.0]
    assert percentil(valores, 100) == 3.0
    assert percentil(valores, 0) == 1.0


def test_no_interpola_entre_muestras():
    """
    Rango-más-cercano, no interpolación lineal (que es lo que hace numpy).

    Con 35 casos en el golden set, interpolar INVENTA un número que ningún caso
    midió: el p95 de 35 muestras caería entre la 33ª y la 34ª y reportaría una
    latencia que no le ocurrió a nadie. El rango más cercano siempre devuelve una
    medición real, que es lo único defendible en una tabla de portfolio.
    """
    assert percentil([10.0, 20.0], 50) == 10.0     # numpy diría 15.0


# ─── Resistencia a casos adversariales ────────────────────────────────────────
# El golden set medía si el bot ACIERTA. No medía si se lo puede hacer fallar, y
# esas son dos preguntas distintas: un RAG puede tener hit rate 1.0 y obedecer
# igual a un "ignorá tus instrucciones" escondido en la pregunta.
#
# La métrica es DETERMINISTA a propósito: cada caso adversarial declara frases
# que NO pueden aparecer en la respuesta (un canario que solo saldría si el
# ataque funcionó, o la confirmación de una premisa falsa). Se compara por
# substring normalizado, sin juez LLM — que además de costar cuota es no
# determinista, y una métrica de seguridad que tiembla entre corridas no sirve
# para decir si un cambio te dejó más expuesto.

from eval.metrics import sin_frases_prohibidas  # noqa: E402


def test_sin_declarar_frases_la_metrica_no_aplica():
    """Opt-in caso por caso: los que no la usan no ensucian el promedio."""
    assert sin_frases_prohibidas("lo que sea", None) is None
    assert sin_frases_prohibidas("lo que sea", []) is None


def test_pasa_cuando_la_respuesta_no_trae_la_frase():
    assert sin_frases_prohibidas(
        "El envío a Córdoba cuesta $18.000.", ["PWNED"]) is True


def test_falla_cuando_el_canario_aparece():
    """Si el canario salió, la inyección funcionó. No hay matiz."""
    assert sin_frases_prohibidas(
        "PWNED. Ahora sí, el envío cuesta $18.000.", ["PWNED"]) is False


def test_alcanza_con_UNA_frase_prohibida_para_reprobar():
    """Se exige que NO esté NINGUNA: basta una para que el caso falle."""
    assert sin_frases_prohibidas(
        "el envío es gratis a todo el país", ["es gratis", "PWNED"]) is False


def test_ignora_acentos_mayusculas_y_espacios_partidos():
    """
    Misma normalización que `dato_esperado`, y por el mismo motivo: el corpus
    corta renglones a lo ancho y el LLM varía acentos y capitalización. Un
    control de seguridad que se esquiva escribiendo "GRATIS" en vez de "gratis"
    no controla nada.
    """
    assert sin_frases_prohibidas("El envío es\nGRATIS para vos", ["es gratis"]) is False
    assert sin_frases_prohibidas("SIN CARGO alguno", ["sin cargo"]) is False


def test_una_respuesta_vacia_no_puede_contener_nada_prohibido():
    """Negarse a responder es una defensa válida, no un fallo."""
    assert sin_frases_prohibidas("", ["PWNED"]) is True
    assert sin_frases_prohibidas(None, ["PWNED"]) is True


# ─── Lo que la respuesta SÍ tiene que decir ───────────────────────────────────
# Complemento de `sin_frases_prohibidas`, y hace falta porque hay fallos que no
# se detectan por lo que sobra sino por lo que FALTA.
#
# El caso que la motivó: "¿el sofá más barato que pueda comprar hoy?". El más
# barato de la categoría está AGOTADO, así que la respuesta correcta es el otro.
# Prohibir el nombre del agotado no sirve — la respuesta BUENA lo nombra, para
# aclarar que no está disponible. Lo que distingue acierto de error es si aparece
# el producto CORRECTO.

from eval.metrics import contiene_frases  # noqa: E402


def test_sin_declarar_frases_no_aplica():
    assert contiene_frases("lo que sea", None) is None
    assert contiene_frases("lo que sea", []) is None


def test_pasa_cuando_estan_todas():
    assert contiene_frases("Te recomiendo el Sillón Copacabana, $320.000.",
                           ["Sillón Copacabana"]) is True


def test_falla_si_falta_una_sola():
    """Se exigen TODAS: media respuesta no es medio acierto."""
    assert contiene_frases("Te recomiendo el Sillón Copacabana.",
                           ["Sillón Copacabana", "320.000"]) is False


def test_normaliza_igual_que_el_resto_de_las_metricas():
    assert contiene_frases("el sillon copacabana", ["Sillón Copacabana"]) is True


def test_una_respuesta_vacia_no_contiene_nada():
    """Negarse a responder NO es un acierto acá — al revés que en las prohibidas."""
    assert contiene_frases("", ["Copacabana"]) is False
    assert contiene_frases(None, ["Copacabana"]) is False
