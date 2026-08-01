"""
Tests de COHERENCIA del golden set de evaluación.

No evalúan la calidad del RAG (eso lo hace `eval/run_eval.py`, que gasta cuota de
Gemini). Lo que cuidan es algo más básico y más traicionero: que el golden set
siga hablando de los MISMOS documentos que el pipeline tiene ingestados.

El bug que esto previene ya pasó de verdad: la colección migró de un dominio a
otro y el golden set quedó apuntando a los documentos viejos. El eval seguía
corriendo y reportando métricas — pero medía un corpus que ya no existía. Un test
verde que mide la cosa equivocada es peor que no tener test.
"""
from pathlib import Path

import yaml

from rag import config
from rag.generation import MENSAJE_SIN_CONTEXTO

GOLDEN = Path(__file__).resolve().parent.parent / "eval" / "golden_set.yaml"


def cargar_casos() -> list[dict]:
    with open(GOLDEN, encoding="utf-8") as f:
        return yaml.safe_load(f)["casos"]


def test_el_golden_set_tiene_casos():
    assert len(cargar_casos()) > 0


DIFICULTADES = {"facil", "dificil"}


def _fuentes_esperadas(caso: dict) -> list[str]:
    """Todas las fuentes que nombra un caso, sean aceptables o requeridas."""
    valor = caso.get("fuente_esperada")
    fuentes = [] if not valor else ([valor] if isinstance(valor, str) else list(valor))
    return fuentes + list(caso.get("fuentes_requeridas") or [])


ORIGENES = {"documentos", "catalogo", "ninguno"}


def _es_negativo(caso: dict) -> bool:
    """
    Negativo = `origen: ninguno`, declarado EXPLÍCITAMENTE.

    Antes se deducía de la ausencia de fuentes, y eso se volvió ambiguo: un caso
    de catálogo tampoco tiene documento esperado —y está bien que no lo tenga—
    pero sí debe responder. Deducir "negativo" de un campo faltante confundía
    "la respuesta no está en los documentos" con "no hay respuesta".
    """
    return caso.get("origen") == "ninguno"


def test_toda_fuente_esperada_existe_en_docs_dir():
    """Cada `fuente_esperada` tiene que ser un documento REAL del corpus activo."""
    disponibles = {p.name for p in config.DOCS_DIR.iterdir() if p.is_file()}
    esperadas = {f for c in cargar_casos() for f in _fuentes_esperadas(c)}
    faltantes = esperadas - disponibles
    assert not faltantes, (
        f"El golden set apunta a documentos que no están en {config.DOCS_DIR}: "
        f"{sorted(faltantes)}. Disponibles: {sorted(disponibles)}"
    )


def test_hay_al_menos_un_caso_negativo():
    """Sin caso negativo no se mide lo más importante: que el bot sepa decir que no."""
    assert any(_es_negativo(c) for c in cargar_casos())


def test_los_casos_negativos_esperan_el_mensaje_canonico():
    """El texto esperado tiene que ser EL de producción, no una paráfrasis.

    Si no, la métrica de similitud castiga una respuesta correcta solo porque el
    mensaje de fallback cambió de redacción."""
    for caso in cargar_casos():
        if _es_negativo(caso):
            assert caso["respuesta_esperada"].strip() == MENSAJE_SIN_CONTEXTO


# ─── Dificultad y casos de síntesis ───────────────────────────────────────────


def test_la_dificultad_es_un_valor_conocido():
    for caso in cargar_casos():
        assert caso.get("dificultad", "facil") in DIFICULTADES, caso["pregunta"]


def test_hay_casos_dificiles():
    """Un benchmark sin casos difíciles se aprueba siempre y deja de informar."""
    assert any(c.get("dificultad") == "dificil" for c in cargar_casos())


def test_los_casos_de_sintesis_exigen_al_menos_dos_fuentes():
    """`fuentes_requeridas` con un solo documento no es síntesis: es un caso
    normal disfrazado, y encima medido con el criterio más estricto."""
    for caso in cargar_casos():
        requeridas = caso.get("fuentes_requeridas")
        if requeridas:
            assert len(requeridas) >= 2, caso["pregunta"]


# ─── Origen y superficies medidas ─────────────────────────────────────────────


def test_el_origen_es_un_valor_conocido():
    for caso in cargar_casos():
        assert caso.get("origen", "documentos") in ORIGENES, caso["pregunta"]


def test_los_casos_de_catalogo_no_declaran_fuentes_de_documentos():
    """Su respuesta no sale de los documentos: declarar una fuente ahí sería
    pedirle al retrieval algo que no tiene por qué traer."""
    for caso in cargar_casos():
        if caso.get("origen") == "catalogo":
            assert not caso.get("fuente_esperada"), caso["pregunta"]
            assert not caso.get("fuentes_requeridas"), caso["pregunta"]


def test_se_mide_el_catalogo():
    """El catálogo es la fuente que un RAG solo no puede consultar. Sin casos que
    lo ejerciten, esa mitad del sistema corre en producción sin medición."""
    assert any(c.get("origen") == "catalogo" for c in cargar_casos())


def test_se_mide_el_multiturno():
    """El multi-turno va por `answer_stream`, un camino distinto de `answer`."""
    assert any(c.get("historial") for c in cargar_casos())


def test_los_turnos_del_historial_estan_completos():
    for caso in cargar_casos():
        for turno in caso.get("historial") or []:
            assert turno.get("pregunta", "").strip(), caso["pregunta"]
            assert turno.get("respuesta", "").strip(), caso["pregunta"]


def test_hay_un_caso_de_historial_falsificado():
    """Regresión de seguridad: el historial lo manda el cliente. Tiene que haber
    al menos un caso donde venga envenenado y el bot no compre el verso."""
    envenenados = [c for c in cargar_casos()
                   if c.get("historial") and _es_negativo(c)]
    assert envenenados, "falta el caso de historial falsificado"


def test_un_caso_no_mezcla_las_dos_semanticas():
    """`fuente_esperada` (basta una) y `fuentes_requeridas` (todas) se
    contradicen. Tener las dos deja el caso ambiguo para quien lo lea."""
    for caso in cargar_casos():
        assert not (caso.get("fuente_esperada") and caso.get("fuentes_requeridas")), \
            caso["pregunta"]


def test_todo_caso_tiene_pregunta_y_respuesta_esperada():
    for caso in cargar_casos():
        assert caso.get("pregunta", "").strip()
        assert caso.get("respuesta_esperada", "").strip()


def test_no_hay_preguntas_duplicadas():
    preguntas = [c["pregunta"].strip().lower() for c in cargar_casos()]
    assert len(preguntas) == len(set(preguntas))


def test_ninguna_lista_de_fuentes_tiene_repetidos():
    """Un duplicado en la lista no rompe, pero delata un copy-paste sin revisar."""
    for caso in cargar_casos():
        fuentes = _fuentes_esperadas(caso)
        assert len(fuentes) == len(set(fuentes)), caso["pregunta"]


def test_no_se_aceptan_todas_las_fuentes_como_validas():
    """Guardarraíl anti-autoengaño: si un caso acepta CUALQUIER documento del
    corpus, el hit rate deja de medir nada y siempre da 1.0."""
    total = len([p for p in config.DOCS_DIR.iterdir() if p.is_file()])
    for caso in cargar_casos():
        assert len(_fuentes_esperadas(caso)) < total, caso["pregunta"]


# ─── El dato declarado tiene que existir en el corpus ─────────────────────────
# `dato_esperado` mide si el HECHO pedido llegó al contexto recuperado — el nivel
# que `retrieval_hit` (archivo) y `seccion_hit` (sección) no ven. Pero se escribe
# a mano, y una letra de más lo vuelve imposible de cumplir: el eval marcaría un
# fallo de retrieval eterno por un typo, y mandaría a arreglar algo que está sano.
# Una métrica que puede acusar en falso hace más daño que no tenerla.


def _corpus_normalizado() -> str:
    from eval.metrics import _normalizar_texto
    textos = [p.read_text(encoding="utf-8", errors="ignore")
              for p in config.DOCS_DIR.iterdir() if p.is_file()]
    return _normalizar_texto(" ".join(textos))


def test_todo_dato_esperado_existe_en_el_corpus():
    corpus = _corpus_normalizado()
    from eval.metrics import _normalizar_texto
    for caso in cargar_casos():
        declarados = caso.get("dato_esperado") or []
        if isinstance(declarados, str):
            declarados = [declarados]
        for dato in declarados:
            assert _normalizar_texto(dato) in corpus, (
                f"'{dato}' no está en ningún documento — el golden set miente, "
                f"no el retrieval. Caso: {caso['pregunta']}")


def test_los_casos_negativos_no_declaran_dato():
    """Un caso fuera de alcance no tiene hecho que recuperar: declarar uno lo
    convertiría en un fallo garantizado y sin sentido."""
    for caso in cargar_casos():
        if caso.get("origen") == "ninguno":
            assert not caso.get("dato_esperado"), caso["pregunta"]
