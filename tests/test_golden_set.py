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


def _fuentes_esperadas(caso: dict) -> list[str]:
    """`fuente_esperada` admite un string o una lista: se normaliza a lista."""
    valor = caso.get("fuente_esperada")
    if not valor:
        return []
    return [valor] if isinstance(valor, str) else list(valor)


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
    assert any(c.get("fuente_esperada") is None for c in cargar_casos())


def test_los_casos_negativos_esperan_el_mensaje_canonico():
    """El texto esperado tiene que ser EL de producción, no una paráfrasis.

    Si no, la métrica de similitud castiga una respuesta correcta solo porque el
    mensaje de fallback cambió de redacción."""
    negativos = [c for c in cargar_casos() if c.get("fuente_esperada") is None]
    for caso in negativos:
        assert caso["respuesta_esperada"].strip() == MENSAJE_SIN_CONTEXTO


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
