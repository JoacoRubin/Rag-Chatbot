"""
Tests del cache de respuestas (Tier 2.6).

Objetivo: una pregunta ya respondida no debe volver a llamar a Gemini (ahorra
cuota gratis). El cache normaliza la pregunta (espacios/mayúsculas) para que
'¿Hacen envíos?' y '  hacen envios?' peguen en la misma entrada.

TDD: se escriben ANTES de la implementación (arrancan en rojo).
"""
import pytest

from rag import generation


@pytest.fixture(autouse=True)
def _limpiar_cache():
    generation._cache_respuestas.clear()
    yield
    generation._cache_respuestas.clear()


def test_la_clave_normaliza_espacios_y_mayusculas():
    assert generation._clave_cache("  Hola Mundo ", 5) == generation._clave_cache("hola mundo", 5)


def test_distinto_n_resultados_es_distinta_clave():
    assert generation._clave_cache("hola", 5) != generation._clave_cache("hola", 3)


def test_pregunta_repetida_no_vuelve_a_llamar_al_llm(monkeypatch):
    llamadas = {"n": 0}

    monkeypatch.setattr(
        generation.retrieval, "search",
        lambda pregunta, n=5: [
            {"fuente": "a.txt", "chunk": 0, "texto": "t", "distancia": 0.1, "similitud": 0.9}
        ],
    )

    class _FakeResp:
        text = "respuesta cacheable"

    class _FakeModels:
        def generate_content(self, **kw):
            llamadas["n"] += 1
            return _FakeResp()

    class _FakeClient:
        models = _FakeModels()

    monkeypatch.setattr(generation, "_cliente", lambda: _FakeClient())

    r1 = generation.answer("¿Hacen envíos?")
    r2 = generation.answer("   ¿HACEN ENVÍOS?  ")   # misma pregunta, otro formato

    assert r1["answer"] == "respuesta cacheable"
    assert r2 == r1
    assert llamadas["n"] == 1        # Gemini se llamó UNA sola vez
