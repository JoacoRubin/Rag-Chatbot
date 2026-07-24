"""
Tests del UMBRAL DE RELEVANCIA (Tier 1.3).

Regla: si ningún chunk recuperado supera un mínimo de similitud con la pregunta,
NO se llama a Gemini — se responde el mensaje canónico de "no disponible".
Esto mejora la calidad (no mete contexto irrelevante), ahorra cuota gratis
(no gasta una llamada al LLM) y evita alucinaciones.

TDD: estos tests se escriben ANTES de la implementación (arrancan en rojo).
"""
import pytest

from rag import generation
from rag.generation import _hay_contexto_relevante, MENSAJE_SIN_CONTEXTO


def test_sin_chunks_no_hay_contexto_relevante():
    assert _hay_contexto_relevante([], umbral=0.3) is False


def test_similitud_baja_no_es_relevante():
    assert _hay_contexto_relevante([{"similitud": 0.1}], umbral=0.3) is False


def test_alcanza_con_un_chunk_por_encima_del_umbral():
    chunks = [{"similitud": 0.5}, {"similitud": 0.05}]
    assert _hay_contexto_relevante(chunks, umbral=0.3) is True


def test_answer_no_llama_al_llm_cuando_no_hay_contexto(monkeypatch):
    # El retrieval devuelve un chunk IRRELEVANTE (similitud por debajo del umbral).
    monkeypatch.setattr(
        generation.retrieval, "search",
        lambda pregunta, n=5: [
            {"fuente": "x.txt", "chunk": 0, "texto": "algo", "distancia": 9.0, "similitud": 0.05}
        ],
    )
    # Si se llegara a llamar a Gemini, esto explota: prueba que NO se llama.
    def _boom():
        raise AssertionError("no se debe llamar al LLM si no hay contexto relevante")
    monkeypatch.setattr(generation, "_cliente", _boom)

    resultado = generation.answer("pregunta totalmente fuera de tema")
    assert resultado["answer"] == MENSAJE_SIN_CONTEXTO
    assert resultado["sources"] == []
