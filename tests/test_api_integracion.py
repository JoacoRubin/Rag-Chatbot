"""
Tests de INTEGRACIÓN de la capa HTTP, con el stack real de FastAPI.

Por qué hacen falta habiendo tests de las funciones: hasta acá todo llamaba a
`main.ask()` directo, saltándose el ruteo, la validación de Pydantic sobre el
cuerpo del request, la serialización y el formato del streaming. Eso deja sin
verificar lo único que el frontend realmente consume: **el contrato del cable**.

El caso concreto que lo motiva: `/ask/stream` emite eventos SSE que el front
parsea con `linea.startswith("data: ")` y `buffer.split("\\n\\n")`. Si ese formato
cambia, ningún test unitario se entera y la página se rompe en silencio.

No gastan cuota: la generación se sustituye por un doble.
"""
import json

import pytest
from fastapi.testclient import TestClient

from api import main


@pytest.fixture
def cliente(monkeypatch):
    main._hits.clear()
    monkeypatch.setattr(main.config, "RAG_API_KEY", "token-de-servicio")
    monkeypatch.setattr(main.config, "RAG_REQUIRE_AUTH", False)
    with TestClient(main.app) as c:
        yield c
    main._hits.clear()


@pytest.fixture
def sin_llm(monkeypatch):
    """Reemplaza la generación: los tests son del transporte, no del modelo."""
    monkeypatch.setattr(main.generation, "answer", lambda p, historial=None, **kw: {
        "answer": "El envío a CABA sale $8.000.",
        "sources": [{"fuente": "02-envios.txt", "chunk": 0, "texto": "t",
                     "seccion": "2. COSTOS DE ENVÍO", "distancia": 0.2, "similitud": 0.8}],
        "suggestions": ["¿Y a GBA?"],
        "productos": [{"nombre": "Butaca Mendoza", "precio": 95000,
                       "imagenUrl": "/i.png", "imagenAbsoluta": "", "disponible": True}],
    })

    def stream_falso(pregunta, historial=None, n=5, **kw):
        yield f"data: {json.dumps({'type': 'token', 'text': 'Hola '})}\n\n"
        yield f"data: {json.dumps({'type': 'token', 'text': 'mundo.'})}\n\n"
        yield f"data: {json.dumps({'type': 'sources', 'sources': []})}\n\n"
        yield f"data: {json.dumps({'type': 'productos', 'productos': []})}\n\n"
        yield f"data: {json.dumps({'type': 'suggestions', 'suggestions': []})}\n\n"
        yield 'data: {"type": "done"}\n\n'

    monkeypatch.setattr(main.generation, "answer_stream", stream_falso)


# ─── Lo básico ────────────────────────────────────────────────────────────────


def test_health(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_la_raiz_sirve_el_chat(cliente):
    r = cliente.get("/")
    assert r.status_code == 200
    assert "Hermanos Jota" in r.text


def test_ask_devuelve_la_forma_que_el_front_espera(cliente, sin_llm):
    r = cliente.post("/ask", json={"question": "¿Cuánto sale el envío?"})
    assert r.status_code == 200
    d = r.json()
    assert {"answer", "sources", "suggestions", "productos"} <= set(d)
    assert d["sources"][0]["seccion"] == "2. COSTOS DE ENVÍO"


# ─── Validación en el borde, por el cable ─────────────────────────────────────


def test_pregunta_vacia_es_400(cliente, sin_llm):
    assert cliente.post("/ask", json={"question": "   "}).status_code == 400


def test_pregunta_desmesurada_es_422(cliente, sin_llm):
    r = cliente.post("/ask", json={"question": "x" * 9000})
    assert r.status_code == 422


def test_historial_desmesurado_es_422(cliente, sin_llm):
    turno = {"pregunta": "a", "respuesta": "b"}
    r = cliente.post("/ask", json={"question": "hola", "historial": [turno] * 50})
    assert r.status_code == 422


def test_cuerpo_sin_question_es_422(cliente, sin_llm):
    assert cliente.post("/ask", json={}).status_code == 422


# ─── El contrato del streaming (lo que parsea el front) ───────────────────────


def _eventos(texto: str) -> list[dict]:
    """Parsea el stream EXACTAMENTE como lo hace api/static/index.html."""
    salida = []
    for bloque in texto.split("\n\n"):
        if bloque.startswith("data: "):
            salida.append(json.loads(bloque[6:]))
    return salida


def test_el_stream_declara_content_type_de_sse(cliente, sin_llm):
    r = cliente.post("/ask/stream", json={"question": "hola"})
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]


def test_el_stream_se_parsea_como_lo_hace_el_front(cliente, sin_llm):
    """Si este test se rompe, la página deja de mostrar respuestas."""
    r = cliente.post("/ask/stream", json={"question": "hola"})
    evs = _eventos(r.text)
    assert [e["type"] for e in evs] == [
        "token", "token", "sources", "productos", "suggestions", "done"]
    assert "".join(e["text"] for e in evs if e["type"] == "token") == "Hola mundo."


def test_el_stream_recibe_el_historial(cliente, monkeypatch):
    visto = {}

    def capturar(pregunta, historial=None, n=5, **kw):
        visto["historial"] = historial
        yield 'data: {"type": "done"}\n\n'

    monkeypatch.setattr(main.generation, "answer_stream", capturar)
    cliente.post("/ask/stream", json={
        "question": "¿y el más barato?",
        "historial": [{"pregunta": "¿el más caro?", "respuesta": "El Copacabana."}]})
    assert visto["historial"] == [{"pregunta": "¿el más caro?", "respuesta": "El Copacabana."}]


def test_si_la_generacion_falla_el_stream_emite_un_evento_de_error(cliente, monkeypatch):
    """En streaming las cabeceras ya salieron: no hay 500 posible. Lo único
    honesto es un evento de error y cerrar — y el front lo tiene que recibir."""
    def explota(pregunta, historial=None, n=5, **kw):
        raise RuntimeError("se rompio algo")
        yield  # pragma: no cover

    monkeypatch.setattr(main.generation, "answer_stream", explota)
    evs = _eventos(cliente.post("/ask/stream", json={"question": "hola"}).text)
    assert [e["type"] for e in evs] == ["error", "done"]
    assert "se rompio algo" not in evs[0]["message"]      # no filtra la excepción


def test_el_stream_avisa_la_cuota_agotada(cliente, monkeypatch):
    def sin_cuota(pregunta, historial=None, n=5, **kw):
        raise RuntimeError("429 RESOURCE_EXHAUSTED quotaId: "
                           "GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        yield  # pragma: no cover

    monkeypatch.setattr(main.generation, "answer_stream", sin_cuota)
    evs = _eventos(cliente.post("/ask/stream", json={"question": "hola"}).text)
    assert "mañana" in evs[0]["message"]


# ─── Códigos de estado por el cable ───────────────────────────────────────────


def test_sin_capacidad_es_503_por_http(cliente, monkeypatch):
    monkeypatch.setattr(main.generation, "answer",
                        lambda p, **kw: (_ for _ in ()).throw(
                            RuntimeError("429 RESOURCE_EXHAUSTED")))
    assert cliente.post("/ask", json={"question": "hola"}).status_code == 503


def test_un_error_real_es_500_por_http(cliente, monkeypatch):
    monkeypatch.setattr(main.generation, "answer",
                        lambda p, **kw: (_ for _ in ()).throw(ValueError("bug")))
    r = cliente.post("/ask", json={"question": "hola"})
    assert r.status_code == 500
    assert "bug" not in r.text


def test_el_rate_limit_devuelve_429_por_http(cliente, sin_llm):
    for _ in range(main.RATE_LIMIT):
        assert cliente.post("/ask", json={"question": "hola"}).status_code == 200
    assert cliente.post("/ask", json={"question": "hola"}).status_code == 429


def test_el_token_de_servicio_viaja_por_la_cabecera(cliente, sin_llm):
    """Se ejercita el parseo real de `Authorization` por la dependencia de FastAPI."""
    for _ in range(main.RATE_LIMIT + 5):
        r = cliente.post("/ask", json={"question": "hola"},
                         headers={"Authorization": "Bearer token-de-servicio"})
        assert r.status_code == 200


def test_en_modo_cerrado_sin_token_es_401_por_http(cliente, sin_llm, monkeypatch):
    monkeypatch.setattr(main.config, "RAG_REQUIRE_AUTH", True)
    assert cliente.post("/ask", json={"question": "hola"}).status_code == 401
