"""
`/ask` y el historial: el endpoint tiene que honrar lo que su schema promete.

El bug que esto cierra era silencioso, que es la peor clase. El modelo Pydantic
`Pregunta` declaraba `historial` para los DOS endpoints, pero `/ask` llamaba a
`generation.answer(pregunta)` y `answer()` ni siquiera tenía el parámetro. Un
cliente mandaba el hilo de la conversación, pasaba la validación, recibía 200 —
y el multi-turno no ocurría nunca. Sin error, sin warning, sin rastro. Swagger
publicando una capacidad que el endpoint no tenía.

El multi-turno quedaba atado al TRANSPORTE: andaba en /ask/stream y no en /ask.
Que la forma de entregar la respuesta defina lo que el sistema sabe hacer es un
acoplamiento que no se sostiene.
"""
from fastapi.testclient import TestClient

from api.main import app
from rag import generation

cliente = TestClient(app)

HISTORIAL = [{"pregunta": "¿Cuánto dura la garantía de la estructura?",
              "respuesta": "5 años en la estructura de madera maciza."}]


def _fake_gemini(monkeypatch, capturado):
    """Reemplaza Gemini y el retrieval: estos tests no gastan cuota."""
    monkeypatch.setattr(generation.catalog, "fetch", lambda *a, **k: [])
    monkeypatch.setattr(generation.retrieval, "search",
                        lambda q, n=5: capturado.setdefault("queries", []).append(q) or
                        [{"texto": "5 años estructura, 1 año tapicería.",
                          "fuente": "03-garantia.txt", "chunk": 0, "seccion": "GARANTÍA",
                          "distancia": 0.2, "similitud": 0.8}])

    class _Models:
        def generate_content(self, **kw):
            return type("R", (), {"text": "1 año en tapicería."})()

    monkeypatch.setattr(generation, "_cliente",
                        lambda: type("C", (), {"models": _Models()})())
    generation._cache_respuestas.clear()


def test_answer_acepta_historial(monkeypatch):
    """El parámetro tiene que existir: sin él, /ask no puede honrar su schema."""
    cap = {}
    _fake_gemini(monkeypatch, cap)
    generation.answer("¿Y para la tapicería?", historial=HISTORIAL)
    assert cap["queries"], "no se llamó al retrieval"


def test_ask_usa_la_query_contextualizada_para_buscar(monkeypatch):
    """El corazón del arreglo: la BÚSQUEDA tiene que ver el hilo previo. Con la
    pregunta cruda, '¿y para la tapicería?' no recupera nada de garantía."""
    cap = {}
    _fake_gemini(monkeypatch, cap)
    generation.answer("¿Y para la tapicería?", historial=HISTORIAL)
    query = cap["queries"][0].lower()
    assert "garantía" in query or "garantia" in query, (
        f"el retrieval recibió la pregunta cruda: {query!r}")


def test_el_cache_no_mezcla_conversaciones_distintas(monkeypatch):
    """Dos personas preguntan lo MISMO con hilos distintos. Si el historial no
    entra en la clave, la segunda recibe la respuesta de la primera: el cache
    deja de ser una optimización y pasa a ser un bug de correctitud."""
    cap = {}
    _fake_gemini(monkeypatch, cap)
    otro = [{"pregunta": "¿Cuánto cuesta el envío a GBA?", "respuesta": "$12.000."}]
    generation.answer("¿Y para la tapicería?", historial=HISTORIAL)
    generation.answer("¿Y para la tapicería?", historial=otro)
    assert len(cap["queries"]) == 2, "el segundo caso salió del cache del primero"


def test_el_cache_sigue_pegando_con_el_mismo_historial(monkeypatch):
    """Sin esto, meter el historial en la clave habría matado el cache entero."""
    cap = {}
    _fake_gemini(monkeypatch, cap)
    generation.answer("¿Y para la tapicería?", historial=HISTORIAL)
    generation.answer("¿Y para la tapicería?", historial=list(HISTORIAL))
    assert len(cap["queries"]) == 1


def test_el_endpoint_ask_reenvia_el_historial(monkeypatch):
    """La costura HTTP: que answer() lo acepte no sirve si main.py no lo pasa."""
    recibido = {}
    monkeypatch.setattr("api.main.generation.answer",
                        lambda p, historial=None, **kw: recibido.update(
                            pregunta=p, historial=historial) or
                        {"answer": "ok", "sources": [], "suggestions": [], "productos": []})
    r = cliente.post("/ask", json={"question": "¿Y para la tapicería?",
                                   "historial": HISTORIAL})
    assert r.status_code == 200
    assert recibido["historial"] == HISTORIAL, "/ask tiró el historial a la basura"


def test_ask_sigue_andando_sin_historial(monkeypatch):
    """La mayoría de las preguntas son sueltas: no puede romperse el caso simple."""
    recibido = {}
    monkeypatch.setattr("api.main.generation.answer",
                        lambda p, historial=None, **kw: recibido.update(historial=historial) or
                        {"answer": "ok", "sources": [], "suggestions": [], "productos": []})
    r = cliente.post("/ask", json={"question": "¿Dónde queda el showroom?"})
    assert r.status_code == 200
    assert not recibido["historial"]
