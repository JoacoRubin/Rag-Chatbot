"""
Tests de las dos superficies que el eval no tocaba (eval/run_eval.py).

Hasta acá el harness medía UNA sola cosa: `generation.answer()` sobre documentos,
sin catálogo y sin historial. O sea que dos caminos enteros del sistema —las
preguntas de producto y el multi-turno— corrían en producción sin una sola
medición encima. Lo no medido no es "probablemente bien": es desconocido.

El multi-turno vive en `answer_stream()`, que devuelve eventos SSE en vez de un
dict. Para evaluarlo hay que rearmar la respuesta desde el stream — y eso lo hace
el eval, sin tocar el código de producción para acomodarlo al test.
"""
import json

from eval import run_eval


def _sse(eventos: list[dict]) -> list[str]:
    """Imita el formato que emite `answer_stream`."""
    return [f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in eventos]


# ─── Rearmado de la respuesta desde el stream ─────────────────────────────────


def test_rearma_el_texto_a_partir_de_los_tokens():
    eventos = _sse([
        {"type": "token", "text": "El envío "},
        {"type": "token", "text": "sale $8.000."},
        {"type": "sources", "sources": [{"fuente": "02-envios.txt"}]},
        {"type": "done"},
    ])
    texto, fuentes = run_eval._texto_de_stream(eventos)
    assert texto == "El envío sale $8.000."
    assert fuentes == [{"fuente": "02-envios.txt"}]


def test_ignora_los_eventos_que_no_son_texto_ni_fuentes():
    eventos = _sse([
        {"type": "token", "text": "hola"},
        {"type": "productos", "productos": [{"nombre": "Butaca Mendoza"}]},
        {"type": "suggestions", "suggestions": ["¿algo más?"]},
        {"type": "done"},
    ])
    texto, fuentes = run_eval._texto_de_stream(eventos)
    assert texto == "hola"
    assert fuentes == []


def test_un_stream_sin_tokens_no_rompe():
    assert run_eval._texto_de_stream(_sse([{"type": "done"}])) == ("", [])


def test_ignora_lineas_que_no_son_eventos():
    """Un keep-alive o una línea suelta no puede tumbar la evaluación."""
    eventos = ["\n", ": keep-alive\n"] + _sse([{"type": "token", "text": "ok"}])
    texto, _ = run_eval._texto_de_stream(eventos)
    assert texto == "ok"


# ─── Despacho: con historial va por el camino de streaming ────────────────────


def test_sin_historial_usa_answer(monkeypatch):
    llamadas = []
    monkeypatch.setattr(run_eval.generation, "answer",
                        lambda p, **kw: llamadas.append(("answer", p)) or
                        {"answer": "x", "sources": []})
    run_eval._responder("¿hola?", None)
    assert llamadas == [("answer", "¿hola?")]


def test_con_historial_usa_answer_stream(monkeypatch):
    """El multi-turno TIENE que ejercitar `answer_stream`: es donde vive
    `_render_historial`, y por lo tanto donde puede fallar."""
    visto = {}

    def falso_stream(pregunta, historial, *a, **kw):
        visto["pregunta"] = pregunta
        visto["historial"] = historial
        return _sse([{"type": "token", "text": "respuesta multiturno"}])

    monkeypatch.setattr(run_eval.generation, "answer_stream", falso_stream)
    historial = [{"pregunta": "¿tenés sillones?", "respuesta": "Sí."}]
    r = run_eval._responder("¿y el más barato?", historial)

    assert r["answer"] == "respuesta multiturno"
    assert visto["historial"] == historial
    assert visto["pregunta"] == "¿y el más barato?"


# ─── Catálogo congelado ───────────────────────────────────────────────────────


def test_el_fixture_del_catalogo_existe_y_tiene_productos():
    productos = run_eval.cargar_catalogo_fixture()
    assert len(productos) >= 5
    assert all("nombre" in p and "precio" in p for p in productos)


def test_el_fixture_incluye_un_producto_sin_stock():
    """Sin un agotado no se puede medir la regla de 'nunca ofrezcas algo sin
    stock', que es una regla de NEGOCIO, no un detalle de formato."""
    productos = run_eval.cargar_catalogo_fixture()
    assert any(p.get("disponible") is False for p in productos)


def test_el_fixture_no_depende_de_la_red(monkeypatch):
    """Un benchmark que necesita que un servicio externo esté despierto no es
    reproducible: falla por motivos que no tienen que ver con lo que mide."""
    monkeypatch.setattr(run_eval.config, "CATALOG_API_URL", "http://no-existe.local/x")
    assert len(run_eval.cargar_catalogo_fixture()) >= 5
