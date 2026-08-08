"""
Tests de la telemetría por request (desglose de latencia, tokens y costo).

Qué problema resuelve el módulo. Hasta ahora `api/main.py` logueaba UNA latencia
total por request, en texto plano:

    POST /ask -> 200 (2431 ms) ip=1.2.3.4

Con eso, cuando una respuesta tarda no se puede decir si fue el retrieval, el
catálogo o Gemini — y los tokens, que son lo que consume la cuota gratis, no se
miden en ningún lado a pesar de que el SDK los devuelve en cada respuesta.

Son funciones puras salvo el cronómetro: no tocan Gemini ni Chroma, así que
corren gratis y en milisegundos.

TDD: se escriben ANTES de rag/telemetria.py (arrancan en rojo).
"""
import json

import pytest

from rag import telemetria


class UsoFalso:
    """Imita `GenerateContentResponseUsageMetadata` del SDK de Gemini."""

    def __init__(self, prompt=None, candidates=None, total=None):
        self.prompt_token_count = prompt
        self.candidates_token_count = candidates
        self.total_token_count = total


class RespuestaFalsa:
    def __init__(self, uso):
        self.usage_metadata = uso


# ─── El cronómetro ────────────────────────────────────────────────────────────


def test_medir_registra_los_milisegundos_bajo_su_clave():
    tel = telemetria.nueva()
    with telemetria.medir(tel, "retrieval"):
        pass
    assert "retrieval_ms" in tel
    assert isinstance(tel["retrieval_ms"], float)
    assert tel["retrieval_ms"] >= 0


def test_medir_registra_el_tiempo_aunque_el_bloque_explote():
    """
    El caso que más importa medir es justamente el que falla.

    Si el cronómetro solo anotara en el camino feliz, una llamada a Gemini que
    revienta a los 60 s por timeout no dejaría ningún número — y ese es
    exactamente el incidente que uno quiere poder reconstruir después.
    """
    tel = telemetria.nueva()
    with pytest.raises(ValueError):
        with telemetria.medir(tel, "llm"):
            raise ValueError("se cayó Gemini")
    assert "llm_ms" in tel


def test_varias_etapas_conviven_en_el_mismo_registro():
    tel = telemetria.nueva()
    with telemetria.medir(tel, "retrieval"):
        pass
    with telemetria.medir(tel, "llm"):
        pass
    assert {"retrieval_ms", "llm_ms"} <= set(tel)


# ─── Tokens ───────────────────────────────────────────────────────────────────


def test_registrar_uso_extrae_los_tres_contadores():
    tel = telemetria.nueva()
    telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(1200, 300, 1500)))
    assert tel["tokens_in"] == 1200
    assert tel["tokens_out"] == 300
    assert tel["tokens_total"] == 1500


def test_registrar_uso_no_explota_si_no_hay_usage_metadata():
    """
    Una respuesta sin `usage_metadata` NO puede tumbar la request.

    Es telemetría: su trabajo es observar el sistema, no agregarle formas nuevas
    de fallar. Mismo criterio que el precalentado — si el instrumento se rompe,
    se pierde la medición, no la respuesta del usuario.
    """
    tel = telemetria.nueva()
    telemetria.registrar_uso(tel, RespuestaFalsa(None))
    telemetria.registrar_uso(tel, object())          # ni siquiera tiene el atributo
    assert tel["tokens_in"] == 0
    assert tel["tokens_out"] == 0


def test_registrar_uso_tolera_contadores_en_none():
    """Gemini no siempre manda los tres: los que falten valen 0, no None."""
    tel = telemetria.nueva()
    telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(500, None, None)))
    assert tel["tokens_in"] == 500
    assert tel["tokens_out"] == 0
    assert tel["tokens_total"] == 500      # se deriva si no vino


def test_en_streaming_gana_el_ultimo_chunk_que_trae_uso():
    """
    `generate_content_stream` emite muchos chunks y el contador viaja en el
    último. Llamar a `registrar_uso` en cada uno tiene que converger al valor
    final, no acumular ni quedarse con el primero (que viene vacío).
    """
    tel = telemetria.nueva()
    for chunk in (RespuestaFalsa(None), RespuestaFalsa(None),
                  RespuestaFalsa(UsoFalso(900, 120, 1020))):
        telemetria.registrar_uso(tel, chunk)
    assert tel["tokens_in"] == 900
    assert tel["tokens_out"] == 120


# ─── Costo ────────────────────────────────────────────────────────────────────


def test_costo_es_cero_con_las_tarifas_por_defecto():
    """
    El default es 0 porque este proyecto corre en el TIER GRATIS: informar un
    costo inventado sería peor que no informarlo. Las tarifas se configuran por
    env el día que el servicio pase a un tier pago.
    """
    assert telemetria.costo_usd(1_000_000, 1_000_000) == 0.0


def test_costo_se_calcula_por_millon_de_tokens():
    assert telemetria.costo_usd(1_000_000, 0, usd_in=0.30, usd_out=1.20) == pytest.approx(0.30)
    assert telemetria.costo_usd(0, 1_000_000, usd_in=0.30, usd_out=1.20) == pytest.approx(1.20)
    # 0,5 M de entrada a USD 0,40/M = 0,20 · 0,25 M de salida a USD 2,00/M = 0,50
    assert telemetria.costo_usd(500_000, 250_000, usd_in=0.40,
                                usd_out=2.00) == pytest.approx(0.20 + 0.50)


# ─── La línea de log ──────────────────────────────────────────────────────────


def test_linea_es_json_de_un_solo_renglon():
    """
    Un renglón, o Cloud Logging lo parte en entradas sueltas.

    Cloud Logging arma una entrada por línea de stdout: un JSON indentado se
    convierte en 12 entradas rotas, ninguna parseable, y el campo estructurado
    que uno quería consultar deja de existir.
    """
    tel = telemetria.nueva(ruta="/ask")
    with telemetria.medir(tel, "llm"):
        pass
    salida = telemetria.linea(tel)
    assert "\n" not in salida
    assert json.loads(salida)["ruta"] == "/ask"


def test_linea_sobrevive_a_un_valor_no_serializable():
    """Otra vez: el instrumento no puede tumbar la request que está midiendo."""
    tel = telemetria.nueva(raro=object())
    assert json.loads(telemetria.linea(tel))          # no debe levantar


def test_nueva_acepta_campos_iniciales():
    tel = telemetria.nueva(ruta="/ask", cache_hit=False)
    assert tel["ruta"] == "/ask"
    assert tel["cache_hit"] is False


# ─── Que la línea SALGA de verdad, desde el endpoint ──────────────────────────
# Los tests de arriba prueban el módulo; estos prueban que esté ENCHUFADO. Sin
# ellos, alguien borra el `finally` de `api/main.py` y la telemetría desaparece
# sin poner un solo test en rojo — que es exactamente cómo se pierde el
# instrumento justo antes de necesitarlo.

import logging  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from api import main  # noqa: E402


def _linea_de_telemetria(caplog):
    """La última línea de log que sea JSON parseable."""
    for registro in reversed(caplog.records):
        try:
            return json.loads(registro.getMessage())
        except (ValueError, TypeError):
            continue
    return None


def test_ask_emite_la_linea_con_el_desglose(monkeypatch, caplog):
    def responder(pregunta, historial=None, n=5, tel=None, **kw):
        tel = {} if tel is None else tel
        tel["retrieval_ms"] = 12.3
        tel["llm_ms"] = 800.0
        telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(1100, 250, 1350)))
        return {"answer": "ok", "sources": [], "suggestions": [], "productos": []}

    monkeypatch.setattr(main.generation, "answer", responder)

    with caplog.at_level(logging.INFO):
        with TestClient(main.app) as cliente:
            assert cliente.post("/ask", json={"question": "¿hacen envíos?"}).status_code == 200

    datos = _linea_de_telemetria(caplog)
    assert datos is not None, "No salió ninguna línea de telemetría en JSON."
    assert datos["ruta"] == "/ask"
    assert datos["retrieval_ms"] == 12.3
    assert datos["llm_ms"] == 800.0
    assert datos["tokens_in"] == 1100
    assert datos["tokens_out"] == 250


def test_una_request_que_falla_igual_deja_su_linea(monkeypatch, caplog):
    """
    El caso que más ganas da de mirar después es el que rompió.

    Si el log viviera en el camino feliz, el incidente sería justo lo único sin
    registrar. Por eso va en un `finally`, y por eso este test existe.
    """
    def explota(pregunta, historial=None, n=5, tel=None, **kw):
        raise RuntimeError("se cayó Gemini")

    monkeypatch.setattr(main.generation, "answer", explota)

    with caplog.at_level(logging.INFO):
        with TestClient(main.app) as cliente:
            assert cliente.post("/ask", json={"question": "hola"}).status_code == 500

    datos = _linea_de_telemetria(caplog)
    assert datos is not None, "Una request fallada no dejó telemetría."
    assert datos["error"] == "RuntimeError"
    assert datos["status"] == 500


def test_el_stream_loguea_recien_cuando_se_agota(monkeypatch, caplog):
    """
    En streaming los contadores viajan en el último chunk: loguear al devolver el
    generador dejaría una línea sin un solo token. Tiene que salir al final.
    """
    def stream_falso(pregunta, historial=None, n=5, tel=None, **kw):
        tel = {} if tel is None else tel
        yield 'data: {"type": "token", "text": "hola"}\n\n'
        telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(700, 90, 790)))
        tel["ttft_ms"] = 210.0
        yield 'data: {"type": "done"}\n\n'

    monkeypatch.setattr(main.generation, "answer_stream", stream_falso)

    with caplog.at_level(logging.INFO):
        with TestClient(main.app) as cliente:
            r = cliente.post("/ask/stream", json={"question": "hola"})
            assert r.status_code == 200
            r.read()                      # agota el stream

    datos = _linea_de_telemetria(caplog)
    assert datos is not None
    assert datos["ruta"] == "/ask/stream"
    assert datos["tokens_out"] == 90, (
        "Los tokens no llegaron al log: se está logueando antes de agotar el stream.")
    assert datos["ttft_ms"] == 210.0


# ─── Acumular tokens entre varias llamadas (el router) ────────────────────────
# `registrar_uso` ASIGNA a propósito: en streaming se lo llama en cada chunk y
# tiene que converger al contador final, no sumarlo N veces. Pero el router hace
# DOS llamadas completas por pregunta —una para elegir la herramienta y otra para
# redactar—, y ahí asignar haría que la segunda pise a la primera.
#
# Qué se juega: el router se justifica con un ahorro de tokens medido. Si la
# telemetría reporta solo la última llamada, ese ahorro sale inflado y la
# decisión de adoptarlo se toma sobre un número que no es.


def test_por_defecto_la_segunda_llamada_pisa_a_la_primera():
    """El comportamiento de streaming, que no cambia."""
    tel = telemetria.nueva()
    telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(1000, 200, 1200)))
    telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(300, 80, 380)))
    assert tel["tokens_in"] == 300


def test_acumulando_se_suman_las_dos_llamadas():
    tel = telemetria.nueva()
    telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(1000, 200, 1200)),
                             acumular=True)
    telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(300, 80, 380)),
                             acumular=True)
    assert tel["tokens_in"] == 1300
    assert tel["tokens_out"] == 280
    assert tel["tokens_total"] == 1580


def test_acumular_sobre_un_registro_vacio_arranca_en_cero():
    tel = telemetria.nueva()
    telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(500, 100, 600)),
                             acumular=True)
    assert tel["tokens_in"] == 500


def test_acumular_tolera_una_llamada_sin_contadores():
    """Si la segunda no trae uso, la cuenta de la primera no se pierde."""
    tel = telemetria.nueva()
    telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(500, 100, 600)),
                             acumular=True)
    telemetria.registrar_uso(tel, RespuestaFalsa(None), acumular=True)
    assert tel["tokens_in"] == 500


def test_el_costo_se_recalcula_sobre_el_acumulado():
    tel = telemetria.nueva()
    telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(1_000_000, 0, 1_000_000)),
                             acumular=True)
    telemetria.registrar_uso(tel, RespuestaFalsa(UsoFalso(1_000_000, 0, 1_000_000)),
                             acumular=True)
    assert tel["costo_usd"] == telemetria.costo_usd(2_000_000, 0)
