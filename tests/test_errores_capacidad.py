"""
Tests de degradación ante falta de capacidad del LLM.

Nació de una caída real: las corridas del eval agotaron la cuota DIARIA del
proyecto (500 peticiones), que es la MISMA que usa producción, y la demo pública
empezó a devolver `500 — No se pudo generar la respuesta`.

Ese 500 es incorrecto en los dos sentidos que importan:

  - Semánticamente: 500 significa "el servidor se rompió". Acá no se rompió nada;
    llegó a su tope de capacidad. Eso es un 503, y la diferencia le importa a
    cualquier cliente que reintente automáticamente.
  - Para la persona: "probá en un momento" es MENTIRA si la cuota es diaria. El
    visitante reintenta, vuelve a fallar, y se va pensando que está roto.

Un sistema honesto dice qué le pasa y cuándo vuelve.
"""
import pytest
from fastapi import HTTPException

from api import main
from rag import generation


class _Error429Minuto(Exception):
    def __str__(self):
        return ("429 RESOURCE_EXHAUSTED. quotaId: "
                "'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'")


class _Error429Diario(Exception):
    def __str__(self):
        return ("429 RESOURCE_EXHAUSTED. quotaId: "
                "'GenerateRequestsPerDayPerProjectPerModel-FreeTier', "
                "'quotaValue': '500'")


class _Error503(Exception):
    def __str__(self):
        return "503 UNAVAILABLE. This model is currently experiencing high demand."


# ─── Clasificación ────────────────────────────────────────────────────────────


def test_reconoce_la_falta_de_capacidad():
    assert generation.es_falla_de_capacidad(_Error429Minuto()) is True
    assert generation.es_falla_de_capacidad(_Error429Diario()) is True
    assert generation.es_falla_de_capacidad(_Error503()) is True


def test_un_error_de_verdad_no_es_falta_de_capacidad():
    """Una API key inválida o un bug NO se arreglan esperando: siguen siendo 500."""
    assert generation.es_falla_de_capacidad(ValueError("API key inválida")) is False
    assert generation.es_falla_de_capacidad(KeyError("bug")) is False


def test_distingue_el_tope_diario_del_de_por_minuto():
    """Los dos son 429 y solo se diferencian por el quotaId. Uno se pasa en
    segundos; el otro no vuelve hasta el día siguiente."""
    assert generation.es_cuota_diaria(_Error429Diario()) is True
    assert generation.es_cuota_diaria(_Error429Minuto()) is False


# ─── La API responde 503, no 500 ──────────────────────────────────────────────


def test_sin_capacidad_devuelve_503(monkeypatch):
    monkeypatch.setattr(main.generation, "answer",
                        lambda p, historial=None, **kw: (_ for _ in ()).throw(_Error429Minuto()))
    with pytest.raises(HTTPException) as e:
        main.ask(main.Pregunta(question="hola"), _acceso=False)
    assert e.value.status_code == 503


def test_un_error_real_sigue_siendo_500(monkeypatch):
    monkeypatch.setattr(main.generation, "answer",
                        lambda p, historial=None, **kw: (_ for _ in ()).throw(
                            ValueError("bug de verdad")))
    with pytest.raises(HTTPException) as e:
        main.ask(main.Pregunta(question="hola"), _acceso=False)
    assert e.value.status_code == 500


def test_el_mensaje_del_tope_diario_no_promete_que_vuelve_enseguida(monkeypatch):
    """Decirle 'probá en un momento' a alguien que va a fallar por 8 horas es
    peor que no decirle nada: lo manda a reintentar al vacío."""
    monkeypatch.setattr(main.generation, "answer",
                        lambda p, historial=None, **kw: (_ for _ in ()).throw(_Error429Diario()))
    with pytest.raises(HTTPException) as e:
        main.ask(main.Pregunta(question="hola"), _acceso=False)
    detalle = str(e.value.detail).lower()
    assert "momento" not in detalle
    assert "mañana" in detalle or "día" in detalle


def test_el_mensaje_de_capacidad_no_filtra_la_excepcion(monkeypatch):
    """Sigue valiendo la regla de siempre: el texto del SDK no sale al cliente."""
    monkeypatch.setattr(main.generation, "answer",
                        lambda p, historial=None, **kw: (_ for _ in ()).throw(_Error429Diario()))
    with pytest.raises(HTTPException) as e:
        main.ask(main.Pregunta(question="hola"), _acceso=False)
    assert "quotaId" not in str(e.value.detail)
    assert "RESOURCE_EXHAUSTED" not in str(e.value.detail)
