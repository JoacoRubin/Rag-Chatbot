"""
Tests del rate limiting por IP (api/main.py).

El limitador es en memoria y por instancia (suficiente para la demo). Estos tests
verifican las tres reglas: permite hasta el límite, bloquea al superarlo, la
ventana expira, y cada IP cuenta por separado.
"""
from collections import deque

import pytest

from api import main


@pytest.fixture(autouse=True)
def _limpiar_hits():
    """Cada test arranca con el contador de IPs vacío."""
    main._hits.clear()
    yield
    main._hits.clear()


def test_permite_hasta_el_limite_y_despues_bloquea():
    for _ in range(main.RATE_LIMIT):
        assert main._rate_ok("1.2.3.4") is True
    # La que supera el límite dentro de la misma ventana se rechaza.
    assert main._rate_ok("1.2.3.4") is False


def test_la_ventana_expira_y_vuelve_a_permitir(monkeypatch):
    # Inyectamos timestamps viejos (fuera de la ventana): deben purgarse.
    viejo = 1000.0
    main._hits["9.9.9.9"] = deque([viejo] * main.RATE_LIMIT)
    monkeypatch.setattr(main.time, "time", lambda: viejo + main.RATE_WINDOW + 1)
    assert main._rate_ok("9.9.9.9") is True


def test_cada_ip_cuenta_por_separado():
    for _ in range(main.RATE_LIMIT):
        main._rate_ok("10.0.0.1")
    assert main._rate_ok("10.0.0.1") is False   # A bloqueada
    assert main._rate_ok("10.0.0.2") is True    # B intacta
