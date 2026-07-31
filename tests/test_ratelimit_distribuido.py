"""
Tests del rate limiting distribuido — núcleo puro (Tier 3.7).

_permitir usa una ventana fija y recibe la función `incrementar` como dependencia
inyectada. Por eso se testea sin tocar Firestore: le pasamos un contador de
mentira (un dict en memoria). El adaptador real de Firestore es una capa fina
encima que no se unit-testea (necesita GCP).

TDD: se escriben ANTES de la implementación (arrancan en rojo).
"""
from api import ratelimit


def _contador_falso():
    """Devuelve una función incrementar respaldada por un dict (atómica de a uno)."""
    estado: dict[str, int] = {}

    def incrementar(clave: str) -> int:
        estado[clave] = estado.get(clave, 0) + 1
        return estado[clave]

    return incrementar


def test_bloquea_al_superar_el_limite_en_la_misma_ventana():
    inc = _contador_falso()
    got = [ratelimit._permitir("ip", ahora=1000.0, incrementar=inc, limit=3, window=60)
           for _ in range(4)]
    assert got == [True, True, True, False]


def test_una_ventana_nueva_resetea_la_cuenta():
    inc = _contador_falso()
    for _ in range(3):  # llena el bucket del tiempo 0
        ratelimit._permitir("ip", ahora=0.0, incrementar=inc, limit=3, window=60)
    # 60s después → otro bucket → arranca de cero.
    assert ratelimit._permitir("ip", ahora=60.0, incrementar=inc, limit=3, window=60) is True


def test_cada_ip_cuenta_por_separado():
    inc = _contador_falso()
    for _ in range(3):
        ratelimit._permitir("A", ahora=0.0, incrementar=inc, limit=3, window=60)
    assert ratelimit._permitir("A", ahora=0.0, incrementar=inc, limit=3, window=60) is False
    assert ratelimit._permitir("B", ahora=0.0, incrementar=inc, limit=3, window=60) is True


# ─── Degradación cuando Firestore no está disponible ──────────────────────────
# Caso REAL de este proyecto: la API de Firestore no está habilitada. Sin
# manejo, poner RATE_LIMIT_BACKEND=firestore tiraba una excepción en CADA
# petición y devolvía 500 a todo el mundo — el "modo distribuido" era una mina.
#
# La degradación es al limitador EN MEMORIA, no a dejar pasar todo: quedarse sin
# límite es justo lo que el límite existe para evitar.

import pytest  # noqa: E402

from api import main  # noqa: E402


class _RequestFalso:
    def __init__(self, ip="1.2.3.4"):
        self.client = type("C", (), {"host": ip})()
        self.headers = {}


@pytest.fixture
def _firestore_caido(monkeypatch):
    main._hits.clear()
    monkeypatch.setattr(main.config, "RATE_LIMIT_BACKEND", "firestore")

    def explota(*a, **kw):
        raise RuntimeError("Cloud Firestore API has not been used in project")

    monkeypatch.setattr(main.ratelimit, "allow_firestore", explota)
    yield
    main._hits.clear()


def test_si_firestore_falla_el_servicio_sigue_respondiendo(_firestore_caido):
    assert main._limite_ok("1.2.3.4") is True


def test_la_degradacion_sigue_limitando(_firestore_caido):
    """No se degrada a 'pasa todo': se degrada al contador en memoria."""
    for _ in range(main.RATE_LIMIT):
        assert main._limite_ok("5.5.5.5") is True
    assert main._limite_ok("5.5.5.5") is False


def test_la_degradacion_respeta_el_limite_del_carril_de_servicio(_firestore_caido):
    for _ in range(3):
        assert main._limite_ok("__servicio__", 3) is True
    assert main._limite_ok("__servicio__", 3) is False
