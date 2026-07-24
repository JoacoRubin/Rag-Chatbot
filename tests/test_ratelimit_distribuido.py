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
