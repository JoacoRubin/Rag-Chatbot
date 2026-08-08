"""
Tests del token de servicio (api/main.py).

El token NO cierra /ask: lo que hace es DISTINGUIR al backend que consume esta
API (el Express de la mueblería) de un visitante de la demo pública.

Por qué existe: el backend llama desde UNA sola IP, así que sin token todos sus
usuarios comparten el mismo bucket del rate limit por IP y se bloquean entre
ellos. Con token pasa a un bucket PROPIO y mucho más alto (no exento: ver
`config.RATE_LIMIT_SERVICIO` y tests/test_seguridad_api.py — un token filtrado
sin techo vaciaría la cuota gratis de Gemini de una sentada).
"""
from collections import deque

import pytest
from fastapi import HTTPException

from api import main

TOKEN = "un-token-de-servicio-largo-y-secreto"


class RequestFalso:
    """Lo mínimo que `controlar_acceso` toca de un Request: la IP del cliente."""

    def __init__(self, ip: str = "1.2.3.4"):
        self.client = type("C", (), {"host": ip})()


@pytest.fixture(autouse=True)
def _entorno_limpio(monkeypatch):
    """Cada test arranca con el contador de IPs vacío y el token configurado."""
    main._hits.clear()
    monkeypatch.setattr(main.config, "RAG_API_KEY", TOKEN)
    monkeypatch.setattr(main.config, "RAG_REQUIRE_AUTH", False)
    yield
    main._hits.clear()


# ─── Validación del token ─────────────────────────────────────────────────────


def test_reconoce_el_token_correcto():
    assert main._token_valido(f"Bearer {TOKEN}") is True


def test_rechaza_un_token_equivocado():
    assert main._token_valido("Bearer otro-token-cualquiera") is False


def test_rechaza_sin_cabecera():
    assert main._token_valido(None) is False


def test_el_esquema_bearer_es_case_insensitive():
    # Los clientes HTTP no se ponen de acuerdo en la capitalización del esquema;
    # el RFC 7235 lo declara insensible a mayúsculas.
    assert main._token_valido(f"bearer {TOKEN}") is True


def test_rechaza_otro_esquema_de_autorizacion():
    assert main._token_valido(f"Basic {TOKEN}") is False


def test_sin_token_configurado_nadie_es_de_servicio(monkeypatch):
    # Si no hay RAG_API_KEY seteada, mandar cualquier cosa no puede volverte
    # cliente de servicio. Si no, un deploy sin la env var dejaría el rate
    # limit desactivado para cualquiera que mande un Bearer inventado.
    monkeypatch.setattr(main.config, "RAG_API_KEY", "")
    assert main._token_valido("Bearer lo-que-sea") is False


# ─── El portero de /ask ───────────────────────────────────────────────────────


def test_el_cliente_de_servicio_no_gasta_el_rate_limit():
    # Muchas más peticiones que el límite, todas desde la misma IP: es el caso
    # real del backend, donde TODOS los usuarios comparten IP de origen.
    for _ in range(main.RATE_LIMIT * 3):
        assert (
            main.controlar_acceso(RequestFalso(), f"Bearer {TOKEN}") is True
        ), "el backend no debería competir con sus propios usuarios por el bucket"


def test_un_visitante_sin_token_si_pasa_por_el_rate_limit():
    for _ in range(main.RATE_LIMIT):
        assert main.controlar_acceso(RequestFalso(), None) is False

    with pytest.raises(HTTPException) as e:
        main.controlar_acceso(RequestFalso(), None)
    assert e.value.status_code == 429


def test_un_token_invalido_cae_en_el_carril_publico():
    # No es un 401: con RAG_REQUIRE_AUTH en false la demo es abierta, así que un
    # token roto simplemente no otorga privilegios.
    assert main.controlar_acceso(RequestFalso(), "Bearer basura") is False


def test_el_rate_limit_del_carril_publico_sigue_siendo_por_ip():
    for _ in range(main.RATE_LIMIT):
        main.controlar_acceso(RequestFalso("10.0.0.1"), None)

    with pytest.raises(HTTPException):
        main.controlar_acceso(RequestFalso("10.0.0.1"), None)

    # Otra IP arranca con su cuenta intacta.
    assert main.controlar_acceso(RequestFalso("10.0.0.2"), None) is False


# ─── Modo cerrado (RAG_REQUIRE_AUTH) ──────────────────────────────────────────


def test_en_modo_cerrado_sin_token_es_401(monkeypatch):
    monkeypatch.setattr(main.config, "RAG_REQUIRE_AUTH", True)

    with pytest.raises(HTTPException) as e:
        main.controlar_acceso(RequestFalso(), None)
    assert e.value.status_code == 401


def test_en_modo_cerrado_el_token_valido_sigue_entrando(monkeypatch):
    monkeypatch.setattr(main.config, "RAG_REQUIRE_AUTH", True)
    assert main.controlar_acceso(RequestFalso(), f"Bearer {TOKEN}") is True


def test_el_modo_cerrado_no_rompe_la_ventana_del_limitador(monkeypatch):
    # Un 401 no debe consumir cupo: si no, alguien sin token te vacía el bucket
    # de una IP legítima a fuerza de requests rechazadas.
    monkeypatch.setattr(main.config, "RAG_REQUIRE_AUTH", True)
    for _ in range(main.RATE_LIMIT * 2):
        with pytest.raises(HTTPException):
            main.controlar_acceso(RequestFalso("8.8.8.8"), None)

    monkeypatch.setattr(main.config, "RAG_REQUIRE_AUTH", False)
    assert main.controlar_acceso(RequestFalso("8.8.8.8"), None) is False, (
        "las requests rechazadas por falta de token no deberían gastar el cupo"
    )


def test_la_comparacion_del_token_es_en_tiempo_constante():
    # No se puede medir el timing de forma confiable en un test, así que se
    # verifica estructuralmente: que use compare_digest y no ==. Un `==` sobre
    # strings corta en el primer byte distinto, y esa diferencia de tiempo
    # permite reconstruir el token carácter por carácter.
    import inspect

    fuente = inspect.getsource(main._token_valido)
    assert "compare_digest" in fuente
    assert deque is not None      # el import lo usa el resto del módulo
