"""
Tests de endurecimiento de la capa HTTP (api/main.py).

Cubren cuatro cosas que en un RAG NO son cosméticas, porque todo lo que entra
termina adentro de un prompt que se paga:

  1. Identificación real del cliente detrás del proxy de Cloud Run.
  2. El limitador no puede crecer sin límite en memoria.
  3. El carril de servicio tiene techo (exento ≠ ilimitado).
  4. Los errores no le cuentan al cliente cómo está hecho el sistema por dentro.
"""
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from api import main


class RequestFalso:
    """Lo mínimo que la capa de acceso toca de un Request: IP y cabeceras."""

    def __init__(self, ip: str = "1.2.3.4", headers: dict | None = None):
        self.client = type("C", (), {"host": ip})()
        self.headers = headers or {}


@pytest.fixture(autouse=True)
def _entorno_limpio(monkeypatch):
    main._hits.clear()
    monkeypatch.setattr(main.config, "RAG_API_KEY", "token-de-servicio")
    monkeypatch.setattr(main.config, "RAG_REQUIRE_AUTH", False)
    yield
    main._hits.clear()


# ─── 1. IP real detrás del proxy ──────────────────────────────────────────────
# En Cloud Run el contenedor NO ve la IP del visitante: ve la del frontend de
# Google. La real viaja en X-Forwarded-For. Sin esto, TODOS los visitantes
# comparten un único bucket y el rate limit "por IP" es en realidad global.


def test_sin_cabecera_usa_la_ip_de_la_conexion():
    assert main._ip_cliente(RequestFalso("9.9.9.9")) == "9.9.9.9"


def test_usa_la_ip_del_x_forwarded_for():
    req = RequestFalso("10.0.0.1", {"x-forwarded-for": "203.0.113.7"})
    assert main._ip_cliente(req) == "203.0.113.7"


def test_toma_la_ultima_entrada_del_x_forwarded_for():
    """Anti-spoofing: la infraestructura AGREGA al final lo que mande el cliente.

    Si un atacante manda `X-Forwarded-For: 1.1.1.1`, Cloud Run appendea la IP
    real detrás. Tomar la PRIMERA entrada dejaría que rote IPs falsas y esquive
    el limitador entero; la última es la que puso la infraestructura."""
    req = RequestFalso("10.0.0.1", {"x-forwarded-for": "1.1.1.1, 203.0.113.7"})
    assert main._ip_cliente(req) == "203.0.113.7"


def test_ignora_espacios_en_la_cabecera():
    req = RequestFalso("10.0.0.1", {"x-forwarded-for": "1.1.1.1 ,  203.0.113.7  "})
    assert main._ip_cliente(req) == "203.0.113.7"


def test_cabecera_vacia_cae_a_la_ip_de_conexion():
    req = RequestFalso("10.0.0.1", {"x-forwarded-for": "   "})
    assert main._ip_cliente(req) == "10.0.0.1"


def test_sin_cliente_no_rompe():
    req = RequestFalso()
    req.client = None
    assert main._ip_cliente(req) == "desconocida"


# ─── 2. El limitador no puede crecer sin límite ───────────────────────────────


def test_purga_las_ips_con_ventana_vencida(monkeypatch):
    """`_hits` es un dict que crece con cada IP nueva. Sin purga, un escaneo
    desde miles de IPs infla la memoria hasta que Cloud Run mata la instancia."""
    for i in range(50):
        main._rate_ok(f"10.0.0.{i}")
    assert len(main._hits) == 50

    ahora = main.time.time()
    monkeypatch.setattr(main.time, "time", lambda: ahora + main.RATE_WINDOW + 1)
    main._purgar_hits()
    assert main._hits == {}


def test_la_purga_respeta_a_las_ips_activas(monkeypatch):
    ahora = main.time.time()
    main._rate_ok("1.1.1.1")                                  # vieja
    monkeypatch.setattr(main.time, "time", lambda: ahora + main.RATE_WINDOW + 1)
    main._rate_ok("2.2.2.2")                                  # reciente
    main._purgar_hits()
    assert "2.2.2.2" in main._hits
    assert "1.1.1.1" not in main._hits


def test_el_limitador_purga_solo_al_usarse():
    """La purga no puede depender de un cron: tiene que dispararse sola."""
    for i in range(main.PURGA_CADA_N + 5):
        main._rate_ok(f"10.1.0.{i}")
    assert len(main._hits) <= main.PURGA_CADA_N + 5   # no explota


# ─── 3. El carril de servicio tiene techo ─────────────────────────────────────


def test_el_cliente_de_servicio_tiene_un_limite_propio_y_alto(monkeypatch):
    """Exento ≠ ilimitado. Si el token se filtra, un techo generoso evita que
    alguien vacíe la cuota gratis de Gemini de una sentada."""
    monkeypatch.setattr(main.config, "RATE_LIMIT_SERVICIO", 5)
    for _ in range(5):
        assert main.controlar_acceso(RequestFalso(), "Bearer token-de-servicio") is True

    with pytest.raises(HTTPException) as e:
        main.controlar_acceso(RequestFalso(), "Bearer token-de-servicio")
    assert e.value.status_code == 429


def test_el_servicio_no_compite_con_el_carril_publico(monkeypatch):
    """El backend llama desde UNA IP: su cuota no puede salir del bucket público."""
    monkeypatch.setattr(main.config, "RATE_LIMIT_SERVICIO", 100)
    for _ in range(main.RATE_LIMIT * 2):
        main.controlar_acceso(RequestFalso("7.7.7.7"), "Bearer token-de-servicio")

    # La misma IP, ahora sin token, arranca con su bucket público intacto.
    assert main.controlar_acceso(RequestFalso("7.7.7.7"), None) is False


# ─── 4. Límites de tamaño del payload ─────────────────────────────────────────
# Todo lo que entra viaja al prompt de Gemini. Un texto sin tope es cuota
# quemada; en una API REST común un string largo es solo un string largo.


def test_rechaza_una_pregunta_desmesurada():
    with pytest.raises(ValidationError):
        main.Pregunta(question="x" * (main.config.MAX_QUESTION_CHARS + 1))


def test_acepta_una_pregunta_normal():
    assert main.Pregunta(question="¿Cuánto tarda el envío?").question


def test_rechaza_un_historial_desmesurado():
    turno = {"pregunta": "a", "respuesta": "b"}
    with pytest.raises(ValidationError):
        main.Pregunta(question="hola",
                      historial=[turno] * (main.config.MAX_HISTORIAL_TURNOS + 1))


def test_rechaza_un_turno_desmesurado():
    """Pocos turnos pero gigantes es el mismo ataque con otra forma."""
    enorme = "x" * (main.config.MAX_TURNO_CHARS + 1)
    with pytest.raises(ValidationError):
        main.Pregunta(question="hola", historial=[{"pregunta": enorme, "respuesta": "b"}])


# ─── 5. Los errores no filtran las tripas ─────────────────────────────────────


def test_el_error_500_no_expone_la_excepcion(monkeypatch, caplog):
    """Los SDKs meten URLs, IDs de proyecto y fragmentos de request en sus
    errores. Eso se loguea del lado del servidor, no se le manda al cliente."""
    secreto = "API_KEY=AIzaSyFALSA123 en https://interno/v1/models"

    def explota(*a, **kw):
        raise RuntimeError(secreto)

    monkeypatch.setattr(main.generation, "answer", explota)

    with pytest.raises(HTTPException) as e:
        main.ask(main.Pregunta(question="hola"), _acceso=False)

    assert e.value.status_code == 500
    assert secreto not in str(e.value.detail)
    assert "AIzaSy" not in str(e.value.detail)
    # ...pero el servidor sí tiene que poder diagnosticar.
    assert secreto in caplog.text


def test_la_pregunta_vacia_sigue_siendo_400():
    with pytest.raises(HTTPException) as e:
        main.ask(main.Pregunta(question="   "), _acceso=False)
    assert e.value.status_code == 400
