"""
Tests del reintento ante cuota agotada (eval/run_eval.py).

Por qué existe: el tier gratis de Gemini permite 15 peticiones por MINUTO. Con
`--judge` el eval hace 2 llamadas por caso, así que revienta a mitad de la
corrida con un 429 — y peor, se lleva puestos todos los resultados ya
calculados. Una herramienta de medición que no sobrevive al rate limit de su
proveedor no mide nada.

El 429 acá NO es un error: es contrapresión. La respuesta correcta es esperar,
no abortar.
"""
import pytest

from eval import run_eval


class CuotaAgotada(Exception):
    """Imita el ClientError del SDK: el 429 viaja adentro del texto."""

    def __str__(self):
        return ("429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
                "generate_content_free_tier_requests, limit: 15")


def test_reintenta_y_termina_devolviendo_el_resultado():
    intentos = {"n": 0}
    dormido = []

    def flaky():
        intentos["n"] += 1
        if intentos["n"] < 3:
            raise CuotaAgotada()
        return "ok"

    assert run_eval._reintentar(flaky, dormir=dormido.append) == "ok"
    assert intentos["n"] == 3
    assert len(dormido) == 2            # esperó entre intento e intento


def test_la_espera_crece_entre_intentos():
    """Backoff: si la cuota está saturada, insistir cada 1s la satura más."""
    dormido = []

    def siempre_falla():
        raise CuotaAgotada()

    with pytest.raises(CuotaAgotada):
        run_eval._reintentar(siempre_falla, intentos=4, dormir=dormido.append)

    assert dormido == sorted(dormido)
    assert dormido[-1] > dormido[0]


def test_no_reintenta_un_error_que_no_es_de_cuota():
    """Una API key inválida no se arregla esperando: tiene que fallar rápido."""
    llamadas = {"n": 0}

    def error_real():
        llamadas["n"] += 1
        raise ValueError("API key inválida")

    with pytest.raises(ValueError):
        run_eval._reintentar(error_real, dormir=lambda s: None)
    assert llamadas["n"] == 1


def test_el_exito_al_primer_intento_no_duerme():
    dormido = []
    assert run_eval._reintentar(lambda: 42, dormir=dormido.append) == 42
    assert dormido == []


def test_reconoce_las_fallas_transitorias_por_texto():
    assert run_eval._es_transitorio(CuotaAgotada()) is True
    assert run_eval._es_transitorio(TimeoutError("The read operation timed out")) is True
    assert run_eval._es_transitorio(OSError("connection reset by peer")) is True
    assert run_eval._es_transitorio(ValueError("API key inválida")) is False


class CuotaDiaria(Exception):
    """El 429 del tope DIARIO. Se distingue por el quotaId, no por el código."""

    def __str__(self):
        return ("429 RESOURCE_EXHAUSTED. {'quotaId': "
                "'GenerateRequestsPerDayPerProjectPerModel-FreeTier', "
                "'quotaValue': '500'}")


def test_la_cuota_diaria_no_se_reintenta():
    """Esperar no la arregla: no se recupera hasta el día siguiente. Reintentar
    con backoff quema 75 segundos para terminar fallando igual, y encima tapa el
    motivo real detrás de un error genérico."""
    llamadas = {"n": 0}

    def sin_cuota():
        llamadas["n"] += 1
        raise CuotaDiaria()

    try:
        run_eval._reintentar(sin_cuota, dormir=lambda s: None)
    except CuotaDiaria:
        pass
    assert llamadas["n"] == 1, "el tope diario tiene que fallar rápido"


def test_distingue_el_tope_diario_del_de_por_minuto():
    assert run_eval._es_cuota_diaria(CuotaDiaria()) is True
    assert run_eval._es_cuota_diaria(CuotaAgotada()) is False
    assert run_eval._es_transitorio(CuotaDiaria()) is False
    assert run_eval._es_transitorio(CuotaAgotada()) is True


def test_reconoce_el_modelo_saturado():
    """503 UNAVAILABLE: 'This model is currently experiencing high demand'. Es
    contrapresión del proveedor, igual que el 429 — apareció en una corrida real
    y tumbó el eval en el primer caso."""
    saturado = RuntimeError(
        "503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is "
        "currently experiencing high demand.', 'status': 'UNAVAILABLE'}}")
    assert run_eval._es_transitorio(saturado) is True


def test_un_parpadeo_de_dns_no_puede_matar_la_corrida():
    """
    `getaddrinfo failed` es transitorio y NO lo parecía.

    Tumbó dos corridas reales seguidas, en los casos 25 y 14 — once minutos de
    reloj y ~50 llamadas al LLM tiradas cada vez, por un fallo de resolución que
    dura un segundo. El texto del error es el problema: no contiene "429", ni
    "503", ni "timeout", **ni siquiera "connection"**, así que caía en el `else`
    de `_es_transitorio` y se propagaba como si fuera una API key inválida.

    Es el peor perfil de bug para una herramienta de medición: no se manifiesta
    como error del RAG sino como una corrida incompleta, y una corrida incompleta
    da métricas sobre una muestra parcial que se leen igual que las buenas —la
    segunda de esas corridas reportó `juez_puntaje: 1.0` sobre 13 de 35 casos—.
    """
    dns = OSError("[Errno 11001] getaddrinfo failed")
    assert run_eval._es_transitorio(dns) is True

    intentos = {"n": 0}

    def flaky():
        intentos["n"] += 1
        if intentos["n"] < 2:
            raise dns
        return "ok"

    assert run_eval._reintentar(flaky, dormir=lambda s: None) == "ok"
    assert intentos["n"] == 2


def test_los_errores_de_red_se_detectan_por_TIPO_y_no_por_texto():
    """
    El mensaje del sistema viene TRADUCIDO al idioma del SO.

    Este cortó una corrida en el caso 8, con el arreglo por substrings ya puesto:

        [WinError 10054] Se ha forzado la interrupción de una conexión
        existente por el host remoto

    La lista buscaba `"connection"` y el texto dice `"conexión"`. Windows localiza
    los errores del sistema, así que **cualquier** clasificación por texto en
    inglés falla en una máquina que no esté en inglés — y falla en silencio,
    tratando un corte de red como si fuera una API key inválida.

    La lección es sobre el método, no sobre este error puntual: los fallos de red
    tienen un TIPO (`OSError` y sus subclases: `ConnectionError`,
    `ConnectionResetError`, `socket.gaierror`) y **el tipo no se traduce**. El
    texto queda solo para lo que de verdad viaja como texto: los 429 y 503 que el
    SDK del proveedor devuelve dentro del mensaje.
    """
    for e in (ConnectionResetError(
                  "[WinError 10054] Se ha forzado la interrupción de una "
                  "conexión existente por el host remoto"),
              ConnectionError("connexion réinitialisée par le pair"),
              OSError("[Errno 11001] getaddrinfo failed"),
              TimeoutError("tiempo de espera agotado")):
        assert run_eval._es_transitorio(e) is True, e


def test_una_falla_de_red_envuelta_por_el_sdk_sigue_siendo_transitoria():
    """
    El SDK del proveedor envuelve la excepción de red en una suya.

    Si solo se mira el objeto de arriba, el `OSError` original queda escondido en
    `__cause__` y la corrida se cae igual. Recorrer la cadena cuesta tres líneas
    y cubre el caso más probable en producción: las librerías HTTP casi nunca
    dejan pasar la excepción cruda.
    """
    try:
        try:
            raise ConnectionResetError("[WinError 10054] conexión interrumpida")
        except ConnectionResetError as original:
            raise RuntimeError("fallo al generar contenido") from original
    except RuntimeError as envuelta:
        assert run_eval._es_transitorio(envuelta) is True


def test_reconoce_las_variantes_de_fallo_de_red_por_plataforma():
    """
    El mismo fallo se llama distinto en cada sistema, y el harness corre en
    Windows (local) y en Linux (contenedor). Cubrir una sola forma deja la otra
    tumbando corridas.
    """
    for texto in ("[Errno 11001] getaddrinfo failed",                 # Windows
                  "[Errno -3] Temporary failure in name resolution",  # Linux
                  "[Errno -2] Name or service not known",             # Linux
                  "Network is unreachable"):
        assert run_eval._es_transitorio(OSError(texto)) is True, texto

    # Y el contraste que da sentido al test: un error de verdad sigue sin
    # reintentarse. Si todo fuera transitorio, el backoff tardaría 75 segundos
    # en darte una noticia que ya se sabía en el primer intento.
    assert run_eval._es_transitorio(ValueError("API key inválida")) is False


def test_el_timeout_tambien_se_reintenta():
    """Un timeout es la otra forma en que el tier gratis dice 'ahora no'."""
    intentos = {"n": 0}

    def flaky():
        intentos["n"] += 1
        if intentos["n"] < 2:
            raise TimeoutError("The read operation timed out")
        return "ok"

    assert run_eval._reintentar(flaky, dormir=lambda s: None) == "ok"
    assert intentos["n"] == 2
