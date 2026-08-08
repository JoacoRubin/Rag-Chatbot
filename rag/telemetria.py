"""
telemetria.py — Desglose de latencia, tokens y costo de cada request.

Qué problema resuelve. La API ya logueaba una latencia por request, pero UNA
SOLA y en texto plano:

    POST /ask -> 200 (2431 ms) ip=1.2.3.4

Ese número no se puede accionar. Cuando una respuesta tarda no dice si fue el
retrieval, el catálogo (que le pega a una API externa que se duerme) o Gemini, y
sin esa atribución la única forma de averiguarlo es reproducir el problema a
mano. Peor todavía: los TOKENS —que son lo que consume la cuota gratis, o sea el
recurso escaso de este proyecto— no se medían en ningún lado, a pesar de que el
SDK los devuelve en cada respuesta dentro de `usage_metadata`.

Por qué JSON estructurado y no más texto. En Cloud Run el stdout va a Cloud
Logging, que reconoce las líneas JSON y las indexa por campo: con esto se puede
preguntar "el p95 de `llm_ms` de la última semana" o "cuántos tokens se
gastaron hoy" sin infraestructura nueva, sin un vendor externo y sin un salto de
red adentro del camino crítico de la request. La alternativa (una plataforma de
observabilidad) agregaría una dependencia, una clave que rotar y una llamada de
red en cada respuesta, para una demo que recibe decenas de visitas por día.

Cómo se usa: quien atiende la request crea un registro y lo va llenando. El
registro es LOCAL a la request —un dict que se pasa—, no un global: dos
peticiones concurrentes no pueden pisarse los tiempos.

    tel = telemetria.nueva(ruta="/ask")
    with telemetria.medir(tel, "retrieval"):
        chunks = retrieval.search(...)
    ...
    logger.info(telemetria.linea(tel))

REGLA QUE GOBIERNA TODO ESTE MÓDULO: la telemetría NUNCA puede tumbar la request
que está midiendo. Es el mismo criterio que el precalentado (`api/main.py`): si
el instrumento se rompe, se pierde la medición, no la respuesta del usuario. Por
eso `registrar_uso` tolera respuestas sin contadores y `linea` serializa a la
fuerza lo que no sepa convertir.
"""
import contextlib
import json
import time

from . import config


def nueva(**campos) -> dict:
    """Un registro nuevo, opcionalmente con campos ya conocidos (ruta, ip, etc.)."""
    return dict(campos)


@contextlib.contextmanager
def medir(registro: dict, etapa: str):
    """
    Cronometra un bloque y anota `<etapa>_ms` en el registro.

    El `finally` no es decorativo: el caso que más interesa medir es justamente
    el que falla. Sin él, una llamada a Gemini que revienta a los 60 s por
    timeout no dejaría ningún número, y ese es exactamente el incidente que uno
    quiere poder reconstruir al día siguiente.
    """
    inicio = time.perf_counter()
    try:
        yield
    finally:
        registro[f"{etapa}_ms"] = round((time.perf_counter() - inicio) * 1000, 1)


def registrar_uso(registro: dict, respuesta, acumular: bool = False) -> None:
    """
    Saca los contadores de tokens de una respuesta del SDK de Gemini.

    Dos modos, y la diferencia importa:

    - ASIGNA (default) — es lo correcto para `generate_content_stream`: los
      chunks van llegando vacíos y el contador viaja en el último, así que
      llamarla en cada chunk converge al valor final. Sumar contaría el total una
      vez por chunk.
    - ACUMULA (`acumular=True`) — para el ROUTER, que hace dos llamadas completas
      por pregunta (una elige la herramienta, otra redacta). Ahí asignar haría
      que la segunda pise a la primera, y el router se justifica justamente con
      un ahorro de tokens MEDIDO: reportar solo la última llamada inflaría ese
      ahorro y la decisión de adoptarlo se tomaría sobre un número que no es.

    Tolera que no haya nada que leer (respuesta sin `usage_metadata`, o con los
    contadores en None, que Gemini a veces manda así). Es telemetría: su trabajo
    es observar el sistema, no agregarle formas nuevas de fallar.
    """
    uso = getattr(respuesta, "usage_metadata", None)
    if uso is None:
        registro.setdefault("tokens_in", 0)
        registro.setdefault("tokens_out", 0)
        registro.setdefault("tokens_total", 0)
        return

    entrada = getattr(uso, "prompt_token_count", None) or 0
    salida = getattr(uso, "candidates_token_count", None) or 0
    # El total se DERIVA si el proveedor no lo mandó, en vez de quedar en 0 al
    # lado de dos contadores con valor: un tablero que muestra 1200 de entrada,
    # 300 de salida y 0 de total no se lee como un dato faltante, se lee como un
    # bug — y manda a buscarlo donde no está.
    total = getattr(uso, "total_token_count", None) or (entrada + salida)

    if acumular:
        entrada += registro.get("tokens_in", 0)
        salida += registro.get("tokens_out", 0)
        total += registro.get("tokens_total", 0)

    registro["tokens_in"] = entrada
    registro["tokens_out"] = salida
    registro["tokens_total"] = total
    # Se recalcula sobre el acumulado, no se suma: si se sumaran dos costos ya
    # redondeados, el error de redondeo se acumularía con cada llamada.
    registro["costo_usd"] = costo_usd(entrada, salida)


def costo_usd(tokens_in: int, tokens_out: int,
              usd_in: float | None = None, usd_out: float | None = None) -> float:
    """
    Costo estimado de una llamada, según las tarifas por millón de tokens.

    El default es 0 y es la respuesta CORRECTA para este proyecto: corre en el
    tier gratis de Gemini, sin tarjeta. Informar un costo inventado sería peor
    que no informar ninguno —un número que nadie puede verificar contamina todo
    el tablero—, y hardcodear la lista de precios del proveedor garantiza que
    quede vieja: cambia sin avisar y nadie se entera hasta que el número miente.

    Las tarifas se configuran por env (`GEMINI_USD_POR_MILLON_IN` / `_OUT`) el
    día que el servicio pase a un tier pago. El día que eso pase, este campo
    empieza a valer sin tocar una línea de código.
    """
    entrada = config.GEMINI_USD_POR_MILLON_IN if usd_in is None else usd_in
    salida = config.GEMINI_USD_POR_MILLON_OUT if usd_out is None else usd_out
    return (tokens_in / 1_000_000) * entrada + (tokens_out / 1_000_000) * salida


def linea(registro: dict) -> str:
    """
    El registro como JSON de UN SOLO renglón, listo para Cloud Logging.

    Un renglón porque Cloud Logging arma una entrada por línea de stdout: un JSON
    indentado se convierte en doce entradas rotas, ninguna parseable, y el campo
    estructurado que uno quería consultar deja de existir.

    `default=str` es el seguro: si alguien mete en el registro algo que no sea
    JSON —un objeto de dominio, una excepción—, se serializa su repr en vez de
    hacer estallar el logueo. Otra vez: el instrumento no puede tumbar la request
    que está midiendo.
    """
    return json.dumps(registro, ensure_ascii=False, separators=(",", ":"),
                      default=str)
