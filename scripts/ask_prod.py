"""
ask_prod.py — Pregunta al RAG DESPLEGADO desde la consola.

`scripts/ask.py` ya hacia esto, pero contra el pipeline LOCAL: usa el Chroma de
esta maquina, el modelo de esta maquina y la key de este .env. Sirve para iterar
el prompt; no dice nada de lo que responde el servicio que ve la gente.

Para eso quedaba curl, y ahi hay una trampa concreta. En la consola de Windows,

    curl -X POST .../ask -d '{"question":"¿que sillones hay?"}'

manda los acentos en la codificacion de la consola y no en UTF-8. El JSON llega
roto y la API contesta 400 "There was an error parsing the body" — que se lee
como un problema del servidor cuando el que esta mal es el pedido. Este script
arma el JSON en Python y lo manda como bytes UTF-8, asi que el problema no
existe.

SOLO USA LA BIBLIOTECA ESTANDAR, a proposito. Importar `rag` arrastraria chromadb
y onnxruntime para mandar un POST, y esto tiene que poder correr desde cualquier
maquina —una que no clono el repo entero, una que no tiene el venv— porque la
mitad de su utilidad es comprobar produccion desde afuera.

Uso:
    python scripts/ask_prod.py "que sillones tienen y cuanto salen"
    python scripts/ask_prod.py "y la tapiceria?" --historial "que garantia tiene?"
    python scripts/ask_prod.py "hola" --stream        # el camino que usa el front
    python scripts/ask_prod.py "hola" --url http://localhost:8080
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# La URL del servicio desplegado. Se puede pisar con --url o RAG_URL; el default
# esta aca para que el comando funcione sin configurar nada, que es lo que uno
# quiere de una herramienta de diagnostico.
URL_DEFAULT = os.getenv(
    "RAG_URL", "https://rag-api-lvs2smah3a-rj.a.run.app").rstrip("/")

RAIZ = Path(__file__).resolve().parent.parent


def armar_payload(pregunta: str, historial: list[dict] | None = None) -> bytes:
    """
    El cuerpo del POST, como bytes UTF-8.

    `ensure_ascii=False` deja los acentos legibles en vez de escaparlos a
    \\uXXXX: las dos formas son JSON valido, pero una se puede leer cuando uno
    esta mirando el payload para depurar y la otra no.

    El `historial` solo viaja si lo hay. Mandar una lista vacia no es lo mismo
    que no mandar el campo: el modelo del lado del servidor tiene su propio
    default, y conviene ejercitar el camino real de alguien que pregunta suelto.
    """
    cuerpo: dict = {"question": pregunta}
    if historial:
        cuerpo["historial"] = historial
    return json.dumps(cuerpo, ensure_ascii=False).encode("utf-8")


def leer_token(env: Path | None = None) -> str:
    """
    El token de servicio, del entorno o del .env. Vacio si no hay.

    El .env se parsea a mano en vez de con python-dotenv porque este script no
    tiene dependencias y no las va a tener: poder correrlo en una maquina pelada
    es la mitad de para lo que sirve.

    Sin token se va por el carril PUBLICO y la demo responde igual, asi que la
    ausencia no es un error. Con token se entra por el carril de servicio, que
    tiene su propio bucket de rate limit — util cuando uno esta probando varias
    preguntas seguidas y no quiere comerse el limite por IP.
    """
    del_entorno = os.getenv("RAG_API_KEY", "").strip()
    if del_entorno:
        return del_entorno

    ruta = env if env is not None else RAIZ / ".env"
    if not ruta.exists():
        return ""
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue
        clave, _, valor = linea.partition("=")
        if clave.strip() == "RAG_API_KEY":
            return valor.strip().strip("\"'")
    return ""


def describir_error(codigo: int, cuerpo: str) -> str:
    """
    Traduce el codigo HTTP a algo que diga que hacer.

    El 400 se explica aparte porque su causa MAS probable desde un cliente de
    consola no es una pregunta invalida: es un payload mal codificado. Que el
    mensaje lo diga ahorra el rato que se pierde revisando el servidor —paso—.
    """
    detalle = ""
    try:
        detalle = json.loads(cuerpo).get("detail", "")
    except Exception:
        detalle = (cuerpo or "")[:200]

    if codigo == 400:
        return (f"400 — la API no pudo parsear el cuerpo ({detalle}). Casi "
                f"siempre es CODIFICACION, no la pregunta: si estas mandando "
                f"esto con `curl -d` desde Windows, los acentos salen en la "
                f"codificacion de la consola y no en UTF-8. Este script no "
                f"deberia producirlo; si lo ves, avisá.")
    if codigo == 401:
        return (f"401 — falta el token de servicio o no es valido ({detalle}). "
                f"Se lee de RAG_API_KEY (entorno o .env). Con RAG_REQUIRE_AUTH "
                f"en true el carril publico esta cerrado.")
    if codigo == 422:
        return (f"422 — el payload no pasa la validacion del borde: "
                f"{detalle}. Suele ser un tope excedido (pregunta muy larga, "
                f"demasiados turnos de historial).")
    if codigo == 429:
        return (f"429 — rate limit ({detalle}). Es por IP; con el token de "
                f"servicio se entra por un bucket propio y mas alto.")
    if codigo == 503:
        return (f"503 — el proveedor dijo 'ahora no' ({detalle}): cuota del "
                f"minuto agotada o modelo saturado. Se pasa esperando.")
    if codigo == 500:
        return (f"500 — fallo del lado del servidor ({detalle}). El texto real "
                f"queda en Cloud Logging, no se manda al cliente a proposito.")
    return f"{codigo} — {detalle}"


def formatear(respuesta: dict) -> str:
    """Arma la salida legible. Tolera que falten claves."""
    partes = [respuesta.get("answer", "") or "(sin respuesta)"]

    fuentes = respuesta.get("sources") or []
    if fuentes:
        vistas = list(dict.fromkeys(f.get("fuente", "?") for f in fuentes))
        partes.append("\nfuentes  : " + " · ".join(vistas))

    productos = respuesta.get("productos") or []
    if productos:
        partes.append("productos: " + " · ".join(
            p.get("nombre", "?") for p in productos))
    else:
        # Explicar el vacio en vez de mostrarlo como un hueco. `productos` se
        # llena SOLO cuando el modelo nombra un producto del catalogo, asi que
        # una pregunta de envios lo deja vacio y eso es correcto. Sin esta linea
        # se lee como "el catalogo esta caido" — diagnostico equivocado que ya
        # costo un rato.
        partes.append("productos: (ninguno — se llenan solo si la respuesta "
                      "NOMBRA un producto; vacio no significa catalogo caido)")

    sugerencias = respuesta.get("suggestions") or []
    if sugerencias:
        partes.append("sugeridas: " + " | ".join(sugerencias))
    return "\n".join(partes)


def preguntar(url: str, payload: bytes, token: str, ruta: str = "/ask",
              timeout: float = 120.0):
    """Manda el POST. Devuelve (codigo, cuerpo_texto, segundos)."""
    cabeceras = {"Content-Type": "application/json; charset=utf-8"}
    if token:
        cabeceras["Authorization"] = f"Bearer {token}"

    pedido = urllib.request.Request(url + ruta, data=payload,
                                    headers=cabeceras, method="POST")
    inicio = time.perf_counter()
    try:
        with urllib.request.urlopen(pedido, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8"), time.perf_counter() - inicio
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), time.perf_counter() - inicio


def _imprimir_stream(cuerpo: str) -> None:
    """Rearma los eventos SSE de /ask/stream, que es el camino que usa el front."""
    texto, fuentes, sugerencias, productos = "", [], [], []
    for linea in cuerpo.splitlines():
        if not linea.startswith("data: "):
            continue
        try:
            ev = json.loads(linea[6:])
        except Exception:
            continue
        tipo = ev.get("type")
        if tipo == "token":
            texto += ev.get("text", "")
        elif tipo == "sources":
            fuentes = ev.get("sources", [])
        elif tipo == "suggestions":
            sugerencias = ev.get("suggestions", [])
        elif tipo == "productos":
            productos = ev.get("productos", [])
        elif tipo == "error":
            print(f"  [evento de error] {ev.get('message')}")
    print(formatear({"answer": texto, "sources": fuentes,
                     "productos": productos, "suggestions": sugerencias}))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pregunta al RAG desplegado (no al pipeline local).")
    parser.add_argument("pregunta")
    parser.add_argument("--url", default=URL_DEFAULT,
                        help=f"Base del servicio. Default: {URL_DEFAULT}")
    parser.add_argument("--historial", nargs="*", default=[], metavar="PREGUNTA",
                        help="Preguntas previas, en orden. Se mandan con una "
                             "respuesta vacia: alcanza para dar contexto a la "
                             "consulta de busqueda.")
    parser.add_argument("--stream", action="store_true",
                        help="Usa /ask/stream (SSE), que es el endpoint que "
                             "consume el frontend. Util para comprobar ese "
                             "camino y no solo el de /ask.")
    parser.add_argument("--json", action="store_true", dest="crudo",
                        help="Imprime la respuesta cruda, sin formatear.")
    args = parser.parse_args()

    historial = [{"pregunta": p, "respuesta": ""} for p in args.historial]
    payload = armar_payload(args.pregunta, historial)
    token = leer_token()
    ruta = "/ask/stream" if args.stream else "/ask"

    url = args.url.rstrip("/")
    print(f"POST {url}{ruta}  ({'con' if token else 'sin'} token de servicio)")
    codigo, cuerpo, segundos = preguntar(url, payload, token, ruta)
    print(f"HTTP {codigo} en {segundos:.2f}s\n")

    if codigo != 200:
        print(describir_error(codigo, cuerpo), file=sys.stderr)
        return 1

    if args.crudo:
        print(cuerpo)
    elif args.stream:
        _imprimir_stream(cuerpo)
    else:
        print(formatear(json.loads(cuerpo)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
