"""
catalog.py — Catálogo de productos EN VIVO como segunda fuente de contexto.

¿Por qué un módulo aparte y no ingestar los productos en Chroma? Por dos razones,
y conviene tenerlas claras porque es una decisión de arquitectura:

1. **Un RAG no sabe agregar.** El retrieval trae los K chunks más PARECIDOS a la
   pregunta. "¿Cuál es el producto más caro?" necesita un MAX sobre TODOS los
   productos, no los 5 más parecidos. La similitud coseno compara texto, no sabe
   que 320000 > 245000. Ingestar el catálogo NO arreglaría esa pregunta.

2. **Los precios cambian.** Un índice vectorial es una foto del momento de la
   ingesta. El catálogo es estado vivo: se lee de la API en cada consulta.

La solución es meter el catálogo COMPLETO en el contexto. Se puede porque es
chico (~11 productos, ~6 KB). Costo: CERO llamadas extra al LLM — viaja en el
mismo request. Límite honesto: esto escala hasta ~50-100 productos; más que eso
no entra en el prompt y ahí sí haría falta tool calling o filtrado previo.
"""
import json
import logging
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

from . import config

logger = logging.getLogger("rag-api")

# Cache con TTL: el catálogo no cambia entre dos preguntas seguidas, así que no
# le pegamos a la API de productos en cada consulta. Guarda (timestamp, productos).
_cache: tuple[float, list[dict]] | None = None


def _normalizar(payload) -> list[dict]:
    """
    Acepta las dos formas usuales de respuesta y devuelve siempre una lista.

    La API de la mueblería envuelve en {"data": [...]}, pero una API REST pelada
    devolvería [...] directo. Soportamos ambas para no atarnos a un backend.
    """
    if isinstance(payload, dict):
        payload = payload.get("data", payload.get("productos", []))
    return [p for p in payload if isinstance(p, dict)] if isinstance(payload, list) else []


def _descargar(url: str, timeout: float) -> list[dict]:
    """GET a la API de productos. Sin dependencias nuevas: urllib de la stdlib."""
    peticion = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(peticion, timeout=timeout) as respuesta:
        return _normalizar(json.loads(respuesta.read().decode("utf-8")))


def fetch(forzar: bool = False) -> list[dict]:
    """
    Devuelve el catálogo, usando cache con TTL.

    FALLA BLANDO a propósito: si la API de productos está caída, devuelve [] y el
    chatbot sigue respondiendo sobre envíos, garantía y pagos. Una tienda con el
    catálogo caído tiene que seguir contestando "¿cuánto tarda el envío?".
    """
    global _cache

    if not config.CATALOG_API_URL:
        return []

    ahora = time.time()
    if not forzar and _cache and (ahora - _cache[0]) < config.CATALOG_TTL_SECONDS:
        return _cache[1]

    try:
        productos = _descargar(config.CATALOG_API_URL, config.CATALOG_TIMEOUT)
        _cache = (ahora, productos)
        return productos
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as e:
        logger.warning("Catálogo no disponible (%s). Se responde solo con documentos.", e)
        # Si teníamos una copia vieja, es mejor que nada: catálogo viejo > sin catálogo.
        return _cache[1] if _cache else []


# Secuencias con las que se ESTRUCTURA el prompt: los rótulos que separan las
# fuentes y el delimitador que corta las sugerencias. Si un texto de afuera las
# puede escribir, fabrica una sección entera o rompe el parseo de la respuesta.
_ESTRUCTURALES = re.compile(r"={3,}|#{3,}")


def limpiar(valor) -> str:
    """
    Sanea un texto que viene de AFUERA antes de meterlo en el prompt.

    El catálogo es la única fuente del contexto que no controlamos: llega de una
    API externa. Esto no intenta adivinar intenciones (filtrar "palabras malas"
    se esquiva siempre); hace algo más chico y más sólido: le saca la capacidad
    de FALSIFICAR LA ESTRUCTURA del prompt, y lo acota de tamaño.

    Sin esto, una descripción de producto con `=== CATÁLOGO COMPLETO ===` adentro
    se lee igual que una sección real, y una con `###SUGERENCIAS###` parte la
    respuesta al medio.
    """
    if valor is None:
        return ""
    texto = str(valor)
    # Caracteres de control (menos tab y salto de línea): ruido invisible.
    texto = "".join(c for c in texto if c in "\t\n" or ord(c) >= 32)
    texto = _ESTRUCTURALES.sub("-", texto)
    if len(texto) > config.CATALOG_MAX_CAMPO_CHARS:
        texto = texto[:config.CATALOG_MAX_CAMPO_CHARS] + "…"
    return texto.strip()


def _linea_detalles(detalles) -> str:
    """Aplana el dict de `detalles` (medidas, materiales...) en una sola línea."""
    if not isinstance(detalles, dict):
        return ""
    return " | ".join(f"{limpiar(k)}: {limpiar(v)}" for k, v in detalles.items() if v)


def formatear(productos: list[dict]) -> str:
    """
    Arma el bloque de catálogo que va al prompt.

    Formato plano y compacto: un producto por bloque, con el precio como número
    limpio para que el modelo pueda COMPARARLOS (que es lo que el retrieval no
    puede hacer). Se marca el sin stock explícitamente para no recomendar algo
    que no se puede comprar.
    """
    bloques = []
    for p in productos:
        nombre = p.get("nombre", "").strip()
        if not nombre:
            continue
        precio = p.get("precio")
        # La API expone disponibilidad como `disponible` (bool) + opcionalmente
        # `lowStockMessage` ("Últimas 2 unidades") para el caso de poco stock.
        # Default True: ante un campo ausente, asumir DISPONIBLE es el error
        # seguro (en el peor caso se recomienda algo agotado, y la regla de
        # generation.py ya prohíbe eso); asumir agotado por default rotulaba
        # TODO el catálogo como sin stock — el bug real que esto corrige.
        disponible = p.get("disponible", True)
        if not disponible:
            disponibilidad = "SIN STOCK"
        elif p.get("lowStockMessage"):
            disponibilidad = f"Stock: {limpiar(p['lowStockMessage'])}"
        else:
            disponibilidad = "Stock: disponible"
        campos = [
            f"[Producto] {limpiar(nombre)}",
            f"Precio: {precio} ARS" if precio is not None else "",
            disponibilidad,
            limpiar(p.get("descripcion", "")),
            _linea_detalles(p.get("detalles")),
        ]
        bloques.append("\n".join(c for c in campos if c))
    return "\n\n".join(bloques)


def url_imagen(ruta: str | None) -> str:
    """
    Resuelve la imagen de un producto a una URL que un navegador pueda cargar.

    La API devuelve rutas RELATIVAS al sitio público de la tienda, no a la API.
    Un `<img src="/images/x.png">` servido desde ESTA API apuntaría a esta API,
    donde esas imágenes no existen — de ahí que haga falta una base explícita.

    Devuelve "" cuando no se puede resolver (sin base o sin ruta): el front trata
    la cadena vacía como "no hay foto" y dibuja la tarjeta igual. Degradar a una
    tarjeta sin imagen es correcto; un `<img>` roto es un error visible.
    """
    if not ruta:
        return ""
    # Ya absoluta (un CDN, por ejemplo): no es nuestra para reescribir.
    if urllib.parse.urlparse(ruta).scheme in ("http", "https"):
        return ruta
    if not config.CATALOG_IMAGE_BASE:
        return ""
    # `safe` incluye '%' a propósito: sin eso, una ruta que YA venía codificada
    # se volvería a codificar y '%20' terminaría como '%2520' (imagen rota).
    base = config.CATALOG_IMAGE_BASE.rstrip("/")
    return f"{base}/{urllib.parse.quote(ruta.lstrip('/'), safe='/%')}"


def mencionados(texto: str, productos: list[dict]) -> list[dict]:
    """
    Productos del catálogo cuyo nombre aparece en la respuesta generada.

    Sirve para que el front pinte tarjetas (foto + precio + link) de lo que el
    bot recomendó. Es un match textual simple, SIN llamadas extra al LLM: el
    modelo ya escribió los nombres, solo hay que reconocerlos.

    `imagenUrl` se expone TAL CUAL vino y la versión resuelta viaja aparte, en
    `imagenAbsoluta`. El campo es aditivo por compatibilidad: hay consumidores
    que ya reciben este payload y le anteponen su propio host a `imagenUrl`;
    reescribirla les daría "https://host/https://host/images/...".
    """
    minuscula = texto.lower()
    encontrados = []
    for p in productos:
        nombre = p.get("nombre", "").strip()
        if nombre and nombre.lower() in minuscula:
            encontrados.append({
                "id": p.get("id"),
                "nombre": nombre,
                "precio": p.get("precio"),
                "imagenUrl": p.get("imagenUrl"),
                "imagenAbsoluta": url_imagen(p.get("imagenUrl")),
                "disponible": p.get("disponible", True),
            })
    return encontrados


# ═══ Consulta determinística del catálogo (la herramienta del router) ═════════
# Hasta acá el catálogo ENTERO viajaba adentro del prompt en cada pregunta, y
# filtrar por stock u ordenar por precio quedaba a cargo de Gemini. Eso es pedirle
# a un modelo de lenguaje que haga aritmética y ordenamiento: la clase de tarea
# donde falla de maneras difíciles de detectar, porque la respuesta SUENA bien.
#
# "El sofá más barato que tenga stock" es exactamente ese caso. Son dos
# operaciones encadenadas —filtrar y después ordenar— y la respuesta correcta NO
# es el primero de la lista ordenada: en este catálogo el más barato de la
# categoría está AGOTADO.
#
# El router invierte los roles. El LLM decide QUÉ preguntar; esta función
# ejecuta. Ordenar 11 productos por precio es un `sorted()`, no una inferencia.

CONSULTA_ORDENES = ("precio_asc", "precio_desc")

# Techo duro de resultados. Es defensa de CUOTA, no un gusto: cada producto que
# se devuelve viaja al prompt de la segunda llamada. Un `limite=9999` inventado
# por el modelo mandaría el catálogo entero al LLM y borraría justamente el
# ahorro de tokens que justifica tener router.
CONSULTA_MAX_ITEMS = 8

# Piso de largo para el filtro de categoría. Sin esto, un "a" suelto matchearía
# por substring contra todas las categorías y el filtro no filtraría nada.
_MIN_LARGO_CATEGORIA = 3


def _sin_acentos(texto: str) -> str:
    """Minúsculas y sin tildes, para comparar lo que el modelo escribió."""
    plano = unicodedata.normalize("NFKD", str(texto or ""))
    return "".join(c for c in plano if not unicodedata.combining(c)).lower().strip()


def categorias(productos: list[dict]) -> list[str]:
    """
    Las categorías que EXISTEN, derivadas del catálogo vivo.

    Se le publican al modelo en la descripción de la herramienta. Sin esa lista
    inventa filtros que no matchean nada y el bot termina diciendo "no tenemos
    sillones" teniendo tres. Se derivan y no se hardcodean porque una lista fija
    queda vieja con el primer producto de una categoría nueva.
    """
    return sorted({p.get("categoria") for p in productos if p.get("categoria")})


def consultar(productos: list[dict], categoria: str | None = None,
              solo_con_stock: bool = False, orden: str | None = None,
              limite: int | None = None) -> list[dict]:
    """
    Filtra y ordena el catálogo. Es lo que ejecuta la app cuando el LLM pide la
    herramienta `consultar_catalogo`.

    Tolerante con lo que manda el modelo —una categoría con otra tilde, un orden
    inventado, un límite absurdo— porque esos argumentos los escribe un LLM y no
    un programa. Pero tolerante NO es permisivo: una categoría que no existe
    devuelve vacío, no todo. Devolver el catálogo entero ante un filtro que no
    matchea sería el peor default posible: el modelo pidió sillones, recibe
    mesas, y nada indica que el filtro no se aplicó.
    """
    items = list(productos)

    if categoria and len(_sin_acentos(categoria)) >= _MIN_LARGO_CATEGORIA:
        buscada = _sin_acentos(categoria)
        # Substring en los DOS sentidos: el modelo escribe tanto "sofá" (singular)
        # como "sofás", y la categoría real es "Sofás". Exigir igualdad exacta
        # devolvería vacío por una `s`, y eso se lee como falta de stock.
        items = [p for p in items
                 if (buscada in _sin_acentos(p.get("categoria"))
                     or _sin_acentos(p.get("categoria")) in buscada)]

    if solo_con_stock:
        # La regla de negocio que antes vivía en el texto del prompt —"nunca
        # ofrezcas como disponible algo agotado"— deja de depender de que el
        # modelo la lea bien y pasa a ser un filtro.
        items = [p for p in items if p.get("disponible") is not False]

    if orden in CONSULTA_ORDENES:
        # Los que no traen precio numérico van al final en los dos órdenes: un
        # precio ausente es desconocido, no barato. La API es externa y un campo
        # faltante no puede tumbar la consulta.
        con_precio = [p for p in items if isinstance(p.get("precio"), (int, float))]
        sin_precio = [p for p in items if not isinstance(p.get("precio"), (int, float))]
        con_precio.sort(key=lambda p: p["precio"], reverse=(orden == "precio_desc"))
        items = con_precio + sin_precio

    # El recorte va DESPUÉS de ordenar. Al revés se quedaría con los N primeros
    # de la lista original y recién ahí los ordenaría entre sí: el "más barato"
    # saldría de una muestra arbitraria.
    tope = CONSULTA_MAX_ITEMS if not limite or limite <= 0 else limite
    return items[:min(tope, CONSULTA_MAX_ITEMS)]
