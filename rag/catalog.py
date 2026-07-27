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
import time
import urllib.error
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


def _linea_detalles(detalles) -> str:
    """Aplana el dict de `detalles` (medidas, materiales...) en una sola línea."""
    if not isinstance(detalles, dict):
        return ""
    return " | ".join(f"{k}: {v}" for k, v in detalles.items() if v)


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
            disponibilidad = f"Stock: {p['lowStockMessage']}"
        else:
            disponibilidad = "Stock: disponible"
        campos = [
            f"[Producto] {nombre}",
            f"Precio: {precio} ARS" if precio is not None else "",
            disponibilidad,
            p.get("descripcion", "").strip(),
            _linea_detalles(p.get("detalles")),
        ]
        bloques.append("\n".join(c for c in campos if c))
    return "\n\n".join(bloques)


def mencionados(texto: str, productos: list[dict]) -> list[dict]:
    """
    Productos del catálogo cuyo nombre aparece en la respuesta generada.

    Sirve para que el front pinte tarjetas (foto + precio + link) de lo que el
    bot recomendó. Es un match textual simple, SIN llamadas extra al LLM: el
    modelo ya escribió los nombres, solo hay que reconocerlos.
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
                "disponible": p.get("disponible", True),
            })
    return encontrados
