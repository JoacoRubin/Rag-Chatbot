"""
router.py — El LLM decide QUÉ consultar; la aplicación ejecuta.

El problema, medido sobre este corpus. El catálogo formateado son 4.378
caracteres (~1.094 tokens) y ocupaba el **69% del prompt**. Pero solo el **14%
de las preguntas** del golden set son sobre productos: a alguien que pregunta
"¿qué garantía tiene la tapicería?" se le mandaba igual la lista entera de
precios y stock. Todos los días, en cada pregunta, contra una cuota gratis.

Y había un problema peor que el costo. Con el catálogo adentro del prompt,
filtrar por stock y ordenar por precio quedaban a cargo de Gemini — aritmética y
ordenamiento, la clase de tarea donde un modelo de lenguaje falla de maneras
difíciles de detectar porque la respuesta SUENA bien. "El sofá más barato que
tenga stock" son dos operaciones encadenadas, y en este catálogo la respuesta
correcta NO es el más barato de la categoría: ese está agotado.

Cómo lo resuelve. El catálogo sale del prompt y se declara como HERRAMIENTA. El
modelo la pide solo cuando la pregunta la necesita, la app ejecuta la consulta
determinística (`catalog.consultar`) y recién ahí viajan los productos —ya
filtrados y recortados— a la segunda llamada.

EL INTERCAMBIO, MEDIDO — y no es el que se había estimado.

La estimación previa (regla de tres sobre caracteres÷4) prometía tokens -62% y
peticiones +14%. La corrida real sobre el golden set completo, leyendo
`usage_metadata` en vez de estimar, dio otra cosa:

                        baseline      router      cambio
    tokens de entrada    104.842      87.221        -17%
    llamadas al LLM           41          49        +20%
    tokens por pregunta    2.557       2.127        -17%
    similitud (difícil)    0.800       0.783      ~igual

Por qué el ahorro es la mitad de lo estimado: la declaración de la herramienta
paga tokens en TODAS las llamadas, y cuando el modelo la usa, la segunda llamada
reenvía la conversación entera (prompt + function_call + function_response). Una
pregunta ruteada cuesta cerca del doble de la base, no un poco más.

**Y el saldo es NEGATIVO en el recurso que escasea.** El cuello de botella del
tier gratis son las PETICIONES (500/día), no los tokens: +20% de llamadas baja la
capacidad diaria de ~500 preguntas a ~417. Cambiar 17% de un recurso sobrante por
20% del recurso escaso no es una mejora.

Se agregó al golden set el caso que debía discriminar —"¿cuál es el sofá más
barato que pueda comprar hoy mismo?", donde el más barato de la categoría está
AGOTADO— y se corrió por las dos rutas. **Las dos aciertan.** El ruteo funcionó
de manual (`{solo_con_stock: True, categoria: 'Sofás', orden: 'precio_asc'}`),
pero el camino de siempre también llega al producto correcto:

    sin router  2.428 tokens · 1 llamada · acierta
    con router  3.067 tokens · 2 llamadas · acierta   (+26% tokens)

La diferencia REAL está en la redacción, y ninguna métrica del golden set la ve.
Sin router: "El dato puntual sobre el sofá más barato no figura en las fuentes.
Del catálogo, el único sofá disponible es el Sillón Copacabana a $320.000" —
titubea, afirma algo falso (sí figura) y recién después acierta. Con router: "El
sofá más barato que podés comprar hoy mismo es el Sillón Copacabana, $320.000,
disponible en stock."

Por eso `ROUTER_ENABLED` sigue en **false** por default. Está implementado,
testeado y medido; lo que NO está es la evidencia de que convenga. Con este
corpus —29 chunks, 11 productos— el catálogo entra cómodo en el prompt y el
modelo lo maneja bien. El router se paga a partir de un catálogo grande, donde
meterlo entero deje de ser viable: ahí el ahorro crece y el filtrado
determinístico empieza a ser la única forma correcta de ordenar. Hoy no es el
caso, y adoptarlo "porque es la arquitectura correcta" sería exactamente el tipo
de decisión sin número que este proyecto evita.

Lo que este módulo NO hace: llamar al LLM. Acá viven la declaración y el
despachador, que son puros y se testean sin cuota. El loop de dos llamadas vive
en `generation.py`, donde ya está el cliente.
"""
from google.genai import types

from . import catalog

# El nombre viaja al modelo en la declaración y vuelve adentro del `function_call`.
# Una sola constante para los dos lados: si se escribieran por separado y se
# desincronizaran, el modelo pediría una herramienta que la app no sabe ejecutar
# y el fallo aparecería recién en producción.
HERRAMIENTA_CATALOGO = "consultar_catalogo"

# Qué campos de cada producto vuelven al modelo. Es una lista blanca corta y a
# propósito: lo que se devuelve viaja al prompt de la SEGUNDA llamada, así que
# mandar el producto entero —con `detalles`, `imagenUrl`, `createdAt`— devolvería
# por la ventana los tokens que el router vino a ahorrar.
CAMPOS_QUE_VIAJAN = frozenset({"nombre", "categoria", "precio", "disponible"})


def declaracion(productos: list[dict]) -> types.Tool | None:
    """
    La herramienta que se le ofrece al modelo, o None si no hay catálogo.

    Devuelve None con el catálogo vacío —apagado por config o caído— porque
    declarar una herramienta que no puede responder nada es peor que no tenerla:
    el modelo la pediría, la consulta volvería vacía y se habrían gastado dos
    llamadas para terminar respondiendo solo con los documentos. Sin la
    declaración contesta directo, que es lo correcto en ese estado.
    """
    if not productos:
        return None

    disponibles = ", ".join(catalog.categorias(productos))
    return types.Tool(function_declarations=[types.FunctionDeclaration(
        name=HERRAMIENTA_CATALOGO,
        description=(
            "Consulta el catálogo de productos de la tienda (precios y stock EN "
            "VIVO). Usala SIEMPRE que la pregunta sea sobre productos, precios, "
            "disponibilidad o comparaciones entre muebles. NO la uses para "
            "preguntas sobre políticas de envío, garantía, pagos o devoluciones: "
            "eso ya está en los documentos del contexto.\n"
            f"Categorías disponibles: {disponibles}."
        ),
        # `parameters_json_schema` y no un tipo suelto: el enum de `orden` es lo
        # que evita que el modelo invente "mas_barato" o "ascendente", valores
        # que `consultar` ignoraría en silencio devolviendo una lista sin ordenar
        # sin que nada avise.
        parameters_json_schema={
            "type": "object",
            "properties": {
                "categoria": {
                    "type": "string",
                    "description": f"Filtrar por categoría. Una de: {disponibles}.",
                },
                "solo_con_stock": {
                    "type": "boolean",
                    "description": "Si es true, excluye los productos agotados. "
                                   "Usalo cuando la persona pida algo disponible "
                                   "o para comprar ahora.",
                },
                "orden": {
                    "type": "string",
                    "enum": list(catalog.CONSULTA_ORDENES),
                    "description": "precio_asc para el más barato primero, "
                                   "precio_desc para el más caro primero.",
                },
                "limite": {
                    "type": "integer",
                    "description": f"Cuántos productos devolver "
                                   f"(máximo {catalog.CONSULTA_MAX_ITEMS}).",
                },
            },
            "required": [],
        },
    )])


def ejecutar(nombre: str, argumentos: dict | None,
             productos: list[dict]) -> dict:
    """
    Ejecuta lo que el modelo pidió y devuelve el resultado listo para mandárselo.

    Tolera lo que un LLM manda de verdad: un nombre de función alucinado, campos
    que nadie declaró, argumentos ausentes. Nada de eso puede tumbar la request —
    se devuelve un error que el modelo puede leer y sortear, que es exactamente
    para lo que sirve el segundo turno.
    """
    if nombre != HERRAMIENTA_CATALOGO:
        return {"error": f"La herramienta '{nombre}' no existe. "
                         f"La única disponible es '{HERRAMIENTA_CATALOGO}'."}

    args = dict(argumentos or {})
    # Solo los parámetros declarados. Un LLM manda campos de más ("color",
    # "urgente") y pasárselos a `consultar` reventaría con TypeError adentro de
    # la request, que es el peor lugar posible para un error de tipos.
    encontrados = catalog.consultar(
        productos,
        categoria=args.get("categoria"),
        solo_con_stock=bool(args.get("solo_con_stock", False)),
        orden=args.get("orden"),
        limite=args.get("limite"),
    )

    return {
        # El `n` va explícito: una lista vacía sin contexto se puede leer como
        # "falló la herramienta", y un `n: 0` dice "se consultó y no hay".
        "n": len(encontrados),
        "productos": [{k: v for k, v in p.items() if k in CAMPOS_QUE_VIAJAN}
                      for p in encontrados],
    }
