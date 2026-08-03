"""
run_eval.py — Corre el golden set contra el RAG y reporta las métricas.

Uso:
    .venv/Scripts/python.exe eval/run_eval.py
    .venv/Scripts/python.exe eval/run_eval.py --judge    # + LLM-as-judge

Requisitos:
  - La colección tiene que estar ingestada (scripts/run_ingest.py).
  - GEMINI_API_KEY en el .env.

OJO (costo): hace UNA llamada real a Gemini por pregunta del golden set → consume
cuota gratis. Con --judge son DOS por pregunta (la del RAG + la del juez). Iterá
el golden set en local; corré esto solo cuando quieras medir.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

# Raíz del proyecto en el path para importar `eval` como paquete al correr suelto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import metrics, reporte                   # noqa: E402
from rag import catalog, config, generation, retrieval  # noqa: E402

FIXTURE_CATALOGO = Path(__file__).parent / "catalogo_fixture.json"

# Dónde va el snapshot que muestra la página `/eval`. Vive bajo `api/static/` y no
# al lado del harness por una razón dura: el Dockerfile copia `rag/`, `api/`, el
# modelo y `chroma_db/`, y NADA más. Un snapshot guardado en `eval/` anda perfecto
# en local y devuelve 404 en Cloud Run, con la suite en verde.
REPORTE_DEFAULT = Path(__file__).resolve().parent.parent / "api" / "static" / "eval.json"


def cargar_catalogo_fixture() -> list[dict]:
    """
    Catálogo CONGELADO para la evaluación.

    El catálogo real es estado vivo: los precios cambian y el backend gratuito se
    duerme. Un benchmark atado a eso no mide el RAG, mide si Render está despierto
    hoy — y una respuesta esperada con un precio adentro se rompería sola al
    primer cambio de lista.

    El fixture está deliberadamente RETOCADO respecto del snapshot real: se marcó
    un producto SIN STOCK para poder medir la regla de negocio "nunca ofrezcas
    como disponible algo agotado", que con el catálogo real (todo disponible) no
    se puede ejercitar.
    """
    return json.loads(FIXTURE_CATALOGO.read_text(encoding="utf-8"))


# ─── Rearmado de la respuesta multi-turno ─────────────────────────────────────
# El multi-turno vive en `answer_stream`, que emite eventos SSE en vez de
# devolver un dict. Se rearma acá, en el eval: el código de producción no se
# retuerce para acomodarse a la herramienta que lo mide.


def _texto_de_stream(eventos) -> tuple[str, list[dict]]:
    """Junta los tokens de un stream SSE y devuelve (texto, fuentes)."""
    texto, fuentes = "", []
    for linea in eventos:
        if not linea.startswith("data: "):
            continue
        ev = json.loads(linea[6:])
        if ev.get("type") == "token":
            texto += ev.get("text", "")
        elif ev.get("type") == "sources":
            fuentes = ev.get("sources", [])
    return texto, fuentes


def _responder(pregunta: str, historial: list[dict] | None) -> dict:
    """Una pregunta suelta va por `answer()`; una con historial, por el stream."""
    if historial:
        texto, fuentes = _texto_de_stream(generation.answer_stream(pregunta, historial))
        return {"answer": texto, "sources": fuentes}
    return generation.answer(pregunta)


def _recuperar(pregunta: str, historial: list[dict] | None) -> dict:
    """
    Solo el retrieval, sin LLM. CERO cuota.

    Esto merece una nota, porque cambia cómo se puede trabajar: los embeddings
    corren locales y Chroma también, así que la mitad del sistema —la mitad donde
    vive la mayor parte de los problemas de un RAG— se puede evaluar gratis y sin
    límite diario. Solo la generación le pega a la API.

    Usa la MISMA consulta contextualizada que `answer_stream`, o mediría un camino
    distinto del que corre en producción.
    """
    chunks = retrieval.search(generation._query_para_retrieval(pregunta, historial))
    return {"answer": "", "sources": chunks}


def cargar_golden(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["casos"]


# ─── Supervivencia al rate limit del tier gratis ──────────────────────────────
# El tier gratis permite 15 peticiones por MINUTO. Con --judge el eval hace dos
# llamadas por caso, así que revienta a mitad de corrida y se lleva puestos todos
# los resultados ya calculados. Un 429 acá no es un error: es CONTRAPRESIÓN. La
# respuesta correcta es esperar, no abortar.


def _es_cuota_diaria(e: Exception) -> bool:
    """
    True si es el tope DIARIO (500 peticiones), no el de por minuto.

    La definición vive en `rag.generation` porque es conocimiento sobre el LLM y
    la usan las dos capas: la API la necesita para elegir entre 503 y 500, y el
    eval para saber si vale la pena reintentar. Una sola fuente de verdad.

    Acá importa porque el de por minuto se pasa esperando unos segundos y el
    diario no se recupera hasta el día siguiente: reintentarlo con backoff quema
    más de un minuto para fallar igual, y deja el motivo real enterrado bajo un
    error genérico justo cuando hace falta saber por qué se cortó la corrida.
    """
    return generation.es_cuota_diaria(e)


def _es_transitorio(e: Exception) -> bool:
    """
    True si vale la pena reintentar: no llegamos a medir nada.

    Dos familias, y conviene no confundirlas aunque se traten igual:
      - el proveedor dijo "ahora no" — 429 de cuota, 503 por saturación, timeout;
      - **la petición nunca salió de acá** — la resolución DNS falló.

    Ninguna es un defecto del RAG, así que ninguna mide lo que el benchmark
    quiere medir, y las dos se arreglan volviendo a intentar.

    **Los fallos de red se detectan por TIPO; el texto es solo para el proveedor.**
    Esa división no es estética, la impuso la realidad en dos pasos:

    1. `[Errno 11001] getaddrinfo failed` tumbó dos corridas (casos 25 y 14). Su
       texto no contiene "429", ni "503", ni "timeout", ni siquiera "connection".
    2. Se agregaron esos substrings, y a la corrida siguiente la cortó
       `[WinError 10054] Se ha forzado la interrupción de una conexión existente`.
       **Windows traduce los errores del sistema al idioma del SO**: la lista
       buscaba "connection" y el texto decía "conexión".

    Clasificar fallos de red por texto en inglés falla en cualquier máquina que no
    esté en inglés, y falla en silencio. El tipo no se traduce: `OSError` cubre
    `ConnectionError`, `ConnectionResetError`, `socket.gaierror` y `TimeoutError`
    en todas las plataformas y todos los idiomas.

    Se recorre además la cadena de causas porque el SDK envuelve la excepción de
    red en una suya, y ahí el `OSError` original queda escondido en `__cause__`.

    Qué se juega: una corrida cortada no se ve como un error, se ve como una
    corrida corta — y reporta métricas sobre una muestra parcial con exactamente
    el mismo formato que una completa. La segunda de esas corridas informó
    `juez_puntaje: 1.0` sobre 13 de 35 casos.
    """
    if _es_cuota_diaria(e):
        return False

    # Por TIPO: red. Recorre `__cause__`/`__context__` porque el SDK envuelve.
    vista, actual = set(), e
    while actual is not None and id(actual) not in vista:
        vista.add(id(actual))
        if isinstance(actual, (OSError, TimeoutError)):
            return True
        actual = actual.__cause__ or actual.__context__

    # Por TEXTO: solo lo que el proveedor manda COMO texto en el mensaje.
    texto = str(e).lower()
    return any(s in texto for s in
               ("429", "resource_exhausted", "503", "unavailable", "overloaded",
                "timed out", "timeout", "connection"))


def _reintentar(fn, intentos: int = 6, dormir=time.sleep):
    """
    Ejecuta `fn` reintentando solo ante fallas TRANSITORIAS, con espera creciente.

    El backoff no es adorno: si la cuota está saturada, insistir cada un segundo
    la satura más. Un error real (una API key inválida, por ejemplo) no se arregla
    esperando, así que se propaga en el primer intento.

    `dormir` es inyectable para poder testear la lógica sin esperar de verdad.
    """
    for intento in range(intentos):
        try:
            return fn()
        except Exception as e:
            if not _es_transitorio(e) or intento == intentos - 1:
                raise
            dormir(5 * (intento + 1))


def calibrar_umbral(casos: list[dict]) -> None:
    """
    Mide dónde cae `RETRIEVAL_MIN_SIMILARITY` frente al golden set. CERO cuota.

    El umbral decide si el bot se niega a responder, y su valor venía de la
    intuición: el comentario en `config.py` decía "es EMPÍRICO, se calibra con el
    golden set" y nunca se había calibrado. Esto lo mide: para cada pregunta,
    cuánto puntúa su MEJOR chunk, separando las que están dentro del alcance de
    las que no.

    Si los dos grupos se solapan, no hay umbral que sirva — y eso no es un
    fracaso de la calibración, es el dato más útil que puede dar: dice que la
    defensa contra las alucinaciones tiene que estar en otro lado (el grounding
    del prompt), no acá.
    """
    dentro, fuera = [], []
    for caso in casos:
        if caso.get("origen") == "catalogo":
            continue                    # su respuesta no sale de los documentos
        query = generation._query_para_retrieval(caso["pregunta"], caso.get("historial"))
        mejor = max(c["similitud"] for c in retrieval.search(query))
        destino = fuera if caso.get("origen") == "ninguno" else dentro
        destino.append((mejor, caso["pregunta"]))

    dentro.sort()
    fuera.sort()
    print(f"\n== CALIBRACIÓN DEL UMBRAL (actual: {config.RETRIEVAL_MIN_SIMILARITY}) ==\n")
    print(f"EN ALCANCE ({len(dentro)}) — las 3 más flojas, que son las que un")
    print("umbral alto cortaría por error:")
    for s, p in dentro[:3]:
        print(f"   {s:.3f}  {p[:60]}")
    print(f"   (mejor del grupo: {dentro[-1][0]:.3f})\n")
    print(f"FUERA DE ALCANCE ({len(fuera)}) — deberían cortarse:")
    for s, p in fuera:
        marca = "PASA EL FILTRO" if s >= config.RETRIEVAL_MIN_SIMILARITY else "cortada"
        print(f"   {s:.3f}  [{marca}]  {p[:52]}")

    peor_dentro, mejor_fuera = dentro[0][0], fuera[-1][0]
    print(f"\n  mínimo en alcance : {peor_dentro:.3f}")
    print(f"  máximo fuera      : {mejor_fuera:.3f}")
    if peor_dentro > mejor_fuera:
        sugerido = (peor_dentro + mejor_fuera) / 2
        print(f"  SEPARABLES → umbral sugerido: {sugerido:.3f} "
              f"(margen {(peor_dentro - mejor_fuera) / 2:.3f})")
    else:
        print(f"  SE SOLAPAN por {mejor_fuera - peor_dentro:.3f} → ningún umbral "
              f"separa los dos grupos.")
        print("  El umbral es un filtro barato, NO la defensa contra alucinaciones:")
        print("  eso lo sostiene el grounding del prompt.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa el RAG contra el golden set.")
    parser.add_argument(
        "--judge", action="store_true",
        help="Además del coseno, juzga cada respuesta con un LLM (duplica la cuota).",
    )
    parser.add_argument(
        "--pausa", type=float, default=9.0,
        help="Segundos entre casos. El tier gratis permite 15 peticiones por MINUTO "
             "y --judge gasta 2 por caso: con 9s se entra cómodo. Poné 0 si tenés "
             "una cuota más alta.",
    )
    parser.add_argument(
        "--repeticiones", type=int, default=1,
        help="Cuántas veces correr el golden set entero. Con más de 1 se reporta "
             "la DISPERSIÓN entre pasadas: dos corridas idénticas de este eval "
             "difieren (la inferencia de un LLM no es determinista), así que sin "
             "el rango no se sabe qué diferencia es mejora y cuál es ruido. "
             "OJO: multiplica la cuota, y el tier gratis son 500 peticiones/día.",
    )
    parser.add_argument(
        "--solo-retrieval", action="store_true", dest="solo_retrieval",
        help="Evalúa SOLO la recuperación, sin llamar al LLM. CERO cuota y "
             "segundos en vez de minutos: los embeddings y Chroma corren locales. "
             "Sirve para iterar chunking, umbral, MMR o el hybrid todas las veces "
             "que haga falta, incluso con la cuota diaria agotada.",
    )
    parser.add_argument(
        "--reporte", nargs="?", const=str(REPORTE_DEFAULT), default=None,
        metavar="RUTA",
        help="Publica las métricas de esta corrida como JSON (por defecto "
             f"{REPORTE_DEFAULT.name} bajo api/static/, que es lo que muestra la "
             "página /eval). MERGEA: una corrida --solo-retrieval actualiza sus "
             "métricas sin borrar las del último juez, que cuestan cuota.",
    )
    parser.add_argument(
        "--calibrar-umbral", action="store_true", dest="calibrar_umbral",
        help="Mide dónde cae RETRIEVAL_MIN_SIMILARITY frente al golden set y "
             "sugiere un valor (o avisa si los grupos se solapan). Cero cuota.",
    )
    args = parser.parse_args()
    if args.solo_retrieval and args.judge:
        parser.error("--solo-retrieval no genera respuestas: no hay nada que juzgar.")

    if args.calibrar_umbral:
        calibrar_umbral(cargar_golden(Path(__file__).parent / "golden_set.yaml"))
        return

    casos = cargar_golden(Path(__file__).parent / "golden_set.yaml")
    modelo = retrieval._modelo()   # el MISMO modelo de embeddings del pipeline

    # Catálogo congelado para TODA la corrida. Dos motivos: (1) reproducibilidad
    # —una respuesta esperada con un precio adentro no puede depender de la lista
    # de precios de hoy—, y (2) fidelidad con producción, donde el catálogo SÍ
    # está configurado: sin él, las preguntas fuera de alcance cortan por umbral
    # antes de llegar al LLM y se estaría midiendo un camino que en prod no ocurre.
    productos = cargar_catalogo_fixture()
    catalog.fetch = lambda *a, **kw: productos
    generation._cache_respuestas.clear()
    print(f"Catálogo congelado: {len(productos)} productos "
          f"({sum(1 for p in productos if p.get('disponible') is False)} sin stock).")

    pasadas = []
    for numero in range(1, args.repeticiones + 1):
        if args.repeticiones > 1:
            print(f"\n─────────── pasada {numero}/{args.repeticiones} ───────────")
        # CRÍTICO entre pasadas: sin limpiar el cache, la segunda devuelve las
        # respuestas guardadas de la primera, sale idéntica y mide una varianza
        # de cero que es puro artefacto. Justo lo contrario de lo que se busca.
        generation._cache_respuestas.clear()
        pasadas.append(_correr_pasada(casos, modelo, args))

    _reportar(casos, pasadas, args)
    publicar_reporte(casos, pasadas, args)


def _comando(args) -> str:
    """
    Reconstruye la línea que produjo esta medición, para guardarla al lado.

    La fecha dice cuándo se midió; el comando dice QUÉ se midió, y no es un
    detalle: `--solo-retrieval`, `--judge` y `--repeticiones 2` son tres
    mediciones distintas que producen bloques con la misma pinta. Sin esta línea,
    un número publicado no se puede reproducir ni discutir.
    """
    partes = ["python eval/run_eval.py"]
    if args.judge:
        partes.append("--judge")
    if args.solo_retrieval:
        partes.append("--solo-retrieval")
    if args.repeticiones > 1:
        partes.append(f"--repeticiones {args.repeticiones}")
    return " ".join(partes)


def publicar_reporte(casos: list[dict], pasadas: list[dict], args) -> Path | None:
    """
    Deja las métricas de esta corrida en un JSON, si se pidió con `--reporte`.

    Es OPT-IN a propósito. El eval se corre todo el tiempo mientras se itera
    chunking o umbral, y esas métricas son de una versión que todavía no existe:
    publicar por defecto dejaría la página anunciando el último experimento local.
    """
    if not args.reporte:
        return None

    destino = Path(args.reporte)
    datos = reporte.construir(casos, pasadas, comando=_comando(args),
                              solo_retrieval=args.solo_retrieval,
                              con_juez=args.judge)
    reporte.publicar(destino, datos)

    evaluados = pasadas[-1]["evaluados"]
    if evaluados < len(casos):
        # Se publica igual y se avisa fuerte. El archivo guarda los dos números y
        # la página los muestra juntos, así que el dato no miente — pero quien
        # corrió esto tiene que saber que acaba de publicar una muestra parcial.
        print(f"\n  OJO: se publicó una corrida PARCIAL ({evaluados}/{len(casos)} "
              f"casos). La página lo va a mostrar como tal.")
    print(f"\n  reporte publicado en {destino}")
    return destino


def _correr_pasada(casos: list[dict], modelo, args) -> dict:
    """Una pasada completa sobre el golden set. Devuelve las métricas crudas."""
    hits: list[bool | None] = []
    hits_seccion: list[bool | None] = []
    hits_dato: list[bool | None] = []
    sims: list[float] = []
    puntajes: list[float] = []
    # Los VEREDICTOS, no solo sus puntajes: la volatilidad se cuenta comparando
    # el veredicto de cada caso entre pasadas, y un promedio no se puede
    # descomponer de vuelta en los casos que lo formaron.
    veredictos: list[str] = []
    etiquetas: list[str] = []

    print(f"Evaluando {len(casos)} casos{' (con juez LLM)' if args.judge else ''}...\n")
    evaluados = 0
    try:
        for caso in casos:
            pregunta = caso["pregunta"]
            # `origen` dice de dónde tiene que salir la respuesta. Sin este campo
            # no se puede distinguir un caso de CATÁLOGO (que no tiene documento
            # esperado, y está bien que no lo tenga) de un caso NEGATIVO (que
            # tampoco lo tiene, pero además debe negarse a responder).
            origen = caso.get("origen", "documentos")
            de_documentos = origen == "documentos"
            fuente_esperada = caso.get("fuente_esperada") if de_documentos else None
            requeridas = caso.get("fuentes_requeridas") if de_documentos else None
            historial = caso.get("historial")
            dificultad = caso.get("dificultad", "facil")
            esperada = caso["respuesta_esperada"]

            if args.solo_retrieval:
                r = _recuperar(pregunta, historial)
            else:
                r = _reintentar(lambda: _responder(pregunta, historial))
            fuentes = [s["fuente"] for s in r["sources"]]
            secciones = [s.get("seccion", "") for s in r["sources"]]

            hit = metrics.retrieval_hit(fuentes, fuente_esperada, requeridas)
            hit_sec = metrics.seccion_hit(secciones, caso.get("seccion_esperada"))
            # El nivel que a las otras dos se les escapa: archivo y sección
            # pueden estar los dos bien y el HECHO pedido no haber llegado.
            hit_dato = metrics.dato_hit([s.get("texto", "") for s in r["sources"]],
                                        caso.get("dato_esperado"))
            # Sin generación no hay respuesta que comparar: la similitud no aplica.
            sim = 0.0 if args.solo_retrieval else metrics.cosine_similarity(
                modelo.encode(r["answer"]), modelo.encode(esperada))
            hits.append(hit)
            hits_seccion.append(hit_sec)
            hits_dato.append(hit_dato)
            sims.append(sim)
            etiquetas.append(dificultad)

            marca = "n/a " if hit is None else ("HIT " if hit else "MISS")
            if hit_sec is False:
                marca = "SEC!"        # archivo bien, sección mal: el fallo que se esconde
            if hit_dato is False:
                marca = "DATO"        # archivo y sección bien, el HECHO no llegó
            if historial:
                tipo = "[mt] "                       # multi-turno
            elif origen == "catalogo":
                tipo = "[cat]"
            elif origen == "ninguno":
                tipo = "[neg]"
            elif requeridas:
                tipo = "[sin]"                       # síntesis: exige TODAS
            else:
                tipo = "[dif]" if dificultad == "dificil" else "     "
            linea = f"[{marca}]{tipo}" + ("" if args.solo_retrieval else f" sim={sim:.2f}")
            if args.solo_retrieval:
                # Con qué secciones se quedó: es lo que se está evaluando.
                vistas = [s for s in dict.fromkeys(secciones) if s]
                linea += "  " + (" | ".join(vistas[:3]) if vistas else "(sin sección)")

            if args.judge and not args.solo_retrieval:
                from eval import judge          # import perezoso: solo si se pide
                v = _reintentar(lambda: judge.evaluar(pregunta, esperada, r["answer"]))
                puntajes.append(v["puntaje"])
                veredictos.append(v["veredicto"])
                linea += f"  juez={v['veredicto']:<11}"

            print(f"{linea}  {pregunta}", flush=True)
            if args.judge and not args.solo_retrieval and v["veredicto"] != "CORRECTA":
                print(f"           ↳ {v['motivo']}", flush=True)

            evaluados += 1
            # Sin llamadas a la API no hay rate limit que respetar: no se espera.
            if args.pausa and not args.solo_retrieval and evaluados < len(casos):
                time.sleep(args.pausa)
    except KeyboardInterrupt:
        print("\n[interrumpido]")
    except Exception as e:
        # Se reporta lo medido hasta acá en vez de perderlo. Una corrida parcial
        # con 8 casos dice mucho más que un stacktrace con cero.
        if _es_cuota_diaria(e):
            print(f"\n[CUOTA DIARIA AGOTADA] Se cortó en el caso {evaluados + 1}. "
                  f"El tier gratis permite 500 peticiones por día y con --judge "
                  f"cada caso gasta 2, o sea ~{len(casos) * 2} por corrida "
                  f"(~{500 // max(len(casos) * 2, 1)} corridas diarias). "
                  f"Se repone mañana; hasta entonces, correr sin --judge.")
        else:
            print(f"\n[ERROR] La corrida se cortó en el caso {evaluados + 1}: {e}")

    return {"hits": hits, "hits_seccion": hits_seccion, "hits_dato": hits_dato,
            "sims": sims, "puntajes": puntajes, "veredictos": veredictos,
            "etiquetas": etiquetas, "evaluados": evaluados}


def _reportar(casos: list[dict], pasadas: list[dict], args) -> None:
    """Resumen de la última pasada y, si hubo varias, la dispersión entre ellas."""
    ultima = pasadas[-1]
    hits, hits_seccion = ultima["hits"], ultima["hits_seccion"]
    sims, puntajes, etiquetas = ultima["sims"], ultima["puntajes"], ultima["etiquetas"]

    if not sims:
        sys.exit("No se evaluó ningún caso; no hay nada que resumir.")

    print(f"\n== RESUMEN ({ultima['evaluados']}/{len(casos)} casos) ==")
    resumen = metrics.resumen(hits, sims)
    # Los `None` son casos que el juez no llegó a dictaminar (`judge.ILEGIBLE`).
    # Fuera del promedio: contarlos como 0.0 mete un fallo del instrumento adentro
    # de la nota del sistema. Se informan aparte, que es lo que los hace útiles.
    dictaminados = [p for p in puntajes if p is not None]
    if args.judge and dictaminados:
        resumen["juez_puntaje_promedio"] = round(
            sum(dictaminados) / len(dictaminados), 3)
        resumen["juez_correctas"] = f"{dictaminados.count(1.0)}/{len(dictaminados)}"
    for clave, valor in resumen.items():
        print(f"  {clave}: {valor}")
    if args.judge and len(dictaminados) < len(puntajes):
        print(f"  juez_no_evaluados: {len(puntajes) - len(dictaminados)} "
              f"(el juez no devolvió un veredicto legible; NO cuentan como fallo "
              f"del RAG)")

    # Señal fina, opt-in: solo los casos que declaran `seccion_esperada`. Mide lo
    # que el hit de archivo esconde — traer el documento correcto y la sección
    # equivocada da HIT y responde mal igual.
    con_seccion = [h for h in hits_seccion if h is not None]
    if con_seccion:
        print(f"  seccion_hit_rate: {round(metrics.hit_rate(hits_seccion), 3)} "
              f"(sobre {len(con_seccion)} casos que la declaran)")

    # El nivel más fino y el único que no se puede fingir: ¿llegó el HECHO?
    # Se reporta junto a los otros dos hit rates a propósito. Un caso real tuvo
    # archivo OK, sección OK y dato ausente; con las dos primeras métricas solas,
    # el tablero decía verde sobre un retrieval que había fallado.
    hits_dato = ultima.get("hits_dato", [])
    con_dato = [h for h in hits_dato if h is not None]
    if con_dato:
        print(f"  dato_hit_rate: {round(metrics.hit_rate(hits_dato), 3)} "
              f"(sobre {len(con_dato)} casos que declaran el dato)")

    # Desglose por dificultad: los fáciles son test de REGRESIÓN (si bajan, algo
    # se rompió); los difíciles son la BRÚJULA (ahí está lo que falta mejorar).
    # Mezclados en un promedio único, ninguno de los dos se puede leer.
    por_dificultad = metrics.desglose(etiquetas, hits, sims)
    if len(por_dificultad) > 1:
        print("\n  por dificultad:")
        for etiqueta in sorted(por_dificultad):
            d = por_dificultad[etiqueta]
            print(f"    {etiqueta:8s} n={d['n']:<3} "
                  f"hit_rate={d['retrieval_hit_rate']:<6} "
                  f"sim={d['answer_similarity_promedio']}")

    # Nota metodológica: los casos [neg] miden que el bot SE NIEGUE a responder.
    # Salen como `n/a` en la columna del retrieval y quedan FUERA del hit rate:
    # el retrieval siempre devuelve K chunks (el umbral se aplica después, en la
    # generación), así que un negativo no puede acertarlo nunca. Lo que se mira
    # en esos casos es el juez o el coseno.
    # Dispersión entre pasadas: lo único honesto cuando el instrumento tiembla.
    # Una diferencia MENOR que el rango observado no es una mejora: es ruido.
    if len(pasadas) > 1:
        completas = [p for p in pasadas if p["sims"]]
        print(f"\n  dispersión entre {len(completas)} pasadas:")
        d_sim = metrics.dispersion(
            [sum(p["sims"]) / len(p["sims"]) for p in completas])
        print(f"    similitud     promedio={d_sim['promedio']} "
              f"min={d_sim['min']} max={d_sim['max']} RANGO={d_sim['rango']}")
        if args.judge:
            # Mismo filtro que arriba: los casos sin veredicto legible no entran
            # al promedio de ninguna pasada.
            por_pasada = [[x for x in p["puntajes"] if x is not None]
                          for p in completas]
            d_juez = metrics.dispersion(
                [sum(p) / len(p) for p in por_pasada if p])
            print(f"    juez          promedio={d_juez['promedio']} "
                  f"min={d_juez['min']} max={d_juez['max']} RANGO={d_juez['rango']}")
        print("    → una diferencia MENOR que el rango no es una mejora: es ruido.")

        # VOLATILIDAD, pegada al rango a propósito: los dos números miden la
        # estabilidad del instrumento y leer uno sin el otro engaña. El rango es
        # del PROMEDIO, y dos flips en direcciones opuestas se cancelan ahí
        # adentro sin dejar rastro. Pasó en este proyecto: rango del juez 0.05,
        # que se lee sólido, con 3 de 30 casos cambiando de veredicto.
        if args.judge:
            vol = metrics.volatilidad([p["veredictos"] for p in pasadas])
            if vol["aplica"]:
                print(f"\n  volatilidad del juez: {vol['inestables']}/{vol['n_casos']} "
                      f"casos cambiaron de veredicto (tasa={vol['tasa']})")
                if vol["inestables"]:
                    for i in vol["indices"]:
                        print(f"    · {casos[i]['pregunta'][:68]}")
                    print("    → el promedio puede no moverse aunque estos casos "
                          "flipeen: se cancelan entre sí.")

    print("\n  marcas: [cat] catálogo · [mt] multi-turno · [sin] síntesis (exige todas"
          " las fuentes)\n          [dif] difícil · [neg] fuera de alcance")
    print("  SEC! = archivo correcto, sección equivocada · DATO = archivo y sección")
    print("  correctos pero el HECHO pedido no llegó al contexto (el fallo más tapado).")
    print("  los casos [neg] y [cat] salen n/a en retrieval y no entran al hit rate:")
    print("  su respuesta no sale de los documentos. Ahí vale el juez, no la recuperación.")


if __name__ == "__main__":
    main()
