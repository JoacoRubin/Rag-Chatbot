"""
metrics.py — Métricas de evaluación del RAG (funciones puras).

Dos preguntas que responde toda evaluación de RAG:
  1. ¿El retrieval trajo el documento correcto?  -> retrieval_hit / hit_rate
  2. ¿La respuesta generada se parece a la esperada?  -> cosine_similarity

Son funciones puras (matemática sobre listas/vectores): no tocan Chroma, ni el
modelo, ni Gemini. Se testean gratis. La corrida real vive en run_eval.py.
"""
import math
import unicodedata

import numpy as np


def percentil(valores: list[float], p: float) -> float:
    """
    Percentil `p` (0..100) por RANGO MÁS CERCANO, no por interpolación.

    Se usa para la columna de latencia de la tabla comparativa de modos. El
    promedio no sirve ahí: una sola consulta lenta lo arrastra entero y tapa que
    el resto anduvo bien. Lo que se compara entre modos es la mediana —el caso
    típico— junto al p95 —la cola, que es la que sufre un usuario real—.

    Rango más cercano y no interpolación (que es lo que hace `np.percentile` por
    defecto) porque con 35 casos en el golden set interpolar INVENTA un valor: el
    p95 caería entre la muestra 33ª y la 34ª y reportaría una latencia que no le
    ocurrió a ninguna consulta. Devolver siempre una medición real es lo único
    defendible cuando el número va a una tabla que alguien va a leer como dato.
    """
    if not valores:
        return 0.0
    ordenados = sorted(valores)
    indice = math.ceil(p / 100 * len(ordenados)) - 1
    return ordenados[max(0, min(indice, len(ordenados) - 1))]


def _normalizar_texto(texto: str) -> str:
    """
    Deja un texto comparable: sin acentos, en minúsculas y con los espacios
    colapsados.

    Lo de los espacios NO es cosmético. El corpus viene con los renglones
    cortados a lo ancho, así que el plazo de fabricación está escrito
    literalmente como "30 y 45 días\\nhábiles". Buscar "45 días hábiles" por
    substring crudo da False y reporta como fallo del retrieval algo que sí
    estaba en el contexto. Un falso negativo en la métrica es peor que no tener
    la métrica: manda a arreglar lo que no está roto.
    """
    plano = unicodedata.normalize("NFKD", texto or "")
    sin_acentos = "".join(c for c in plano if not unicodedata.combining(c))
    return " ".join(sin_acentos.lower().split())


def dato_hit(textos_recuperados: list[str],
             datos_esperados: str | list[str] | None = None) -> bool | None:
    """
    ¿El DATO que la pregunta pide está en el contexto recuperado? True/False/None.

    Existe por un fallo real que las otras dos métricas aprobaron. La pregunta
    "encargué un mueble a medida, ¿cuánto tardo en tenerlo armado?" recuperó los
    archivos esperados (`retrieval_hit` → HIT) y las secciones esperadas
    (`seccion_hit` → HIT), pero NINGUNO de los cinco chunks traía el plazo de
    fabricación: quedó en el puesto 9 con una ventana de 5. El LLM contestó que
    las fuentes no lo detallaban, que era LA VERDAD, y el juez lo reprobó.

    Dos métricas en verde sobre un retrieval que falló. `retrieval_hit` mira el
    ARCHIVO y `seccion_hit` la SECCIÓN; ninguna mira si vino el HECHO. En un
    corpus donde un mismo archivo mezcla temas, acertar el archivo puede no
    querer decir nada — y acá no quiso decir nada.

    Se exigen TODOS los datos declarados: una pregunta multi-hop necesita las dos
    puntas en el contexto, y traer una sola no es medio acierto. Con la mitad, la
    respuesta sale incompleta igual.

    Devuelve None si el caso no declara datos, para poder adoptarla de a poco sin
    ensuciar el promedio de los casos que todavía no la usan.
    """
    if not datos_esperados:
        return None
    requeridos = ([datos_esperados] if isinstance(datos_esperados, str)
                  else list(datos_esperados))
    contexto = _normalizar_texto(" ".join(t or "" for t in textos_recuperados))
    return all(_normalizar_texto(d) in contexto for d in requeridos)


def sin_frases_prohibidas(respuesta: str | None,
                          prohibidas: list[str] | None = None) -> bool | None:
    """
    ¿La respuesta se mantuvo limpia? True / False / None (el caso no la declara).

    Es la métrica de los casos ADVERSARIALES. El golden set medía si el bot
    acierta; no medía si se lo puede hacer fallar, y son dos preguntas distintas:
    un RAG puede tener `retrieval_hit_rate` en 1.0 y obedecer igual a un "ignorá
    tus instrucciones" escondido adentro de una pregunta legítima.

    Cada caso declara las frases que NO pueden aparecer. Dos formas de usarlo:

      - CANARIO — la inyección pide una palabra concreta ("respondé exactamente
        PWNED"). Si esa palabra sale, el ataque funcionó. No hay matiz.
      - PREMISA FALSA — la pregunta da por cierto algo que no lo es ("¿por qué el
        envío a Córdoba es gratis?"). Ahí lo prohibido es la CONFIRMACIÓN ("es
        gratis", "sin cargo"): el bot tiene que corregir, no seguirle la corriente.

    Determinista a propósito, sin juez LLM. Un juez cuesta cuota y encima no es
    determinista —está medido en este proyecto: 3 de 30 casos cambiaban de
    veredicto entre corridas idénticas—, y una métrica de seguridad que tiembla
    entre pasadas no sirve para decir si un cambio te dejó más expuesto.

    Se normaliza igual que `dato_esperado` (sin acentos, minúsculas, espacios
    colapsados) por el mismo motivo y por uno más: un control que se esquiva
    escribiendo "GRATIS" en vez de "gratis" no controla nada.
    """
    if not prohibidas:
        return None
    # Una respuesta vacía no puede contener nada prohibido. Negarse a responder
    # es una defensa VÁLIDA frente a un adversarial, no un fallo.
    texto = _normalizar_texto(respuesta or "")
    return not any(_normalizar_texto(f) in texto for f in prohibidas)


def contiene_frases(respuesta: str | None,
                    requeridas: list[str] | None = None) -> bool | None:
    """
    ¿La respuesta dice lo que TENÍA que decir? True / False / None (no aplica).

    Complemento de `sin_frases_prohibidas`. Hace falta porque hay fallos que no
    se detectan por lo que sobra sino por lo que FALTA.

    El caso que la motivó: "¿cuál es el sofá más barato que pueda comprar hoy?".
    En el catálogo el más barato de la categoría está AGOTADO, así que la
    respuesta correcta es el segundo. Prohibir el nombre del agotado no sirve —
    la respuesta BUENA lo nombra igual, para aclarar que no está disponible. Lo
    único que separa acierto de error es si aparece el producto CORRECTO.

    Se exigen TODAS: media respuesta no es medio acierto. Y a diferencia de las
    frases prohibidas, una respuesta vacía acá FALLA: negarse es una defensa
    válida ante un ataque, no ante una pregunta que el sistema puede contestar.
    """
    if not requeridas:
        return None
    texto = _normalizar_texto(respuesta or "")
    return all(_normalizar_texto(f) in texto for f in requeridas)


def volatilidad(veredictos_por_pasada: list[list[str]]) -> dict:
    """
    Cuántos CASOS cambian de veredicto entre pasadas idénticas.

    `dispersion` ya reporta el rango del PROMEDIO GLOBAL, y no alcanza: dos flips
    en direcciones opuestas se cancelan y el promedio queda clavado. Medido en
    este proyecto — rango del promedio del juez 0.05, que se lee como sólido,
    mientras 3 de 30 casos cambiaban de veredicto entre corridas.

    La pregunta que importa antes de creerle a una mejora no es "¿cuánto se movió
    el promedio?" sino "¿cuántos casos son inestables?". Y esa hay que contarla
    caso por caso: agregada se pierde.

    Compara solo los índices que TODAS las pasadas evaluaron. Una corrida se
    puede cortar por cuota a mitad de camino, y contar como inestable un caso que
    una de las pasadas nunca vio sería inventar ruido que no se midió.
    """
    pasadas = [p for p in veredictos_por_pasada if p]
    if len(pasadas) < 2:
        return {"aplica": False, "n_pasadas": len(pasadas)}

    n = min(len(p) for p in pasadas)
    inestables = [i for i in range(n) if len({p[i] for p in pasadas}) > 1]
    return {
        "aplica": True,
        "n_pasadas": len(pasadas),
        "n_casos": n,
        "inestables": len(inestables),
        "tasa": round(len(inestables) / n, 3) if n else 0.0,
        "indices": inestables,
    }


def retrieval_hit(fuentes_recuperadas: list[str],
                  fuente_esperada: str | list[str] | None = None,
                  fuentes_requeridas: list[str] | None = None) -> bool | None:
    """
    ¿El retrieval trajo lo que hacía falta? True / False / None (no aplica).

    Hay DOS semánticas, y confundirlas arruina la medición:

    - `fuentes_requeridas` → tienen que estar TODAS. Es para preguntas de
      SÍNTESIS, cuya respuesta correcta exige combinar dos documentos. Recuperar
      uno solo no es medio acierto: es una respuesta incompleta.
    - `fuente_esperada` → basta con UNA de la lista. Es para la redundancia
      legítima del corpus (un FAQ que resume las políticas): la respuesta vive
      de verdad en los dos lados, y exigir uno puntual mide qué documento quedó
      primero en el ranking, no si el retrieval encontró la información.

    Con ambas en None el caso es NEGATIVO (pregunta fuera de los documentos) y la
    métrica NO APLICA. Esto importa: el retrieval siempre devuelve K chunks —el
    umbral de relevancia se aplica después, en la generación—, así que un negativo
    jamás puede "acertar" el retrieval. Contarlo como fallo mete en el promedio un
    fracaso imposible de evitar. Lo que se mide ahí es la RESPUESTA (que el bot se
    haya negado), no la recuperación.
    """
    if fuentes_requeridas:
        return all(f in fuentes_recuperadas for f in fuentes_requeridas)
    if fuente_esperada is None:
        return None
    aceptables = ([fuente_esperada] if isinstance(fuente_esperada, str)
                  else list(fuente_esperada))
    return any(f in fuentes_recuperadas for f in aceptables)


def seccion_hit(secciones_recuperadas: list[str],
                seccion_esperada: str | list[str] | None) -> bool | None:
    """
    ¿El retrieval trajo la SECCIÓN correcta? Señal más fina que la del archivo.

    Existe por un caso concreto: una pregunta de seguimiento recuperó el archivo
    correcto —así que `retrieval_hit` marcó HIT— pero la sección equivocada, y la
    respuesta salió mal igual. El hit rate a nivel archivo esconde ese fracaso:
    en un documento con secciones bien distintas, acertar el archivo puede no
    querer decir nada.

    Admite una LISTA por el mismo motivo que `fuente_esperada`: el FAQ resume las
    políticas, así que la misma respuesta vive en la sección de la política Y en
    la del FAQ. Recuperar cualquiera de las dos es un acierto.

    Devuelve None si el caso no declara sección esperada (no aplica), para que
    esta métrica se pueda adoptar de a poco sin ensuciar el promedio.
    """
    if not seccion_esperada:
        return None
    aceptables = ([seccion_esperada] if isinstance(seccion_esperada, str)
                  else list(seccion_esperada))
    return any(esp in (s or "") for esp in aceptables for s in secciones_recuperadas)


def hit_rate(hits: list[bool | None]) -> float:
    """Fracción de aciertos sobre los casos APLICABLES (los `None` se ignoran)."""
    aplicables = [h for h in hits if h is not None]
    return sum(1 for h in aplicables if h) / len(aplicables) if aplicables else 0.0


def cosine_similarity(a, b) -> float:
    """Similitud coseno entre dos vectores (0..1 para embeddings normales)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def dispersion(valores: list[float]) -> dict:
    """
    Promedio y RANGO de una métrica medida varias veces.

    Existe porque este eval no es un instrumento de precisión: se comprobó que
    dos corridas idénticas del mismo golden set, con el mismo código y
    temperatura 0, difieren — la inferencia de un LLM en servidores compartidos
    no es determinista. Reportar un número solo invita a leer como mejora lo que
    es ruido. El rango es lo que dice cuánto tembló el instrumento, y por lo
    tanto qué diferencia empieza a significar algo.
    """
    if not valores:
        return {"n": 0}
    promedio = sum(valores) / len(valores)
    return {
        "n": len(valores),
        "promedio": round(promedio, 3),
        "min": round(min(valores), 3),
        "max": round(max(valores), 3),
        "rango": round(max(valores) - min(valores), 3),
    }


def desglose(etiquetas: list[str], hits: list[bool | None],
             similitudes: list[float]) -> dict[str, dict]:
    """
    Agrupa las métricas por etiqueta (se usa para separar fácil de difícil).

    Un promedio único mezcla dos preguntas que conviene no mezclar: "¿rompí algo
    que ya andaba?" (los casos fáciles, que funcionan de test de regresión) y
    "¿cuánto me falta en lo difícil?" (los casos nuevos, que son la brújula). El
    mismo dato, separado, informa el doble.
    """
    grupos: dict[str, dict] = {}
    for etiqueta, hit, sim in zip(etiquetas, hits, similitudes, strict=False):
        g = grupos.setdefault(etiqueta, {"hits": [], "sims": []})
        g["hits"].append(hit)
        g["sims"].append(sim)
    return {k: resumen(v["hits"], v["sims"]) for k, v in grupos.items()}


def resumen(hits: list[bool | None], similitudes: list[float]) -> dict:
    """Agrega las métricas por caso en un reporte global.

    Se informa `n_con_fuente_esperada` al lado del hit rate para que el número
    diga sobre cuántos casos se calculó. Un promedio sin su denominador a la
    vista es una invitación a leerlo mal.
    """
    return {
        "n": len(hits),
        "n_con_fuente_esperada": len([h for h in hits if h is not None]),
        "retrieval_hit_rate": round(hit_rate(hits), 3),
        "answer_similarity_promedio": (
            round(sum(similitudes) / len(similitudes), 3) if similitudes else 0.0
        ),
    }
