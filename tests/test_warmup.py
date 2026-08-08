"""
El precalentado mueve la carga pesada del primer usuario al arranque del contenedor.

Por qué existe. Todo lo caro del RAG está detrás de `lru_cache` —el modelo ONNX de
465 MB, la colección de Chroma, el índice BM25, el cliente de Gemini—, así que se
cargaba en la PRIMERA petición real. Medido en Cloud Run: el contenedor levantaba y
`GET /health` respondía en **3 ms**, pero el primer `POST /ask` tardaba **10.685 ms**,
de los cuales ~9,9 s eran esa inicialización perezosa.

Lo peor era la interacción con el keepalive. El Cloud Scheduler pega a `/health`
cada 10 minutos para que la instancia no escale a cero, y lo lograba: la instancia
quedaba viva **y vacía**, porque `/health` no toca nada de eso. Se estaba pagando
por mantener despierto a alguien que seguía durmiendo, y el primer visitante real
pagaba los 9,9 s igual.

Precalentar en el arranque lo arregla de raíz: Cloud Run asigna CPU durante el
startup (y este servicio tiene `--cpu-boost`), el contenedor no acepta tráfico
hasta estar listo, y el keepalive pasa a sostener una instancia COMPLETA.

El invariante que más importa está en `test_un_fallo_no_impide_arrancar`: precalentar
es una OPTIMIZACIÓN, no un requisito. Si una etapa falla —Chroma corrupta, el
catálogo caído, Gemini sin cuota— el servicio tiene que arrancar igual y volver al
comportamiento perezoso de antes. Un warmup que puede tumbar el arranque convierte
una degradación de latencia en una caída total: cambia algo que se nota en un
gráfico por algo que se nota en el teléfono.
"""
import logging

import pytest

from api import main
from rag import embeddings, generation, retrieval

CACHES = (retrieval._corpus, retrieval._bm25, retrieval.huella_corpus,
          embeddings._sesion, generation._cliente)


@pytest.fixture
def caches_limpios():
    """
    Arranca el test en frío: sin esto, el warmup del test anterior lo aprobaría solo.

    NO es `autouse` a propósito. Vaciar las caches obliga a releer el modelo ONNX
    de 465 MB, y solo dos de estos tests lo necesitan de verdad —los que afirman
    algo sobre la TRANSICIÓN de frío a caliente—. Los otros dos observan el log y
    andan igual con las caches llenas: pedirles un arranque en frío serían diez
    segundos de suite a cambio de nada.
    """
    for c in CACHES:
        c.cache_clear()
    yield
    for c in CACHES:
        c.cache_clear()


@pytest.mark.requiere_artefactos
def test_precalentar_deja_las_caches_cargadas(caches_limpios):
    """
    Después de precalentar, ninguna pieza pesada debe quedar sin cargar: si alguna
    queda perezosa, el primer usuario sigue pagándola y el warmup no sirvió.
    """
    main.precalentar()

    frias = [c.__name__ for c in CACHES if c.cache_info().currsize == 0]
    assert not frias, (
        f"Estas piezas siguen frías después del warmup: {frias}. "
        f"El primer visitante real las va a pagar igual — que es exactamente el "
        f"problema que el precalentado viene a resolver.")


def test_un_fallo_no_impide_arrancar(monkeypatch, caplog):
    """
    Precalentar es una optimización, NO un requisito de arranque.

    Se simula la etapa más frágil (el modelo ONNX: 465 MB leídos del filesystem del
    contenedor). Si el warmup propagara la excepción, uvicorn no llegaría a
    escuchar, Cloud Run marcaría el contenedor como fallido y el servicio quedaría
    ABAJO — habríamos cambiado 10 segundos de latencia por una caída.
    """
    def explota():
        raise RuntimeError("no está el modelo ONNX en /app/models/onnx")

    monkeypatch.setattr(main.embeddings, "_sesion", explota)

    with caplog.at_level(logging.WARNING):
        main.precalentar()      # no debe levantar

    assert any("onnx" in r.message.lower() or "warmup" in r.message.lower()
               for r in caplog.records), (
        "El fallo se tragó en silencio. Tiene que quedar en el log: si el warmup "
        "deja de funcionar, el síntoma es solo latencia y nadie lo va a notar sin "
        "un rastro explícito.")


def test_loguea_el_tiempo_de_cada_etapa(caplog):
    """
    Los tiempos por etapa son el instrumento, no un adorno.

    Hoy no se puede atribuir el cold start: las piezas suman ~1,9 s en local y
    tardaron ~9,9 s en Cloud Run, y sin medir adentro del contenedor no hay forma de
    saber cuál se lleva la diferencia. Este log es lo que lo va a decir — y lo que
    va a avisar si mañana una etapa se degrada.
    """
    with caplog.at_level(logging.INFO):
        main.precalentar()

    texto = "\n".join(r.message for r in caplog.records)
    assert "warmup" in texto.lower(), "No hay ninguna línea de warmup en el log."
    assert "ms" in texto.lower(), (
        "El log de warmup no reporta tiempos. Sin el número, la línea no sirve "
        "para diagnosticar nada.")


@pytest.mark.requiere_artefactos
def test_es_idempotente(caches_limpios):
    """
    Precalentar dos veces no debe rehacer el trabajo ni romper.

    Importa porque el arranque no es el único camino que puede invocarlo (un
    endpoint de warmup, un reintento del supervisor), y recargar 465 MB de más
    dentro de una request sería peor que no haber precalentado nunca.
    """
    main.precalentar()
    antes = embeddings._sesion.cache_info()
    main.precalentar()
    despues = embeddings._sesion.cache_info()

    assert despues.currsize == antes.currsize == 1
    assert despues.hits > antes.hits, (
        "La segunda pasada no usó la cache: está recargando el modelo.")
