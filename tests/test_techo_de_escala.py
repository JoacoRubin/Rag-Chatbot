"""
El techo de escala del retrieval en memoria, y que se avise CLARO al chocarlo.

`rag/retrieval.py` carga la colección ENTERA en memoria (`_corpus()`) y rankea en
Python. El encabezado del módulo decía que "a gran escala convendría empujar el
hybrid al vector store", lo cual es cierto y no dice nada accionable: "a gran
escala" no es un número.

Se midió (`scripts/benchmark_escala.py`) y aparecieron DOS techos, uno mucho
antes que el otro:

  - el ÚTIL, ~2.000 chunks: ahí el costo de rankear iguala al de embeber la
    pregunta (~20 ms). Por debajo, el tamaño del corpus es irrelevante para la
    latencia; por encima, empieza a dominarla. A 5.000 ya cuesta 89 ms.
  - el DURO, 32.766 chunks: `collection.get()` sin límite trae todo en una
    consulta y choca contra `SQLITE_MAX_VARIABLE_NUMBER` (2^15 - 2). Bisecado:
    32.766 anda, 32.767 revienta.

Lo que este archivo protege es el SEGUNDO. No el límite —que está a 1.130× del
corpus actual, 29 chunks, y no vale la pena resolver por adelantado— sino cómo
se manifiesta: crudo, es `InternalError: too many SQL variables`, un error de
base de datos que aparece en el arranque de un contenedor y no dice ni qué pasó
ni qué hacer. Traducirlo cuesta cinco líneas y convierte una noche de debugging
en un mensaje.

TDD: se escribe ANTES del guard (arranca en rojo).
"""
import pytest

from rag import retrieval


class ColeccionQueRevienta:
    """Imita a Chroma cuando la colección pasa el tope de variables de SQLite."""

    def __init__(self, mensaje):
        self.mensaje = mensaje

    def get(self, *a, **kw):
        raise RuntimeError(self.mensaje)


@pytest.fixture(autouse=True)
def sin_cache():
    """`_corpus` está cacheada: sin limpiar, el test mediría la corrida anterior."""
    retrieval._corpus.cache_clear()
    yield
    retrieval._corpus.cache_clear()


def test_el_tope_de_sqlite_se_traduce_a_un_mensaje_accionable(monkeypatch):
    monkeypatch.setattr(
        retrieval, "_coleccion",
        lambda: ColeccionQueRevienta(
            "Error executing plan: Internal error: error returned from "
            "database: (code: 1) too many SQL variables"))

    with pytest.raises(RuntimeError) as exc:
        retrieval._corpus()

    texto = str(exc.value)
    assert "32.766" in texto or "32766" in texto, (
        "El mensaje tiene que traer el número MEDIDO: sin él, quien lo lea no "
        "sabe si le faltan diez chunks o cien mil.")
    assert "paginar" in texto.lower() or "vector store" in texto.lower(), (
        "Tiene que decir QUÉ hacer, no solo que se rompió.")


def test_la_causa_original_no_se_pierde(monkeypatch):
    """
    `from e` y no `from None`: el diagnóstico de arriba es una HIPÓTESIS muy
    probable, no una certeza. Si el error de SQLite fuera otro, tapar la causa
    dejaría a quien depura leyendo un mensaje sobre un tope que no era el problema.
    """
    monkeypatch.setattr(
        retrieval, "_coleccion",
        lambda: ColeccionQueRevienta("(code: 1) too many SQL variables"))

    with pytest.raises(RuntimeError) as exc:
        retrieval._corpus()
    assert exc.value.__cause__ is not None


def test_otros_errores_de_chroma_pasan_tal_cual(monkeypatch):
    """
    Solo se traduce ESTE error. Envolver todo lo que salga de `.get()` en un
    mensaje sobre el tamaño del corpus haría que un disco lleno o una base
    corrupta se reporten como un problema de escala — y mande a buscar donde no
    está. Es el mismo criterio que ya aplica `_coleccion()`.
    """
    monkeypatch.setattr(
        retrieval, "_coleccion",
        lambda: ColeccionQueRevienta("disk I/O error"))

    with pytest.raises(RuntimeError) as exc:
        retrieval._corpus()
    assert "32" not in str(exc.value)
    assert "disk I/O" in str(exc.value)
