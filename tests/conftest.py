"""
Configuración compartida de la suite.

Lo único que hace por ahora es apagar el precalentado del arranque. Sin esto,
cada test que usa `with TestClient(main.app)` —el patrón de
`test_api_integracion.py`— dispara el lifespan y con él la carga del modelo ONNX
de 465 MB, la colección de Chroma, el índice BM25 y el cliente de Gemini. La suite
pasaría de segundos a minutos, y encima dependería de que el modelo esté exportado
para correr tests que no tienen nada que ver con embeddings.

El precalentado en sí NO queda sin cubrir: `tests/test_warmup.py` llama a
`main.precalentar()` directamente. Por eso el flag se consulta en el lifespan y no
adentro de la función — apagarlo acá desactiva el arranque, no la lógica.
"""
import pytest

from rag import config


@pytest.fixture(autouse=True, scope="session")
def sin_warmup_en_el_arranque():
    """Se asigna sobre el módulo (no por env) porque `config` lee el entorno al
    importarse, y para cuando pytest llega acá ya lo leyó."""
    previo = config.WARMUP_AL_ARRANCAR
    config.WARMUP_AL_ARRANCAR = False
    yield
    config.WARMUP_AL_ARRANCAR = previo
