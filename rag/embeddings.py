"""
embeddings.py — Encoder de embeddings sobre ONNX Runtime.

Reemplaza a `sentence-transformers` en el runtime. El motivo es el COLD START, no
la velocidad de inferencia: medido en local y en caliente, arrancar el stack viejo
costaba 10,97 s (1,49 s `import torch` + 3,84 s `import sentence_transformers` +
5,56 s cargar el modelo) contra 0,08 s del encode en sí. El modelo nunca fue
lento: era lento de ARRANCAR. Y ese arranque lo paga entero el primer visitante
que llega después de que Cloud Run escala a cero.

Efecto colateral buscado: sin torch, la imagen baja de ~880 MB a ~460 MB.

Qué hace este módulo que antes hacía sentence-transformers, y por qué está acá y
no adentro del grafo ONNX: tokenizar → transformer → **mean pooling con máscara**.
El pooling son diez líneas de numpy; metido en el grafo sería opaco justo donde es
más fácil equivocarse. Acá se lee, y `tests/test_embeddings_onnx.py` lo verifica
contra el modelo original con coseno ≥ 0,9999.

Tres invariantes que NO se pueden tocar sin re-ingestar todo el corpus:
  - **mean pooling ponderado por la attention mask** — promediar incluyendo el
    padding da otro vector, y el error crece con lo desparejo que sea el lote.
  - **sin normalizar** — el pipeline original es `Transformer + Pooling`, sin capa
    `Normalize`. La norma real ronda 4,5, no 1,0.
  - **truncación en `config.EMBEDDING_MAX_SEQ`** (128) — el tope no viaja en el
    ONNX, es una decisión del pipeline de sentence-transformers.

`sentence-transformers` sigue siendo dependencia de DESARROLLO: es el oráculo del
test de paridad. Ya no va al runtime ni a la imagen.
"""
from functools import lru_cache

import numpy as np

from . import config


@lru_cache(maxsize=1)
def _sesion():
    """
    Sesión de ONNX Runtime + tokenizer, cargados una sola vez.

    Import perezoso: `onnxruntime` y `tokenizers` tardan bastante menos que torch,
    pero cargar 465 MB de pesos sigue siendo caro y no tiene por qué pasar cuando
    alguien importa este módulo sin ir a embeber nada (los tests de chunking, por
    ejemplo).
    """
    import onnxruntime as ort
    from tokenizers import Tokenizer

    if not (config.ONNX_MODEL_DIR / "model.onnx").exists():
        raise RuntimeError(
            f"No está el modelo ONNX en {config.ONNX_MODEL_DIR}.\n"
            f"Generalo con: python scripts/export_onnx.py")

    tok = Tokenizer.from_file(str(config.ONNX_MODEL_DIR / "tokenizer.json"))
    tok.enable_truncation(max_length=config.EMBEDDING_MAX_SEQ)
    # El pad se rellena con `<pad>` y después la máscara lo anula. El id sale del
    # propio tokenizer y no hardcodeado: es específico del vocabulario del modelo.
    tok.enable_padding(pad_id=tok.token_to_id("<pad>"), pad_token="<pad>")

    # Una sola hebra. En Cloud Run el contenedor tiene CPU acotada y el paralelismo
    # por defecto de ORT genera contención con uvicorn en vez de acelerar: son
    # lotes chicos, no entrenamiento.
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1

    sesion = ort.InferenceSession(
        str(config.ONNX_MODEL_DIR / "model.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    return sesion, tok


def _mean_pooling(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Promedia los tokens REALES de cada secuencia, ignorando el padding.

    `hidden` es (batch, seq, 384) y `mask` (batch, seq). La máscara se expande a
    la última dimensión para poder multiplicar elemento a elemento: así los
    vectores de padding aportan cero al numerador, y el denominador cuenta solo
    los tokens de verdad.

    El `clip` del denominador cubre el caso degenerado de una secuencia con máscara
    toda en cero (texto vacío): sin él sería una división por cero que se propaga
    como NaN hasta el ranking, y un NaN en el coseno no rompe nada — solo hace que
    ese chunk nunca gane, en silencio.
    """
    mask_exp = mask[..., None].astype(np.float32)
    suma = (hidden * mask_exp).sum(axis=1)
    cuenta = np.clip(mask_exp.sum(axis=1), 1e-9, None)
    return suma / cuenta


def encode(textos: str | list[str]) -> np.ndarray:
    """
    Devuelve los embeddings de `textos`.

    Un string suelto devuelve un vector 1-D y una lista devuelve una matriz 2-D,
    igual que `SentenceTransformer.encode`. No es cosmético: `retrieval.search()`
    le pasa la pregunta como string y usa el resultado directo en `_cos()`, que
    espera 1-D.
    """
    solo_uno = isinstance(textos, str)
    lote = [textos] if solo_uno else list(textos)
    if not lote:
        return np.empty((0, 384), dtype=np.float32)

    sesion, tok = _sesion()
    codificados = tok.encode_batch(lote)

    input_ids = np.array([c.ids for c in codificados], dtype=np.int64)
    attention_mask = np.array([c.attention_mask for c in codificados], dtype=np.int64)

    (hidden,) = sesion.run(
        ["last_hidden_state"],
        {"input_ids": input_ids, "attention_mask": attention_mask},
    )

    vectores = _mean_pooling(hidden, attention_mask)
    return vectores[0] if solo_uno else vectores
