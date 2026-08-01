"""
export_onnx.py — Exporta el modelo de embeddings a ONNX (fp32).

Por qué existe. El runtime dejó de usar `sentence-transformers` (y con él, torch)
para bajar el cold start: medido en caliente, arrancar el stack viejo costaba
10,97 s contra 0,08 s del encode en sí. El modelo no era lento, era lento de
ARRANCAR. Este script produce el artefacto que usa `rag/embeddings.py`.

Corre en DOS lugares y por eso es un script y no un paso del Dockerfile:
  - en local, una vez, para poder ingestar y correr los tests;
  - en el build de la imagen, en la etapa `builder` — que es la única que instala
    torch y optimum. La imagen final solo se lleva la carpeta exportada.

fp32 a propósito. Cuantizar a int8 achicaría el modelo ~4x, pero CAMBIA los
vectores: dejaría de poder verificarse contra `sentence-transformers` con un test
numérico y el único juez pasaría a ser el golden set (end-to-end, ruidoso, lento).
El objetivo de la migración es el cold start, y ese se consigue sacando torch —no
cuantizando—. Si algún día hace falta el tamaño, que sea un cambio aislado.

Uso:
    python scripts/export_onnx.py            # exporta a config.ONNX_MODEL_DIR
    python scripts/export_onnx.py --force    # re-exporta aunque ya exista
"""
import argparse
import shutil
import sys
from pathlib import Path

# Permite `python scripts/export_onnx.py` desde la raíz sin instalar el paquete.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import config  # noqa: E402


def _repo_id(nombre: str) -> str:
    """
    `config.EMBEDDING_MODEL` guarda el nombre corto porque es el que entiende
    `sentence-transformers`. `transformers`/`optimum` necesitan el id completo del
    Hub, así que se le antepone la organización si no viene ya calificado.
    """
    return nombre if "/" in nombre else f"sentence-transformers/{nombre}"


def exportar(destino: Path, force: bool = False) -> Path:
    if destino.exists() and any(destino.iterdir()):
        if not force:
            print(f"[=] Ya existe {destino} — nada que hacer (--force para rehacer).")
            return destino
        shutil.rmtree(destino)

    # Se importan ACÁ y no arriba a propósito: torch y transformers son
    # dependencias de BUILD. Importarlas a nivel de módulo haría que el runtime
    # —que no las tiene— explotara al abrir este archivo por cualquier motivo.
    import torch
    from transformers import AutoModel, AutoTokenizer

    repo = _repo_id(config.EMBEDDING_MODEL)
    print(f"[·] Exportando {repo} a ONNX (fp32)…")

    destino.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(repo)
    modelo = AutoModel.from_pretrained(repo).eval()

    # Se exporta el TRANSFORMER solo. El pooling y la truncación quedan en
    # `rag/embeddings.py`, en numpy: son diez líneas, se leen, y se testean contra
    # el original. Meterlos en el grafo los volvería opacos justo donde es más
    # fácil equivocarse.
    ejemplo = tokenizer(["texto de ejemplo para trazar el grafo"],
                        return_tensors="pt", padding=True, truncation=True,
                        max_length=config.EMBEDDING_MAX_SEQ)

    class Encoder(torch.nn.Module):
        """
        Envoltorio con firma explícita `(input_ids, attention_mask)`.

        No es ceremonia: el exporter clásico invoca el modelo con argumentos
        POSICIONALES, y la firma de `BertModel.forward` en transformers 5.x tiene
        `use_cache` en el medio — así que el segundo posicional aterriza en el
        parámetro equivocado y explota. Además fija la salida en
        `last_hidden_state` en lugar de un objeto con varios campos, que es
        exactamente lo que consume el pooling.
        """
        def __init__(self, interno):
            super().__init__()
            self.interno = interno

        def forward(self, input_ids, attention_mask):
            return self.interno(input_ids=input_ids,
                                attention_mask=attention_mask).last_hidden_state

    torch.onnx.export(
        Encoder(modelo).eval(),
        (ejemplo["input_ids"], ejemplo["attention_mask"]),
        str(destino / "model.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        # Batch y longitud VARIABLES. Sin esto el grafo queda clavado en el shape
        # del ejemplo y solo acepta lotes de 1 con esa cantidad exacta de tokens.
        dynamic_axes={
            "input_ids":        {0: "batch", 1: "sequence"},
            "attention_mask":   {0: "batch", 1: "sequence"},
            "last_hidden_state": {0: "batch", 1: "sequence"},
        },
        opset_version=14,
        do_constant_folding=True,
        # Exporter CLÁSICO (TorchScript). Desde torch 2.6 el default es el camino
        # `dynamo`, que exige `onnxscript` — una dependencia más de build para
        # exportar un encoder de 12 capas sin control de flujo. El grafo que sale
        # es el mismo, y de todos modos quien lo valida es el test de paridad
        # contra sentence-transformers, no la confianza en el exporter.
        dynamo=False,
    )
    tokenizer.save_pretrained(destino)

    # El tope de longitud NO viaja en el ONNX: es una decisión del pipeline de
    # sentence-transformers (`sentence_bert_config.json`), no del grafo. Si no se
    # persiste acá, el encoder trunca donde le parece al tokenizer y los vectores
    # de los textos largos dejan de coincidir. Es el error más silencioso de todos:
    # los textos cortos siguen dando idéntico.
    (destino / "max_seq_length.txt").write_text(str(config.EMBEDDING_MAX_SEQ), "utf-8")

    peso = sum(f.stat().st_size for f in destino.rglob("*") if f.is_file())
    print(f"[✓] Exportado en {destino} ({peso / 1024**2:.1f} MB)")
    return destino


def main() -> int:
    ap = argparse.ArgumentParser(description="Exporta el modelo de embeddings a ONNX.")
    ap.add_argument("--force", action="store_true", help="Re-exporta aunque ya exista.")
    ap.add_argument("--destino", type=Path, default=config.ONNX_MODEL_DIR)
    args = ap.parse_args()

    try:
        exportar(args.destino, force=args.force)
    except ImportError as e:
        print(f"[✗] Faltan las dependencias de export (solo de build): {e}\n"
              f"    pip install -e '.[export]'", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
