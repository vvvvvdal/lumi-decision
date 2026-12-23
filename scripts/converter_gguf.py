"""Chama o convert_hf_to_gguf.py do llama.cpp lendo o config.json do Lumi direto, sem passar pelo transformers.

O transformers preenche `num_experts_per_tok` por padrão no NemotronH, e o conversor (v1.2.0) toma o Lumi por um modelo
com especialistas (MoE): o GGUF sai com as camadas descritas errado e não abre.

Uso: LLAMA_CPP=PASTA python scripts/converter_gguf.py PASTA_HF --outtype q8_0 --outfile X.gguf   (mesmos argumentos)
"""

import json
import os
import sys
from pathlib import Path

LC = Path(os.environ["LLAMA_CPP"])
sys.path[:0] = [str(LC), str(LC / "gguf-py")]


def ler_config(dir_model, *_a, **_k):
    cfg = json.loads((Path(dir_model) / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "nemotron_h" or "num_experts_per_tok" in cfg:
        raise SystemExit("este atalho é só para o Lumi (nemotron_h sem especialistas)")
    return cfg


if __name__ == "__main__":
    from conversion.base import ModelBase

    ModelBase.load_hparams = staticmethod(ler_config)
    import convert_hf_to_gguf

    convert_hf_to_gguf.main()
