"""H17b: baixa os decision models de configs/decisores_h17.toml nas revisões fixadas e imprime "nome caminho".
Uso: python scripts/baixar_decisores.py [nome ...]   (sem nomes: todos)"""

import sys
import tomllib
from pathlib import Path

from huggingface_hub import snapshot_download

cfg = tomllib.loads((Path(__file__).resolve().parents[1] / "configs" / "decisores_h17.toml").read_text(encoding="utf-8"))
for nome, v in cfg.items():
    if len(sys.argv) > 1 and nome not in sys.argv[1:]:
        continue
    try:
        print(nome, snapshot_download(v["id"], revision=v["revisao"]), flush=True)
    except Exception as e:  # um modelo que falha não impede os outros
        print(f">> FALHOU {nome}: {type(e).__name__}: {e}", flush=True)
