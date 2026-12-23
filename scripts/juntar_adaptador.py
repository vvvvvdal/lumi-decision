"""Junta um adaptador LoRA no Lumi, direto nos safetensors: W + (alpha/r)·B·A, com os nomes e o dtype da base.

Assim a pasta de saída fica igual à do Lumi no Hugging Face (mesmos arquivos e nomes), pronta para publicar e para o
convert_hf_to_gguf.py. Arredonda para bf16 no fim, como a base.

Uso: python scripts/juntar_adaptador.py --base PASTA_DO_LUMI --adapter runs/X/adapter --out runs/exporta/X
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

PREFIXOS = ("base_model.model.model.", "base_model.model.backbone.")
COPIA = ("*.json", "*.jinja", "*.py")


def nome_na_base(chave: str) -> str:
    """'base_model.model.model.layers.0.mixer.in_proj.lora_A.weight' -> 'backbone.layers.0.mixer.in_proj.weight'."""
    for p in PREFIXOS:
        if chave.startswith(p):
            return "backbone." + chave[len(p):].replace(".lora_A.weight", ".weight").replace(".lora_B.weight", ".weight")
    raise ValueError(f"chave inesperada no adaptador: {chave}")


def escala(cfg: dict) -> float:
    if cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("modules_to_save"):
        raise ValueError("só LoRA simples (sem DoRA, rank_pattern, alpha_pattern ou modules_to_save)")
    return cfg["lora_alpha"] / (math.sqrt(cfg["r"]) if cfg.get("use_rslora") else cfg["r"])


def juntar(base: dict, lora: dict, esc: float) -> tuple[dict, int]:
    pares = {}
    for k in lora:
        if not k.endswith((".lora_A.weight", ".lora_B.weight")):
            raise ValueError(f"chave inesperada no adaptador: {k}")
        pares.setdefault(nome_na_base(k), {})["A" if k.endswith("lora_A.weight") else "B"] = lora[k]
    falta = [n for n, p in pares.items() if n not in base or set(p) != {"A", "B"}]
    if falta:
        raise ValueError(f"sem par na base ou no adaptador: {falta[:3]}")
    out = dict(base)
    for n, p in pares.items():
        w = base[n]
        delta = esc * (p["B"].float() @ p["A"].float())
        if delta.shape != w.shape:
            raise ValueError(f"forma diferente em {n}: {tuple(delta.shape)} e {tuple(w.shape)}")
        out[n] = (w.float() + delta).to(w.dtype).contiguous()
    return out, len(pares)


def main(argv=None):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if (a.out / "model.safetensors").exists():
        raise SystemExit(f"já existe: {a.out}/model.safetensors")
    cfg = json.loads((a.adapter / "adapter_config.json").read_text(encoding="utf-8"))
    novo, n = juntar(load_file(a.base / "model.safetensors"), load_file(a.adapter / "adapter_model.safetensors"), escala(cfg))
    a.out.mkdir(parents=True, exist_ok=True)
    for g in COPIA:
        for f in a.base.glob(g):
            shutil.copyfile(f, a.out / f.name)
    with safe_open(a.base / "model.safetensors", "pt") as f:
        meta = f.metadata() or {"format": "pt"}
    save_file(novo, a.out / "model.safetensors", metadata=meta)
    print(f"juntei {n} matrizes de {len(novo)} -> {a.out}")


if __name__ == "__main__":
    main()
