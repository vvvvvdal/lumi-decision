"""Média exata de N adaptadores LoRA da mesma receita (sementes): ΔW = (1/N)·ΣΔW_i, sem treinar.

Como em `misturar_adaptadores.py`, concatena no posto (A = [A_1; ...; A_N], B = [B_1/N, ..., B_N/N]) e ajusta o lora_alpha
para a escala ficar igual. O posto vira N·r. Confere ΔW em todos os módulos.
Uso (cluster): python scripts/sopa_adaptadores.py --out runs/SOPA runs/SEMENTE_0 runs/SEMENTE_1 runs/SEMENTE_2
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from misturar_adaptadores import _cfg, config_misturada, delta  # noqa: E402


def sopa(estados: list[dict], cfgs: list[dict]) -> tuple[dict, dict]:
    import torch

    n, out = len(estados), {}
    if n < 2 or any(set(s) != set(estados[0]) for s in estados):
        raise ValueError("precisa de 2 ou mais adaptadores com os mesmos módulos")
    for c in cfgs[1:]:
        config_misturada(cfgs[0], c)  # só pela checagem de que as configs são compatíveis
    if cfgs[0].get("use_rslora"):
        raise ValueError("rsLoRA não suportado")
    for k, v in estados[0].items():
        if k.endswith("lora_A.weight"):
            out[k] = torch.cat([s[k] for s in estados], 0)
        elif k.endswith("lora_B.weight"):
            out[k] = torch.cat([s[k].float() / n for s in estados], 1).to(v.dtype)
        else:
            raise ValueError(f"chave inesperada: {k}")
    return out, {**cfgs[0], "r": n * cfgs[0]["r"], "lora_alpha": n * cfgs[0]["lora_alpha"]}


def erro(estados, cfgs, sm, cm) -> float:
    """Maior erro relativo de ΔW contra a média, em todos os módulos."""
    pior = 0.0
    for k in (k for k in sm if k.endswith("lora_A.weight")):
        ref = sum(delta(s, c, k) for s, c in zip(estados, cfgs, strict=True)) / len(estados)
        pior = max(pior, float((delta(sm, cm, k) - ref).norm() / ref.norm().clamp_min(1e-12)))
    return pior


def fontes_da_cadeia(run: Path) -> dict[str, set]:
    """{pasta: fontes} do treino e de todos os treinos de que ele partiu (`init_adapter`), pelo treino_meta.json."""
    out = {}
    while run:
        m = json.loads((run / "treino_meta.json").read_text(encoding="utf-8"))
        out[str(run)] = set(m["config"]["sources"]) | {f.split("|")[0] for f in m["por_familia"]}
        ini = m["config"].get("init_adapter")
        run = Path(ini).parent if ini else None
        if run and str(run) in out:
            raise ValueError(f"cadeia de adaptadores em círculo: {run}")
    return out


def main():
    from safetensors.torch import load_file, save_file

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--sem-fonte", default="", help="para se algum treino da cadeia usou esta fonte (H27: traces)")
    a = p.parse_args()
    if a.sem_fonte:
        cadeia = {k: v for r in a.runs for k, v in fontes_da_cadeia(Path(r)).items()}
        ruins = sorted(k for k, v in cadeia.items() if a.sem_fonte in v)
        if ruins:
            raise SystemExit(f">> a fonte {a.sem_fonte} está no treino de: {', '.join(ruins)}")
        print(f">> sem {a.sem_fonte} em: {', '.join(sorted(cadeia))}")
    ds = [Path(r) / "adapter" for r in a.runs]
    es, cs = [load_file(str(d / "adapter_model.safetensors")) for d in ds], [_cfg(d) for d in ds]
    sm, cm = sopa(es, cs)
    e = erro(es, cs, sm, cm)
    print(f">> sopa de {len(ds)}: {len(sm) // 2} módulos, posto {cs[0]['r']} -> {cm['r']}, maior erro de ΔW {e:.1e}")
    if e > 1e-2:
        raise SystemExit(">> ΔW da sopa não confere; não gravei")
    out = Path(a.out)
    (out / "adapter").mkdir(parents=True, exist_ok=True)
    save_file(sm, str(out / "adapter" / "adapter_model.safetensors"))
    (out / "adapter" / "adapter_config.json").write_text(json.dumps(cm, indent=2), encoding="utf-8")
    (out / "sopa.json").write_text(json.dumps({"runs": a.runs}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
