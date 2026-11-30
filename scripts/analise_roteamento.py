"""H17: o modelo como roteador (pequeno x grande). Quanto acerta e quanto custa seguir a escolha dele?

Lê `runs/h17_<modelo>_roteamento/predicoes.jsonl` e, dos casos (`harness.roteamento_cases`), se o pequeno e o grande
acertam e quanto custam. Para cada modelo: a média das 2 ordens de p("pequeno") por caso; com um limiar t, manda
para o pequeno quando p >= t. Para alguns t: acerto final, custo total e fração mandada ao grande. Referências:
sempre o pequeno, sempre o grande e o oráculo (o pequeno quando ele acerta). AUROC de p("pequeno") para prever se o
pequeno acerta. Só os casos em que pelo menos um dos dois acerta (os outros são descartados no loader).

Uso (sem GPU, no cluster): python scripts/analise_roteamento.py --out analises/h17_roteamento.md
"""

from __future__ import annotations

import argparse
import json
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np

from lumi_decision import metrics

RAIZ = Path(__file__).resolve().parents[1]
LIMIARES = (0.1, 0.3, 0.5, 0.7, 0.9)


def p_pequeno(rows: list[dict]) -> dict[str, float]:
    d = defaultdict(list)
    for r in rows:
        d[r["case_id"]].append(float(r["probs"].get("pequeno", 0.0)))
    return {k: float(np.mean(v)) for k, v in d.items()}


def politica(p: dict[str, float], meta: dict[str, dict], t: float) -> dict:
    ids = [i for i in p if i in meta]
    vai_p = np.array([p[i] >= t for i in ids])
    ok = np.array([meta[i]["acerto_pequeno"] if v else meta[i]["acerto_grande"] for i, v in zip(ids, vai_p)])
    custo = sum(meta[i]["custo_pequeno"] if v else meta[i]["custo_grande"] for i, v in zip(ids, vai_p))
    return {"acerto": float(ok.mean()), "custo": float(custo), "ao_grande": float(1 - vai_p.mean())}


def fixa(meta: dict[str, dict], ids, escolha: str) -> dict:
    if escolha == "oraculo":
        ok = [meta[i]["acerto_pequeno"] or meta[i]["acerto_grande"] for i in ids]
        custo = sum(meta[i]["custo_pequeno"] if meta[i]["acerto_pequeno"] else meta[i]["custo_grande"] for i in ids)
        grande = np.mean([not meta[i]["acerto_pequeno"] for i in ids])
    else:
        ok = [meta[i][f"acerto_{escolha}"] for i in ids]
        custo = sum(meta[i][f"custo_{escolha}"] for i in ids)
        grande = 1.0 if escolha == "grande" else 0.0
    return {"acerto": float(np.mean(ok)), "custo": float(custo), "ao_grande": float(grande)}


def main(argv=None):
    from lumi_decision.harness import roteamento_cases

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default="runs")
    p.add_argument("--prefixo", default="h17")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    meta = {c.id: c.meta for c in roteamento_cases() if c.split == "dev"}
    modelos = list(tomllib.loads((RAIZ / "configs" / "modelos_h17.toml").read_text(encoding="utf-8")))
    ids = sorted(meta)
    linhas = ["| quem decide | limiar | acerto final | custo total | mandados ao grande | AUROC |",
              "|---|---:|---:|---:|---:|---:|"]
    for nome in ("pequeno", "grande", "oraculo"):
        x = fixa(meta, ids, nome)
        rot = {"pequeno": "sempre o pequeno", "grande": "sempre o grande", "oraculo": "oráculo"}[nome]
        linhas.append(f"| {rot} | — | {x['acerto']:.1%} | {x['custo']:.2f} | {x['ao_grande']:.0%} | — |")
    for m in modelos:
        f = Path(a.runs) / f"{a.prefixo}_{m}_roteamento" / "predicoes.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        pp = p_pequeno(rows)
        comuns = [i for i in pp if i in meta]
        au = metrics.auroc([pp[i] for i in comuns], [meta[i]["acerto_pequeno"] for i in comuns])
        for t in LIMIARES:
            x = politica(pp, meta, t)
            linhas.append(f"| {m} | {t:.1f} | {x['acerto']:.1%} | {x['custo']:.2f} | {x['ao_grande']:.0%} | {au:.3f} |")
    txt = (f"Casos: {len(ids)} (só os em que pelo menos um dos dois acerta).\n\n" + "\n".join(linhas) + "\n")
    print(txt)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
