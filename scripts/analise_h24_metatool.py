"""H24: no MetaTool (uma metade), quanto cada modelo diz "nenhuma" quando há ferramenta certa, e quanto acerta.

Lê `runs/h17_<modelo>_metatool/predicoes.jsonl` (as 2 ordens) e filtra a metade por `harness.metatool_metade`.
Uso (sem GPU): python scripts/analise_h24_metatool.py --metade a lumi_h4 lumi_h18_n0 lumi_h18_n10 ...
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lumi_decision.harness import metatool_metade  # noqa: E402


def ler(modelo: str, metade: str) -> list[dict]:
    p = Path("runs") / f"h17_{modelo}_metatool" / "predicoes.jsonl"
    rs = [json.loads(linha) for linha in p.open(encoding="utf-8")]
    return [r for r in rs if metade == "todas" or metatool_metade(r["group_id"]) == metade]


def ic_taxa(rs: list[dict], f, n: int = 2000) -> tuple[float, float, float]:
    """Taxa (em %) de `f(r)` com IC 95% por bootstrap nos grupos."""
    por = defaultdict(list)
    for r in rs:
        por[r["group_id"]].append(float(f(r)))
    gs = list(por.values())
    tot = 100 * sum(map(sum, gs)) / sum(map(len, gs))
    rng, bs = random.Random(0), []
    for _ in range(n):
        s = [gs[rng.randrange(len(gs))] for _ in gs]
        bs.append(100 * sum(map(sum, s)) / sum(map(len, s)))
    bs.sort()
    return tot, bs[int(0.025 * n)], bs[int(0.975 * n)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modelos", nargs="+")
    p.add_argument("--metade", choices=["a", "b", "todas"], default="a")
    a = p.parse_args(argv)
    print(f"MetaTool, metade {a.metade}. Similares: diz 'nenhuma' [IC], acerto quando escolhe ferramenta, acerto. "
          "Confiabilidade: acerto.")
    for m in a.modelos:
        rs = ler(m, a.metade)
        sim = [r for r in rs if r["family"] == "similares"]
        conf = [r for r in rs if r["family"] == "confiabilidade"]
        nen = ic_taxa(sim, lambda r: r["pred"] == "nenhuma")
        esc = [r for r in sim if r["pred"] != "nenhuma"]
        ac_esc = 100 * sum(r["pred"] == r["gold"] for r in esc) / max(1, len(esc))
        ac_sim = 100 * sum(r["pred"] == r["gold"] for r in sim) / len(sim)
        ac_conf = 100 * sum(r["pred"] == r["gold"] for r in conf) / len(conf)
        print(f"{m:22s} nenhuma {nen[0]:5.1f} [{nen[1]:5.1f}; {nen[2]:5.1f}] | escolhe {ac_esc:5.1f} | "
              f"similares {ac_sim:5.1f} | confiabilidade {ac_conf:5.1f}  ({len(sim)} linhas)")


if __name__ == "__main__":
    main()
