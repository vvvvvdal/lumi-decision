"""Fase 0b: os grupos do treino curto (H9 em diante) repetem texto do `test` oficial?

O pool do `build_adapt_set` (`lora.py`) pega os casos da família reservada fora de `dev`/`test`, o que inclui os
`descartado`. Nas reservadas do Felhen, `descartado` é linha do `dev` cujo texto também está no `test`
(`purge_train`). O `dev` em si fica limpo, porque as análises tiram os grupos usados no treino dos dois lados; o
risco é para o `test`, que ainda não usamos. Para cada `runs/*/adapt_grupos.json`: grupos por split, quantos estão no
`test` e quantos no `dev` da mesma família.

Uso (no cluster, sem GPU): python scripts/checar_vazamento_h9.py --out analises/fase0_vazamento.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def cruzar(registro: list[dict], grupos_por_split: dict) -> list[dict]:
    """Um item por (fonte, família, split do treino): nº de grupos e a interseção com o test e o dev da família.
    `grupos_por_split[(fonte, família)][split]` = conjunto de group_ids."""
    out = []
    for it in registro:
        g = set(it["grupos"])
        sp = grupos_por_split.get((it["fonte"], it["familia"]), {})
        out.append({**{k: it[k] for k in ("fonte", "familia", "split")}, "n": len(g),
                    "no_test": len(g & sp.get("test", set())), "no_dev": len(g & sp.get("dev", set()))})
    return out


def main(argv=None):
    sys.path.insert(0, str(RAIZ / "src"))
    from lumi_decision.data import load_cases, load_config

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    arqs = sorted(Path(a.runs).glob("*/adapt_grupos.json"))
    cfg, cache = load_config(), {}
    L = ["# Fase 0b: treino curto × test oficial", "",
         "| rodada | fonte | família | split no treino | grupos | também no test | também no dev |",
         "|---|---|---|---|---:|---:|---:|"]
    total_test = 0
    for arq in arqs:
        reg = json.loads(arq.read_text(encoding="utf-8"))
        for fonte in {it["fonte"] for it in reg}:
            if fonte not in cache:
                d = defaultdict(lambda: defaultdict(set))
                for c in load_cases(fonte, cfg):
                    d[(c.source, c.family)][c.split].add(c.group_id)
                cache[fonte] = d
        gps = {k: v for d in cache.values() for k, v in d.items()}
        for r in cruzar(reg, gps):
            total_test += r["no_test"]
            L.append(f"| {arq.parent.name} | {r['fonte']} | {r['familia']} | {r['split']} | {r['n']} | "
                     f"{r['no_test']} | {r['no_dev']} |")
    L += ["", f"Rodadas: {len(arqs)}. Grupos de treino que também estão no test: {total_test}.",
          "O dev já é limpo nas análises (os grupos de treino saem dos dois lados); o test ainda não foi usado."]
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
