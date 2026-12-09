"""Fase 0e: erros do Lumi no "nenhuma" do BFCL, para ler à mão.

A Epoch AI auditou o BFCL e achou o rótulo invertido em 2 de 5 itens de `irrelevance`. Antes de treinar para o
"nenhuma", leio os erros: o gabarito "nenhuma" está certo? A função que o Lumi escolheu servia? Sorteia (por hash,
determinístico) erros na ordem canônica:
- casos cujo gabarito é "nenhuma" e o Lumi escolheu uma função (`irrelevance`, `live_irrelevance`);
- casos com função certa em que o Lumi disse "nenhuma".

Uso (no cluster, sem GPU): python scripts/erros_nenhuma.py --out analises/fase0_erros_nenhuma.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
NENHUMA = "nenhuma"


def sortear(rows, n: int, cond) -> list[dict]:
    sel = [r for r in rows if r["order"] == "canonical" and cond(r)]
    return sorted(sel, key=lambda r: hashlib.sha256(f"fase0e:{r['case_id']}".encode()).hexdigest())[:n]


def corta(s, n: int) -> str:
    s = " ".join(str(s).split()).replace("|", "/")
    return s if len(s) <= n else s[: n - 1] + "…"


def main(argv=None):
    sys.path.insert(0, str(RAIZ / "src"))
    from lumi_decision.data import load_cases

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pred", default="runs/h17_lumi_bfcl/predicoes.jsonl")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--n-falsa", type=int, default=10)
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    rows = [json.loads(x) for x in Path(a.pred).read_text(encoding="utf-8").splitlines() if x.strip()]
    casos = {c.id: c for c in load_cases("bfcl")}
    blocos = [
        (f"Gabarito \"nenhuma\", o Lumi escolheu uma função ({a.n})", sortear(rows, a.n, lambda r: r["gold"] == NENHUMA and r["pred"] != NENHUMA)),
        (f"Havia função certa, o Lumi disse \"nenhuma\" ({a.n_falsa})", sortear(rows, a.n_falsa, lambda r: r["gold"] != NENHUMA and r["pred"] == NENHUMA)),
    ]
    L = [f"# Fase 0e: erros no \"nenhuma\" ({a.pred}, ordem canônica)", "",
         "Coluna `ok?`: preencher à mão com `gabarito certo` / `gabarito errado` / `ambíguo`.", ""]
    for titulo, sel in blocos:
        L += [f"## {titulo}", "", "| caso | categoria | pedido | escolheu | p(escolha) | p(nenhuma) | certa | ok? |",
              "|---|---|---|---|---:|---:|---|---|"]
        for r in sel:
            c = casos.get(r["case_id"])
            desc = dict(c.options) if c else {}
            pedido = corta(c.state if c else "?", 300)
            esc = corta(f"{r['pred']}: {desc.get(r['pred'], '')}", 160)
            certa = corta(f"{r['gold']}: {desc.get(r['gold'], '')}", 120)
            L.append(f"| {r['case_id']} | {r.get('family', '')} | {pedido} | {esc} | {r['probs'].get(r['pred'], 0):.2f} | "
                     f"{r['probs'].get(NENHUMA, 0):.2f} | {certa} | |")
        L.append("")
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
