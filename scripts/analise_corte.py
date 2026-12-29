"""Corte de confiança do comando `decidir`: a menor confiança com pelo menos 90% de acerto quando escolhe ferramenta.

A regra está em `resultados/Em andamento.md` ("O corte de confiança do modelo final"). Usa só a metade A dos três testes.
Uso (sem GPU):
    python scripts/analise_corte.py lumi_h27_ind2                         # escolhe o corte na metade A
    python scripts/analise_corte.py lumi_h27_ind2 --relatar pedidos_pt_X --corte 0.85   # só relata um corte já escolhido
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ / "src"), str(RAIZ / "scripts")]

GRADE = [t / 100 for t in range(50, 100)]
ALVO, ANTIGO = 0.90, 0.85


def ler(modelo: str, teste: str) -> list[dict]:
    return [json.loads(x) for x in open(RAIZ / f"runs/h17_{modelo}_{teste}/predicoes.jsonl", encoding="utf-8")]


def medir(rs: list[dict], t: float) -> dict:
    """Entre os casos em que ele escolhe ferramenta com confiança >= t: quantos são e quanto acerta."""
    age = [r for r in rs if r["pred"] != "nenhuma" and max(r["probs"].values()) >= t]
    certo = sum(r["pred"] == r["gold"] for r in age)
    return {"n": len(age), "acerto": certo / len(age) if age else float("nan"), "age": len(age) / len(rs),
            "errada": (len(age) - certo) / len(rs)}


def escolher(testes: dict[str, list[dict]], alvo: float = ALVO) -> float | None:
    return next((t for t in GRADE if all(medir(rs, t)["acerto"] >= alvo for rs in testes.values())), None)


def ic(rs: list[dict], t: float, n: int = 2000) -> tuple[float, float]:
    """IC 95% do acerto, sorteando grupos inteiros (as 2 ordens do mesmo caso andam juntas)."""
    g = defaultdict(list)
    for r in rs:
        if r["pred"] != "nenhuma" and max(r["probs"].values()) >= t:
            g[r["group_id"]].append(r["pred"] == r["gold"])
    v, R = [(sum(x), len(x)) for x in g.values()], random.Random(0)
    m = sorted(sum(a for a, _ in s) / sum(b for _, b in s) for s in (R.choices(v, k=len(v)) for _ in range(n)))
    return m[int(.025 * n)], m[int(.975 * n)]


def mostrar(nome: str, rs: list[dict], t: float) -> None:
    m, (lo, hi) = medir(rs, t), ic(rs, t)
    print(f"  {t:.2f} {nome:12s} age em {m['age']:6.1%} | acerta {m['acerto']:.1%} [{lo:.1%}; {hi:.1%}] | "
          f"ferramenta errada {m['errada']:.1%} do total | n={m['n']}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("modelo")
    p.add_argument("--relatar")
    p.add_argument("--corte", type=float)
    a = p.parse_args(argv)
    if a.relatar and a.corte is None:
        p.error("--relatar precisa de --corte")
    if a.relatar:
        rs = ler(a.modelo, a.relatar)
        for t in (ANTIGO, a.corte):
            mostrar(a.relatar, rs, t)
        return
    from analise_nenhuma_limite import metade
    from lumi_decision.harness import metatool_metade

    testes = {"bfcl": [r for r in ler(a.modelo, "bfcl") if metade(r["group_id"]) == "A"],
              "metatool": [r for r in ler(a.modelo, "metatool") if metatool_metade(r["group_id"]) == "a"],
              "pedidos_pt": ler(a.modelo, "pedidos_pt_a")}
    t = escolher(testes)
    print(f"{a.modelo}, metade A: menor corte com {ALVO:.0%} em cada teste = {t}")
    for x in sorted({.5, .7, .8, ANTIGO, .9, .95, .97, .99, *([t] if t else [])}):
        for nome, rs in testes.items():
            mostrar(nome, rs, x)
    for nome, rs in testes.items():
        print(f"  sozinho, {nome}: {escolher({nome: rs})}")
    print("corte que fica:", max(t or ANTIGO, ANTIGO), "" if t else "(nenhum passou)")


if __name__ == "__main__":
    main()
