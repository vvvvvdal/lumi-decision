"""Pedidos diretos x indiretos em português: acerto, quanto diz "nenhuma" e diferenças pareadas por intenção.

Lê `runs/h17_<modelo>_pedidos_pt_<metade>/predicoes.jsonl` (2 ordens). "nome=m1,m2,m3" faz a média de sementes.
Uso: python3 scripts/analise_pedidos_pt.py --metade a --erros lumi H22=lumi_h22_prova,lumi_h22_prova_s1
O primeiro modelo é a base das comparações.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

FAMILIAS = ("direto", "indireto", "sem_certa_direto", "sem_certa_indireto", "perto", "longe")


def ler(m, metade, teste="pedidos_pt"):
    return [json.loads(x) for x in (Path("runs") / f"h17_{m}_{teste}_{metade}" / "predicoes.jsonl").open(encoding="utf-8")]


def por_grupo(rs, fam, f):
    d = defaultdict(list)
    for r in rs:
        if r["family"] == fam:
            d[r["group_id"]].append(float(f(r)))
    return {g: 100 * sum(v) / len(v) for g, v in d.items()}


def ic(v, n=4000):
    rng = random.Random(0)
    b = sorted(sum(rng.choices(v, k=len(v))) / len(v) for _ in range(n))
    return f"{sum(v) / len(v):+.1f} [{b[int(.025 * n)]:+.1f}; {b[int(.975 * n)]:+.1f}]"


def dif(a, b):
    assert set(a) == set(b)
    return ic([a[g] - b[g] for g in sorted(a)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modelos", nargs="+")
    p.add_argument("--metade", choices=["a", "b"], default="a")
    p.add_argument("--teste", choices=["pedidos_pt", "agentes_pt"], default="pedidos_pt")
    p.add_argument("--erros", action="store_true", help="lista os indiretos que o último modelo erra")
    a = p.parse_args()
    acerto, recusa = (lambda r: r["pred"] == r["gold"]), (lambda r: r["pred"] == "nenhuma")
    R = {}
    for x in a.modelos:
        nome, _, ms = x.partition("=")
        R[nome] = [r for m in (ms or nome).split(",") for r in ler(m, a.metade, a.teste)]
    print("acerto (%)".ljust(16), *(f.rjust(19) for f in FAMILIAS))
    for n, rs in R.items():
        print(n.ljust(16), *(f"{sum(v := list(por_grupo(rs, f, acerto).values())) / len(v):19.1f}" for f in FAMILIAS))
    def melhor(r):  # a ferramenta mais provável, sem contar o "nenhuma"
        return max((k for k in r["probs"] if k != "nenhuma"), key=r["probs"].get)

    print("\ncerta em 1º entre as ferramentas, sem contar o 'nenhuma' (direto / indireto):")
    for n, rs in R.items():
        v = [por_grupo(rs, f, lambda r: melhor(r) == r["gold"]) for f in ("direto", "indireto")]
        print(n.ljust(16), " / ".join(f"{sum(d.values()) / len(d):.1f}" for d in v))
    base = next(iter(R))
    for n, rs in R.items():
        di, ind = por_grupo(rs, "direto", acerto), por_grupo(rs, "indireto", acerto)
        er = [r for r in rs if r["family"] == "indireto" and not acerto(r)]
        print(f"\n{n}: direto - indireto {dif(di, ind)} | erros nos indiretos que são 'nenhuma': "
              f"{sum(map(recusa, er))}/{len(er)}, com confiança >= 85%: {sum(max(r['probs'].values()) >= .85 for r in er)}")
        if n != base:
            for f in ("direto", "indireto"):
                print(f"   acerto no {f}, contra {base}: {dif(por_grupo(rs, f, acerto), por_grupo(R[base], f, acerto))}")
                print(f"   diz 'nenhuma' no {f}, contra {base}: "
                      f"{dif(por_grupo(rs, f, recusa), por_grupo(R[base], f, recusa))}")
    if a.erros:
        d = defaultdict(list)
        for r in R[n]:
            if r["family"] == "indireto" and not acerto(r):
                d[r["case_id"]].append(r["pred"])
        tot = sum(r["family"] == "indireto" for r in R[n]) / len({r["case_id"] for r in R[n] if r["family"] == "indireto"})
        print(f"\nIndiretos que {n} erra (vezes em {tot:.0f}):")
        for c, v in sorted(d.items(), key=lambda x: -len(x[1])):
            print(f"  {len(v)} {c.split(':', 1)[1]} -> {', '.join(sorted(set(v)))}")


if __name__ == "__main__":
    main()
