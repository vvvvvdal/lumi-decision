"""Limite de confiança para o "nenhuma", escolhido sem olhar o teste.

Regra de uso (sem treino): se a decisão é "nenhuma" com confiança abaixo do limite, o modelo passa adiante em vez de
recusar. O dev do BFCL é dividido por hash do grupo em duas metades. Na A, escolho o MENOR limite da grade que deixa
o "diz nenhuma sem ser" em até `--alvo` (regra fixada antes); na B, reporto o resultado. Só biblioteca padrão.

Uso: python3 scripts/analise_nenhuma_limite.py lumi_h22_prova lumi_h22_prova_s1 ... [--fonte bfcl] [--alvo 0.015]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

NENHUMA = "nenhuma"
SAL = "nenhuma-limite-v1"
GRADE = [0.0] + [round(0.5 + 0.05 * i, 2) for i in range(10)]  # 0 = sem limite; 0,50 ... 0,95


def metade(group_id: str) -> str:
    return "A" if int(hashlib.sha256(f"{SAL}:{group_id}".encode()).hexdigest()[:8], 16) % 2 == 0 else "B"


def decidir(r: dict, limite: float) -> str:
    if r["pred"] == NENHUMA and r["probs"].get(NENHUMA, 0.0) < limite:
        return "passa"
    return r["pred"]


def medir(linhas: list[dict], limite: float) -> dict:
    com = [r for r in linhas if r["gold"] != NENHUMA]
    sem = [r for r in linhas if r["gold"] == NENHUMA]
    d = {id(r): decidir(r, limite) for r in linhas}
    return {"limite": limite,
            "nenhuma_sem_ser": sum(d[id(r)] == NENHUMA for r in com) / max(len(com), 1),
            "acerta_nenhuma": sum(d[id(r)] == NENHUMA for r in sem) / max(len(sem), 1),
            "passa_adiante": sum(d[id(r)] == "passa" for r in linhas) / max(len(linhas), 1),
            "acerto_decididos": (sum(d[id(r)] == r["gold"] for r in linhas if d[id(r)] != "passa")
                                 / max(sum(d[id(r)] != "passa" for r in linhas), 1))}


def escolher(linhas: list[dict], alvo: float) -> float | None:
    for t in GRADE:
        if medir(linhas, t)["nenhuma_sem_ser"] <= alvo:
            return t
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("modelos", nargs="+")
    p.add_argument("--runs", default="runs")
    p.add_argument("--fonte", default="bfcl")
    p.add_argument("--alvo", type=float, default=0.015)
    a = p.parse_args(argv)
    print(f"Regra: menor limite da grade com 'nenhuma sem ser' <= {a.alvo:.1%} na metade A; reportado na B.\n")
    print("| modelo | limite (A) | B sem limite: nenhuma sem ser | B: nenhuma sem ser | B: acerta nenhuma "
          "(sem → com) | B: passa adiante | B: acerto dos decididos |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in a.modelos:
        linhas = [json.loads(x) for x in Path(a.runs, f"h17_{m}_{a.fonte}", "predicoes.jsonl").read_text().splitlines()]
        A = [r for r in linhas if metade(r["group_id"]) == "A"]
        B = [r for r in linhas if metade(r["group_id"]) == "B"]
        t = escolher(A, a.alvo)
        b0 = medir(B, 0.0)
        if t is None:
            print(f"| {m} | nenhum serve | {b0['nenhuma_sem_ser']:.1%} | — | — | — | — |")
            continue
        bt = medir(B, t)
        print(f"| {m} | {t:.2f} | {b0['nenhuma_sem_ser']:.1%} | {bt['nenhuma_sem_ser']:.1%} | "
              f"{b0['acerta_nenhuma']:.1%} → {bt['acerta_nenhuma']:.1%} | {bt['passa_adiante']:.1%} | "
              f"{b0['acerto_decididos']:.1%} → {bt['acerto_decididos']:.1%} |")


if __name__ == "__main__":
    main()
