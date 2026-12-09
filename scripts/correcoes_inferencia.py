"""Fase 0c: quanto do erro some só com correção na inferência, sem treinar?

Sobre predições que já existem (as 2 ordens, canonical e reversed), compara:
- `original`: como saiu;
- `media_ordens`: média das probabilidades das 2 ordens (custo ×2 na inferência);
- `pride2`: tira o viés de posição das letras, no estilo PriDe (arXiv 2309.03882), estimado no conjunto de ajuste.
  Com só 2 ordens (uma é a outra invertida) dá para estimar a parte do viés que difere entre a posição i e a n−1−i;
  a parte simétrica (ex.: preferir o meio) não aparece. Custo ×1 na inferência;
- `vies_nenhuma`: soma um viés b ao logit da opção "nenhuma" (ou `no_tool`), com b escolhido no conjunto de ajuste
  pela acurácia;
- `pride2+vies`: as duas juntas.

Conjunto de ajuste: o `calib` da rodada, quando existe (`NOME=dev.jsonl,calib.jsonl`); senão, metade dos casos do
próprio arquivo, sorteada por hash do caso, e as métricas saem só da outra metade (inclusive as do `original`).

Uso (no cluster, sem GPU): python scripts/correcoes_inferencia.py --out analises/fase0_correcoes.md
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parent / "analise_h17.py"
_s = importlib.util.spec_from_file_location("analise_h17", _p)
a17 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(a17)

NENHUMAS = ("nenhuma", "no_tool")
PADRAO = [
    "lumi_bfcl=runs/h17_lumi_bfcl/predicoes.jsonl",
    "lumi_h4_bfcl=runs/h17_lumi_h4_bfcl/predicoes.jsonl",
    "qwen3_4b_bfcl=runs/h17_qwen3_4b_bfcl/predicoes.jsonl",
    "gemma4_e4b_bfcl=runs/h17_gemma4_e4b_bfcl/predicoes.jsonl",
    "h4_log_felhen=runs/h4_log_felhen_dev/predicoes.jsonl,runs/h4_log_felhen_calib/predicoes.jsonl",
    "h4_log_telepatia=runs/h4_log_telepatia_dev/predicoes.jsonl,runs/h4_log_telepatia_calib/predicoes.jsonl",
    "h4_log_traces=runs/h4_log_traces_dev/predicoes.jsonl,runs/h4_log_traces_calib/predicoes.jsonl",
]


def metade_ajuste(case_id: str) -> bool:
    return int(hashlib.sha256(f"fase0:{case_id}".encode()).hexdigest(), 16) % 2 == 0


def poucos(rows, n: int) -> list[dict]:
    """Só os n primeiros casos (com todas as ordens) na ordem do hash: ajuste com poucos rótulos (ex.: 25)."""
    ids = sorted({r["case_id"] for r in rows}, key=lambda c: hashlib.sha256(f"fase0n:{c}".encode()).hexdigest())[:n]
    sel = set(ids)
    return [r for r in rows if r["case_id"] in sel]


def _renorm(r: dict, w: dict) -> dict:
    s = sum(w.values())
    p = {k: v / s for k, v in w.items()} if s > 0 else dict(r["probs"])
    return {**r, "probs": p, "pred": max(p, key=p.get)}


def por_caso(rows) -> dict:
    d = defaultdict(dict)
    for r in rows:
        d[r["case_id"]][r["order"]] = r
    return d


def media_ordens(rows) -> list[dict]:
    """Uma linha por caso com as 2 ordens: média das probabilidades por opção."""
    out = []
    for ords in por_caso(rows).values():
        if len(ords) < 2:
            continue
        rs = list(ords.values())
        ids = set.intersection(*(set(r["probs"]) for r in rs))
        out.append(_renorm({**rs[0], "order": "media"}, {i: float(np.mean([r["probs"][i] for r in rs])) for i in ids}))
    return out


def _lp(p: float) -> float:
    return math.log(max(p, 1e-12))


def prior_posicao(rows) -> dict:
    """log-prior por (nº de opções, posição), centrado em zero para cada nº de opções: média, nos casos com as 2
    ordens, de log p(opção na posição i) − média das 2 ordens de log p(opção)."""
    acc = defaultdict(list)
    for ords in por_caso(rows).values():
        if len(ords) < 2 or any("presented" not in r for r in ords.values()):
            continue
        for r in ords.values():
            n = len(r["presented"])
            for pos, i in enumerate(r["presented"]):
                if i not in r["probs"]:
                    continue
                m = np.mean([_lp(o["probs"].get(i, 0.0)) for o in ords.values()])
                acc[(n, pos)].append(_lp(r["probs"][i]) - m)
    pri = {k: float(np.mean(v)) for k, v in acc.items()}
    for n in {k[0] for k in pri}:
        ks = [k for k in pri if k[0] == n]
        mu = float(np.mean([pri[k] for k in ks]))
        for k in ks:
            pri[k] -= mu
    return pri


def tirar_prior(rows, pri: dict) -> list[dict]:
    out = []
    for r in rows:
        pres = r.get("presented") or []
        if not pres:
            out.append(r)
            continue
        n = len(pres)
        out.append(_renorm(r, {i: r["probs"][i] * math.exp(-pri.get((n, pos), 0.0))
                               for pos, i in enumerate(pres) if i in r["probs"]}))
    return out


def alvo_nenhuma(rows) -> str | None:
    for a in NENHUMAS:
        if any(a in r["probs"] for r in rows):
            return a
    return None


def com_vies(rows, b: float, alvo: str) -> list[dict]:
    return [_renorm(r, {i: p * (math.exp(b) if i == alvo else 1.0) for i, p in r["probs"].items()})
            if alvo in r["probs"] else r for r in rows]


def acuracia(rows) -> float:
    return float(np.mean([r["pred"] == r["gold"] for r in rows])) if rows else float("nan")


GRADE = tuple(round(x, 2) for x in np.arange(-3.0, 3.01, 0.25))


def ajustar_vies(rows, alvo: str, grade=GRADE) -> float:
    """O b da grade com maior acurácia; no empate, o de menor |b|."""
    return max(grade, key=lambda b: (round(acuracia(com_vies(rows, b, alvo)), 6), -abs(b)))


def avaliar(rows_ajuste, rows_aval) -> list[tuple[str, list[dict], str]]:
    """(método, linhas avaliadas, nota) para cada correção."""
    pri = prior_posicao(rows_ajuste)
    out = [("original", rows_aval, ""), ("media_ordens", media_ordens(rows_aval), "custo ×2"),
           ("pride2", tirar_prior(rows_aval, pri), f"{len(pri)} posições")]
    alvo = alvo_nenhuma(rows_ajuste)
    if alvo:
        b = ajustar_vies(rows_ajuste, alvo)
        out.append(("vies_nenhuma", com_vies(rows_aval, b, alvo), f"b = {b:+.2f}"))
        b2 = ajustar_vies(tirar_prior(rows_ajuste, pri), alvo)
        out.append(("pride2+vies", com_vies(tirar_prior(rows_aval, pri), b2, alvo), f"b = {b2:+.2f}"))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("pares", nargs="*", default=PADRAO, help="NOME=dev.jsonl[,calib.jsonl]")
    p.add_argument("--n-ajuste", type=int, default=0, help="usa só n casos do conjunto de ajuste (0 = todos)")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    L = ["# Fase 0c: correções na inferência, sem treino"
         + (f" (ajuste com {a.n_ajuste} casos)" if a.n_ajuste > 0 else ""), "",
         "| rodada | método | nota | n | acurácia | ECE | viés de ordem | acerto com função | acerto quando é \"nenhuma\" "
         "| diz \"nenhuma\" sem ser |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for par in a.pares:
        nome, arqs = par.split("=", 1)
        caminhos = [Path(x) for x in arqs.split(",")]
        if not all(c.exists() for c in caminhos):
            L.append(f"| {nome} | — | falta {', '.join(str(c) for c in caminhos if not c.exists())} | | | | | | | |")
            continue
        dev = a17.carregar(caminhos[0])
        if len(caminhos) > 1:
            ajuste, aval = a17.carregar(caminhos[1]), dev
        else:
            ajuste = [r for r in dev if metade_ajuste(r["case_id"])]
            aval = [r for r in dev if not metade_ajuste(r["case_id"])]
        if a.n_ajuste > 0:
            ajuste = poucos(ajuste, a.n_ajuste)
        for met, rows, nota in avaliar(ajuste, aval):
            m = a17.medir(rows)
            alvo = alvo_nenhuma(rows)
            if alvo:
                sn = a17.separar_nenhuma([{**r, "gold": r["gold"] if r["gold"] != alvo else a17.NENHUMA,
                                           "pred": r["pred"] if r["pred"] != alvo else a17.NENHUMA} for r in rows])
                extra = f"{a17.fmt(sn['acc_com'], True)} | {a17.fmt(sn['acc_nenhuma'], True)} | {a17.fmt(sn['nenhuma_falsa'], True)}"
            else:
                extra = "— | — | —"
            L.append(f"| {nome} | {met} | {nota} | {m['n']} | {a17.fmt(m['acc'], True)} | {a17.fmt(m['ece'])} | "
                     f"{a17.fmt(m['vies_ordem'], True)} | {extra} |")
    L += ["", "Sem `calib`, o ajuste usa metade dos casos (hash) e tudo é medido na outra metade, então os números do",
          "`original` aqui diferem um pouco dos publicados. Na `media_ordens` não existe viés de ordem (uma linha por caso)."]
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
