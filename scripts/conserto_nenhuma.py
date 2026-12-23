"""Conserto da recusa sem treino: textos da pergunta e da "nenhuma" x limite para a "nenhuma" ganhar (llama.cpp).

Uso: python3 scripts/conserto_nenhuma.py --model X.gguf --server-bin llama-server --out saida.jsonl [--metade a] [--textos V0,V3]
"""

import argparse
import json
import math
from pathlib import Path

from lumi_decision.backends.llamacpp import LlamaCppBackend
from lumi_decision.harness import NENHUMA, PERGUNTA_BFCL, pedidos_pt_cases
from lumi_decision.prompts import candidate_tokens, compilar_template, order_options, render

AJUDA = ('Qual função ajuda o assistente a atender este pedido, mesmo que o usuário não peça a ação diretamente? '
         'Se nenhuma das funções ajudar, escolha a opção "nenhuma".')
INDIRETO = ('O usuário pode pedir de forma indireta, só contando a situação ou fazendo uma pergunta. ' + PERGUNTA_BFCL)
NADA_AJUDA = "Nenhuma: nenhuma das funções ajuda, nem indiretamente."
SEM_RELACAO = "Nenhuma: o pedido não tem relação com nenhuma das funções."
TEXTOS = {"V0": (PERGUNTA_BFCL, NENHUMA[1]), "V1": (AJUDA, NENHUMA[1]), "V2": (PERGUNTA_BFCL, NADA_AJUDA),
          "V3": (AJUDA, NADA_AJUDA), "V4": (INDIRETO, NENHUMA[1]), "V5": (AJUDA, SEM_RELACAO)}
LIMITES = (0, .5, .6, .7, .8, .9, .95, .98, .99)  # 0 = a mais provável ganha
SEM = ("sem_certa_direto", "sem_certa_indireto", "perto", "longe")


def escolha(probs, t):
    if not t:
        return max(probs, key=probs.get)
    return "nenhuma" if probs["nenhuma"] >= t else max((k for k in probs if k != "nenhuma"), key=probs.get)


def resumo(rs, t):
    ac = {}
    for f in ("direto", "indireto", *SEM):
        v = [escolha(r["probs"], t) == r["gold"] for r in rs if r["family"] == f]
        ac[f] = 100 * sum(v) / len(v)
    return ac["direto"], ac["indireto"], sum(ac[f] for f in SEM) / 4, ac


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--server-bin", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--metade", choices=["a", "b"], default="a")
    p.add_argument("--textos", default=",".join(TEXTOS))
    a = p.parse_args()
    b, base = LlamaCppBackend(a.model, a.server_bin), None
    try:
        tpl = compilar_template(b.props["chat_template"])
        with a.out.open("w", encoding="utf-8") as f:
            for nome in a.textos.split(","):
                pergunta, nen = TEXTOS[nome]
                rs = []
                for c in pedidos_pt_cases(metade=a.metade):
                    c.question, c.options = pergunta, c.options[:-1] + [(NENHUMA[0], nen)]
                    for ordem in ("canonical", "reversed"):
                        ops = order_options(c, ordem)
                        lps, _ = b.readout(*candidate_tokens(b.tokenize, render(tpl, c, ops), len(ops)))
                        w = [math.exp(x - max(lps)) for x in lps]
                        rs.append({"texto": nome, "case_id": c.id, "group_id": c.group_id, "family": c.family,
                                   "order": ordem, "gold": c.gold, "probs": {o[0]: x / sum(w) for o, x in zip(ops, w)}})
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
                base = base or resumo(rs, 0)
                for t in LIMITES:
                    d, i, s, _ = resumo(rs, t)
                    ok = "ok" if d >= base[0] and s >= base[2] - 2 else ""
                    print(f"{nome} limite {t:<4} direto {d:5.1f} indireto {i:5.1f} nenhuma serve {s:5.1f} {ok}", flush=True)
    finally:
        b.close()


if __name__ == "__main__":
    main()
