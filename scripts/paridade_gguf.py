"""O GGUF responde igual ao modelo do cluster?

1) no cluster: python scripts/paridade_gguf.py exportar --run runs/h17_X_bfcl --run runs/h17_X_metatool --n 150 --out arq.jsonl
   grava, de cada run, n linhas sorteadas (fixas) com o prompt em texto, os tokens, as letras e as probabilidades de lá.
2) no PC: PYTHONPATH=src python3 scripts/paridade_gguf.py comparar --arq arq.jsonl --model X.gguf --server-bin llama-server
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def exportar(a):
    from transformers import AutoTokenizer

    from lumi_decision.data import load_cases
    from lumi_decision.prompts import candidate_tokens, load_template, order_options, render

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    tokenize = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    tpl, out = load_template(Path(a.template)), []
    for run in a.run:
        ls = [json.loads(x) for x in open(Path(run) / "predicoes.jsonl", encoding="utf-8")]
        ls.sort(key=lambda r: hashlib.sha256(f"paridade:{r['case_id']}:{r['group_id']}:{r['order']}".encode()).hexdigest())
        fonte = ls[0]["source"]
        # os testes em português carregam por metade, e o run guarda só o nome sem ela
        carga = f"{fonte}_{Path(run).name[-1]}" if fonte in ("pedidos_pt", "agentes_pt") else fonte
        casos = {(c.id, c.group_id): c for c in load_cases(carga)}  # no MetaTool, a confiabilidade repete o id
        for r in ls[: a.n]:
            c = casos[r["case_id"], r["group_id"]]
            ops = order_options(c, r["order"])
            p = render(tpl, c, ops)
            ids, cands = candidate_tokens(tokenize, p, len(ops))
            if hashlib.sha1(json.dumps(ids).encode()).hexdigest() != r["prompt_sha1"]:
                raise SystemExit(f"prompt diferente do run: {c.id}")
            out.append({"id": f"{c.id}|{r['order']}", "fonte": f"{fonte}:{c.family}" if fonte == "metatool" else fonte, "gold": r["gold"], "prompt": p, "ids": list(ids),
                        "cands": list(cands), "opcoes": [o[0] for o in ops], "probs": [r["probs"][o[0]] for o in ops]})
    Path(a.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    print(f"{len(out)} linhas -> {a.out}; maior prompt {max(len(x['ids']) for x in out)} tokens")


def comparar(a):
    from lumi_decision.backends.llamacpp import LlamaCppBackend

    ls = [json.loads(x) for x in open(a.arq, encoding="utf-8")]
    b = LlamaCppBackend(a.model, a.server_bin, ctx=a.ctx)
    res = []
    try:
        b.readout(ls[0]["ids"], ls[0]["cands"])  # aquece, fora da conta do tempo
        for x in ls:
            lp, info = b.readout(x["ids"], x["cands"])
            m = max(lp)
            w = [math.exp(v - m) for v in lp]
            q = [v / sum(w) for v in w]
            i, j = (max(range(len(p)), key=p.__getitem__) for p in (x["probs"], q))
            res.append({"fonte": x["fonte"], "igual": i == j, "tok": b.tokenize(x["prompt"]) == x["ids"],
                        "dif": max(abs(s - t) for s, t in zip(x["probs"], q)), "ms": info["latency_ms"],
                        "la": x["opcoes"][i] == x["gold"], "aqui": x["opcoes"][j] == x["gold"],
                        "margem": x["probs"][i] - sorted(x["probs"])[-2], "id": x["id"]})
    finally:
        b.close()
    for f in sorted({r["fonte"] for r in res}):
        v = [r for r in res if r["fonte"] == f]
        n, d, ms = len(v), sorted(r["dif"] for r in v), sorted(r["ms"] for r in v)
        print(f"{f}: n={n} | mesma escolha {100*sum(r['igual'] for r in v)/n:.1f}% | mesmos tokens {100*sum(r['tok'] for r in v)/n:.1f}% | "
              f"acerto cluster {100*sum(r['la'] for r in v)/n:.1f} e aqui {100*sum(r['aqui'] for r in v)/n:.1f} | "
              f"diferença de probabilidade: mediana {d[n//2]:.4f}, p95 {d[int(.95*n)]:.4f} | tempo mediano {ms[n//2]:.0f} ms, p95 {ms[int(.95*n)]:.0f}")
    for r in res:
        if not r["igual"]:
            print(f"  mudou: {r['id']} (margem no cluster {r['margem']:.3f}, diferença {r['dif']:.3f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    e = s.add_parser("exportar")
    e.add_argument("--run", action="append", required=True)
    e.add_argument("--n", type=int, default=150)
    e.add_argument("--tokenizer", required=True)
    e.add_argument("--template", default="artifacts/lumi/chat_template.jinja")
    e.add_argument("--out", required=True)
    c = s.add_parser("comparar")
    c.add_argument("--arq", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--server-bin", required=True)
    c.add_argument("--ctx", type=int, default=8192)
    a = p.parse_args()
    {"exportar": exportar, "comparar": comparar}[a.cmd](a)
