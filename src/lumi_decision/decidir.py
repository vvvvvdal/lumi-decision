"""Decide qual ferramenta usar para um pedido, com o Lumi decision em GGUF no PC (llama.cpp).

No Python:
    with Decisor("modelo.gguf", "llama-server") as d:
        r = d.decidir("Marca dentista amanhã às 15h", ferramentas)
        # {"ferramenta": "criar_evento", "confianca": 0.97, "executar": True, "probs": {...}, "ms": 160}

No terminal (sem o pedido, abre um modo de conversa; o modelo só carrega uma vez):
    python -m lumi_decision.decidir --ferramentas ferramentas.json "Marca dentista amanhã às 15h"

`ferramentas`: lista de {"name", "description"}, ou no formato de tools da OpenAI. O prompt é o mesmo do treino.
O modelo escolhe a ferramenta; não preenche os argumentos. `executar` é False quando a resposta é "nenhuma" ou a
confiança fica abaixo de `minimo`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from .harness import NENHUMA, PERGUNTA_BFCL, _descricao, _estado
from .prompts import LETTERS, candidate_tokens, compilar_template, render
from .schema import Case

# Menor valor com pelo menos 90% de acerto ao escolher ferramenta em cada teste (BFCL, MetaTool e pedidos_pt, metade A), no
# modelo final (H27, semente 0). Conta em scripts/analise_corte.py. Só em português, 0.60 já dava 90% na metade A.
MINIMO = 0.99
PERGUNTA_SEM_NENHUMA = "Qual função o assistente deve chamar para atender este pedido?"


def ler_ferramentas(ferramentas: list[dict]) -> list[tuple[str, str]]:
    """[(nome, descrição do menu)]. Aceita {"name", "description"} e {"type": "function", "function": {...}}."""
    fs = [f.get("function", f) if isinstance(f, dict) else None for f in ferramentas]
    if not fs or any(not isinstance(f, dict) or not str(f.get("name") or "").strip() for f in fs):
        raise ValueError('cada ferramenta precisa de "name" (e, de preferência, "description")')
    nomes = [f["name"] for f in fs]
    if len(set(nomes)) != len(nomes) or NENHUMA[0] in nomes:
        raise ValueError(f'nomes repetidos, ou uma ferramenta chamada "{NENHUMA[0]}"')
    return [(f["name"], _descricao(f)) for f in fs]


def montar_caso(pedido: str | list[dict], ferramentas: list[dict], com_nenhuma: bool = True) -> Case:
    msgs = [{"role": "user", "content": pedido}] if isinstance(pedido, str) else pedido
    if not msgs or not any(str(m.get("content") or "").strip() for m in msgs):
        raise ValueError("pedido vazio")
    ops = ler_ferramentas(ferramentas) + ([NENHUMA] if com_nenhuma else [])
    if not 2 <= len(ops) <= len(LETTERS):
        raise ValueError(f"{len(ops)} opções no menu (de 2 a {len(LETTERS)}, contando a \"nenhuma\")")
    return Case(id="decidir", group_id="decidir", source="uso", family="uso", split="uso", held_out=False,
                qtype="choice", state=_estado([msgs]),
                question=PERGUNTA_BFCL if com_nenhuma else PERGUNTA_SEM_NENHUMA, options=ops, gold=ops[0][0])


class Decisor:
    def __init__(self, modelo: str | None = None, servidor: str | None = None, url: str | None = None,
                 minimo: float = MINIMO, backend=None, **kw):
        if not 0 <= minimo <= 1:
            raise ValueError("minimo vai de 0 a 1")
        if backend is None:
            from .backends.llamacpp import LlamaCppBackend

            backend = LlamaCppBackend(modelo, servidor, url=url, **kw)
        self.b, self.minimo = backend, minimo
        self.template = compilar_template(backend.props["chat_template"])  # o template vem dentro do GGUF

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.b.close()

    def decidir(self, pedido: str | list[dict], ferramentas: list[dict], com_nenhuma: bool = True) -> dict:
        caso = montar_caso(pedido, ferramentas, com_nenhuma)
        ids, cands = candidate_tokens(self.b.tokenize, render(self.template, caso, caso.options), len(caso.options))
        lps, info = self.b.readout(ids, cands)
        m = max(lps)
        w = [math.exp(x - m) for x in lps]
        probs = dict(sorted(((o[0], v / sum(w)) for o, v in zip(caso.options, w)), key=lambda x: -x[1]))
        nome, conf = next(iter(probs.items()))
        return {"ferramenta": nome, "confianca": conf, "executar": nome != NENHUMA[0] and conf >= self.minimo,
                "probs": probs, "ms": round(info["latency_ms"])}


def texto(r: dict, minimo: float) -> str:
    aviso = ("nenhuma ferramenta serve" if r["ferramenta"] == NENHUMA[0] else
             "pode executar" if r["executar"] else f"NÃO execute sozinho (abaixo de {minimo:.0%}); confirme antes")
    outras = ", ".join(f"{k} {v:.0%}" for k, v in list(r["probs"].items())[1:3])
    return f"{r['ferramenta']}  ({math.floor(r['confianca'] * 1000) / 10:.1f}%) -> {aviso}\n  depois: {outras}  | {r['ms']} ms"


def main(argv=None):
    p = argparse.ArgumentParser(prog="lumi-decidir", description="Qual ferramenta usar para um pedido (Lumi decision)")
    p.add_argument("pedido", nargs="?", help="sem ele, abre o modo de conversa")
    p.add_argument("-f", "--ferramentas", type=Path, required=True, help="JSON com a lista de ferramentas")
    p.add_argument("--modelo", default=os.environ.get("LUMI_GGUF"))
    p.add_argument("--servidor", default=os.environ.get("LUMI_LLAMA_SERVER"), help="caminho do llama-server")
    p.add_argument("--url", help="usa um llama-server já aberto")
    p.add_argument("--minimo", type=float, default=MINIMO, help="confiança mínima para executar sozinho")
    p.add_argument("--sem-nenhuma", action="store_true", help='tira a opção "nenhuma" do menu')
    p.add_argument("--json", action="store_true", help="resposta em JSON, uma por linha")
    a = p.parse_args(argv)
    fs = json.loads(a.ferramentas.read_text(encoding="utf-8"))
    ler_ferramentas(fs)  # erro no arquivo aparece antes de carregar o modelo
    mostra = lambda r: print(json.dumps(r, ensure_ascii=False) if a.json else texto(r, a.minimo), flush=True)  # noqa: E731
    with Decisor(a.modelo, a.servidor, a.url, a.minimo) as d:
        if a.pedido is not None:
            mostra(d.decidir(a.pedido, fs, not a.sem_nenhuma))
            return
        while True:
            try:
                q = input("pedido> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if q in ("", "sair"):
                return
            mostra(d.decidir(q, fs, not a.sem_nenhuma))


if __name__ == "__main__":
    main()
