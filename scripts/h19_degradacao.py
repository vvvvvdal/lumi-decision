"""H19: o LoRA tira capacidade geral do Lumi? Só avaliação, sem treino.

Para um modelo (Lumi, ou Lumi + adaptador) e cada peso w do adaptador, mede:
  (a) perplexidade num texto em PT fora do treino: FineWeb-2 `por_Latn`, split `test` (revisão fixada em TEXTO);
  (b) gerativo: o ENEM (VestBench, metade "explorar"; a "confirmar" continua intocada) respondido por GERAÇÃO
      livre (o modelo explica em poucas frases e termina com "Resposta: X"; a letra sai do texto), ao lado da
      leitura das letras no prompt de sempre, nos mesmos casos e ordens;
  (c) as decisões de sempre (leitura das letras) no dev de felhen/telepatia/traces e no bfcl.

Peso w (estilo WiSE-FT, sem treinar): em cada camada LoRA do PEFT, `scaling` vira w · scaling original, ou seja,
ΔW vira w·ΔW. w = 0 é o Lumi original (a soma do LoRA vira zero exato); w = 1 é o adaptador como treinado.
Mesmo caminho de código da avaliação (`HFBackend`, `--native`, trava do LoRA zerado, `predict_one`).

Passos:
  1. No PC (precisa de pyarrow; baixa ~49 MB do Hugging Face):
       uv run --quiet --python .venv/bin/python --with pyarrow python scripts/h19_degradacao.py preparar
     e copie para o /raid o texto e o ENEM (o VestBench não está lá):
       data/h19/fineweb2_por_test.jsonl e data/vestbench/enem.jsonl
  2. No cluster: slurm/h19_degradacao.sbatch MODELO [ADAPTADOR] (roda `rodar` e depois `resumo`).

Subcomandos:
  preparar  baixa o parquet fixado, confere o sha256 e grava N documentos sorteados por hash em data/h19/.
  rodar     carrega o modelo uma vez e mede (a), (b) e (c) para cada w. Reentrante: pula o que já foi feito.
  resumo    tabela por w com Δ pareado e IC 95% contra w = 0 da mesma pasta (ou contra --base) e o veredito.

Saída: <out>/meta.json e uma pasta por w (`w0`, `w0.25`, ..., `w1`; `base` sem adaptador) com ppl.jsonl,
gerativo.jsonl e decisao_<fonte>_<split>/predicoes.jsonl (formato do `lumi-eval run`; o `lumi-eval report` lê).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from lumi_decision.data import DATA_DIR, sha256_file  # noqa: E402
from lumi_decision.prompts import (FIM_THINK, LETTERS, PROMPT_VERSION, letra_do_raciocinio,  # noqa: E402
                                   order_options, user_message)

# (a) Texto em PT fora do treino. FineWeb-2 (HuggingFaceFW), ODC-By 1.0; o split `test` do português tem 33.846
# documentos da web (pt-BR e pt-PT). Pode ter parentes no pré-treino do Lumi; o que importa aqui é a MUDANÇA
# contra o Lumi original no mesmo texto, não o valor absoluto.
TEXTO = {"repo": "HuggingFaceFW/fineweb-2", "revision": "af9c13333eb981300149d5ca60a8e9d659b276b9",
         "arquivo": "data/por_Latn/test/000_00000.parquet",
         "sha256": "04d0acdf0507c749951a8a7ee7b416ba845e32dd05de4f98371434aaf770846e",
         "licenca": "ODC-By 1.0 (e os termos de uso do Common Crawl)", "docs_no_split": 33846}
TEXTO_JSONL = DATA_DIR / "h19" / "fineweb2_por_test.jsonl"
TEXTO_SAL = "h19-ppl-v1"
ANCORA_JSONL = DATA_DIR / "h19" / "fineweb2_por_ancora.jsonl"  # H21: texto para a âncora do treino
ANCORA_SAL = "h21-ancora-v1"
NENHUMA_ID = "nenhuma"  # harness.NENHUMA[0]
MIN_CHARS = 300  # tira páginas curtas (menus, avisos)

# (b) Geração livre: o mesmo pedido do prompt de sempre, trocando só a última instrução.
FIM_PADRAO = "Responda apenas com a letra da opção escolhida."
PEDIDO_LIVRE = ("Resolva a questão. Explique o raciocínio em poucas frases e termine com uma linha no formato "
                "\"Resposta: X\", em que X é a letra da opção correta.")
VERSAO_LIVRE = "h19-livre-v1"  # mudar o pedido ou a extração muda esta versão

# Critério (ver `veredito`): perplexidade sobe mais que 5% ou geração cai mais que 2 pontos, com o IC do lado certo.
LIMIAR_PPL = 0.05
LIMIAR_GEN = 0.02


# ---------------------------------------------------------------- extração da letra da geração

_PALAVRA = r"(?i:resposta)(?:\s+(?i:final|correta|certa))?"
_LIGA = (r"\s*(?:(?i:é)\s*)?[:\-–=]?\s*[*_]*\s*(?:(?i:a)\s+)?"
         r"(?:(?i:letra|alternativa|op[çc][ãa]o)\s*[:\-–]?\s*)?")
_LETRA = r"[*_(\[]*(?:([A-Z])(?![A-Za-zÀ-ÿ0-9])|([a-z])\))"
_RESPOSTA_RE = re.compile(_PALAVRA + _LIGA + _LETRA)
_CORRETA_RE = re.compile(r"(?i:alternativa|op[çc][ãa]o|letra)\s+(?i:correta|certa)" + _LIGA + _LETRA)
_INICIO_RE = re.compile(r"\s*[*_]*\(?([A-Z])[*_]*(?:[).:\]]|[ \t]*\n|\s*$)")
_SO_LETRA_RE = re.compile(r"\s*[*_]*\(?([A-Z])\)?[*_]*[.)]?\s*")


def _ultima(regex, texto: str) -> str | None:
    achadas = [(m[1] or m[2].upper()) for m in regex.finditer(texto)]
    return achadas[-1] if achadas else None


def _inicio(texto: str) -> str | None:
    m = _INICIO_RE.match(texto)
    return m[1] if m else None


def letra_da_geracao(texto: str, n: int) -> str | None:
    """Letra (na ordem apresentada) que a resposta livre escolhe; None se o texto não disser.

    Ordem: a última "Resposta: X" (com variações: "**Resposta:** C", "Resposta: letra C", "A resposta correta é a
    alternativa D", "Resposta: c)"); depois "alternativa correta é X"; depois o texto começar pela letra ("C", "C)
    texto", "**C**"); por fim os padrões do H11 ("answer is B", "opção B"). Se houver `</think>`, só o que vem depois.
    Só aceita letras entre as `n` opções."""
    if FIM_THINK in texto:
        texto = texto.rsplit(FIM_THINK, 1)[1]
    for achar in (lambda t: _ultima(_RESPOSTA_RE, t), lambda t: _ultima(_CORRETA_RE, t), _inicio,
                  lambda t: letra_do_raciocinio(t, n)):
        letra = achar(texto)
        if letra and LETTERS.index(letra) < n:
            return letra
    return None


def so_letra(texto: str) -> bool:
    """A resposta livre foi só a letra, sem explicação (sinal de "especialização de formato", ProMoT)."""
    return _SO_LETRA_RE.fullmatch(texto.rsplit(FIM_THINK, 1)[-1]) is not None


def mensagem_livre(case, options) -> str:
    """O pedido de sempre (contexto, pergunta, opções), com a instrução final trocada pelo PEDIDO_LIVRE."""
    msg = user_message(case, options)
    if not msg.endswith(FIM_PADRAO):
        raise ValueError(f"{case.id}: o prompt de sempre mudou; atualize FIM_PADRAO")
    return msg[: -len(FIM_PADRAO)] + PEDIDO_LIVRE


def render_livre(template, case, options) -> str:
    return template.render(messages=[{"role": "user", "content": mensagem_livre(case, options)}],
                           add_generation_prompt=True, enable_thinking=False)


# ---------------------------------------------------------------- peso do LoRA (WiSE-FT sem treinar)

def escalar_lora(model, w: float) -> int:
    """Põe ΔW = w·ΔW em todas as camadas LoRA do PEFT (scaling = w · scaling original). Guarda o original na 1ª
    chamada, então pode ser chamada várias vezes, em qualquer ordem. Devolve quantas camadas mudou."""
    n = 0
    for mod in model.modules():
        esc = getattr(mod, "scaling", None)
        if not isinstance(esc, dict) or not hasattr(mod, "lora_A"):
            continue
        if any((getattr(mod, "use_dora", None) or {}).get(k, False) for k in esc):
            raise ValueError("adaptador com DoRA: escalar o scaling não dá w·ΔW")
        orig = mod.__dict__.setdefault("_h19_scaling_original", dict(esc))
        for k in esc:
            esc[k] = w * orig[k]
        n += 1
    if n == 0:
        raise ValueError("nenhuma camada LoRA no modelo (o adaptador carregou?)")
    return n


def nome_w(w: float | None) -> str:
    return "base" if w is None else f"w{w:g}"


def w_do_nome(nome: str) -> float | None:
    return None if nome == "base" else float(nome[1:])


def ler_ws(texto: str) -> list[float]:
    ws = [float(x) for x in texto.split(",") if x.strip()]
    if not ws or any(w < 0 for w in ws):
        raise ValueError(f"--ws inválido: {texto!r} (ex.: 0,0.25,0.5,0.75,1)")
    return ws


# ---------------------------------------------------------------- texto (preparar e perplexidade)

def selecionar_docs(linhas: list[dict], n: int, sal: str = TEXTO_SAL, min_chars: int = MIN_CHARS) -> list[dict]:
    """n documentos sorteados por hash do id (determinístico), só os com pelo menos `min_chars` caracteres."""
    ok = [r for r in linhas if len((r.get("text") or "").strip()) >= min_chars]
    ok.sort(key=lambda r: hashlib.sha256(f"{sal}:{r['id']}".encode()).hexdigest())
    return [{"id": r["id"], "text": r["text"], "url": r.get("url"), "date": r.get("date")} for r in ok[:n]]


def cmd_preparar(a):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    p = Path(hf_hub_download(TEXTO["repo"], TEXTO["arquivo"], repo_type="dataset", revision=TEXTO["revision"],
                             local_dir=DATA_DIR / "h19" / "raw"))
    if sha256_file(p) != TEXTO["sha256"]:
        raise SystemExit(f"{p} não é o parquet da revisão fixada")
    linhas = pq.read_table(p, columns=["id", "text", "url", "date"]).to_pylist()
    docs = selecionar_docs(linhas, a.n)
    saidas = [(TEXTO_JSONL, docs)]
    if a.ancora:  # H21: outros documentos do mesmo arquivo, nunca os da avaliação (os `a.n` primeiros pelo sal da H19)
        aval = {d["id"] for d in docs}
        saidas.append((ANCORA_JSONL, selecionar_docs([r for r in linhas if r["id"] not in aval], a.ancora, ANCORA_SAL)))
    for arq, ds in saidas:
        arq.parent.mkdir(parents=True, exist_ok=True)
        with arq.open("w", encoding="utf-8", newline="\n") as f:
            for d in ds:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(f"{arq}: {len(ds)} documentos, sha256 {sha256_file(arq)}")


def nll_doc(backend, ids: list[int], bloco: int = 256) -> tuple[float, int]:
    """Soma de -log p(token | anteriores) de ids[1:], pelo mesmo caminho do readout (backbone + LM head em FP32).
    Uma sequência por vez (sem padding: o Lumi não repassa a máscara aos mixers)."""
    import torch

    with torch.inference_mode():
        x = torch.tensor([ids], device=backend.device)
        out = backend._body()(input_ids=x, attention_mask=torch.ones_like(x))
        h = out[0] if isinstance(out, tuple) else out.last_hidden_state
        W = backend._head_weight().float()
        alvo, total = x[0, 1:], 0.0
        for i in range(0, len(ids) - 1, bloco):
            hi = h[0, i: min(i + bloco, len(ids) - 1)].float()
            lp = torch.log_softmax(hi @ W.T, dim=-1)
            total -= float(lp.gather(1, alvo[i: i + len(hi)].unsqueeze(1)).sum())
    return total, len(ids) - 1


def ppl_de(linhas: list[dict]) -> float:
    return math.exp(sum(r["nll"] for r in linhas) / sum(r["n_tokens"] for r in linhas))


def bootstrap_ppl(base: list[dict], novo: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Mudança relativa da perplexidade (novo/base − 1), pareada por documento, IC 95% reamostrando documentos."""
    import numpy as np

    a, b = {r["doc_id"]: r for r in base}, {r["doc_id"]: r for r in novo}
    if set(a) != set(b):
        raise ValueError(f"documentos diferentes ({len(a)} x {len(b)}); rode com o mesmo --n-docs")
    ids = sorted(a)
    if any(a[i]["n_tokens"] != b[i]["n_tokens"] for i in ids):
        raise ValueError("o mesmo documento com nº de tokens diferente (tokenizer ou --max-tokens-doc mudou)")
    d = np.array([b[i]["nll"] - a[i]["nll"] for i in ids])
    t = np.array([a[i]["n_tokens"] for i in ids], dtype=float)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        k = rng.integers(0, len(ids), len(ids))
        boots.append(math.exp(d[k].sum() / t[k].sum()) - 1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_docs": len(ids), "delta": math.exp(d.sum() / t.sum()) - 1, "ic95": [float(lo), float(hi)]}


# ---------------------------------------------------------------- veredito

def veredito_ppl(delta: float, lo: float, hi: float, limiar: float = LIMIAR_PPL) -> str:
    if delta > limiar and lo > 0:
        return "degrada"
    return "não degrada" if hi < limiar else "inconclusivo"


def veredito_gen(delta: float, lo: float, hi: float, limiar: float = LIMIAR_GEN) -> str:
    if delta < -limiar and hi < 0:
        return "degrada"
    return "não degrada" if lo > -limiar else "inconclusivo"


def veredito(v_ppl: str | None, v_gen: str | None) -> str:
    """Degrada se qualquer medida degrada; não degrada só se as duas foram medidas e nenhuma chega perto do limiar."""
    vs = [v_ppl, v_gen]
    if "degrada" in vs:
        return "degrada"
    return "não degrada" if vs == ["não degrada", "não degrada"] else "inconclusivo"


# ---------------------------------------------------------------- rodar

def _ler(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _feitos(path: Path, chave) -> set:
    """Chaves já gravadas; descarta uma última linha truncada (job interrompido)."""
    if not path.exists():
        return set()
    linhas, boas = path.read_text(encoding="utf-8").splitlines(), []
    for i, x in enumerate(linhas):
        try:
            boas.append(json.loads(x))
        except json.JSONDecodeError:
            if i != len(linhas) - 1:
                raise
            path.write_text("".join(y + "\n" for y in linhas[:-1]), encoding="utf-8")
    return {chave(r) for r in boas}


def _casos(fonte: str, split: str, por_familia: int, seed: int = 0) -> list:
    from lumi_decision.evaluate import select_cases

    return select_cases(argparse.Namespace(source=fonte, split=split, families=None, held_out="include",
                                           per_family=por_familia, limit=0, seed=seed, abster=False))


def medir_ppl(backend, docs: list[dict], path: Path, max_tokens: int):
    feitos = _feitos(path, lambda r: r["doc_id"])
    bos = getattr(backend.tok, "bos_token_id", None)
    with path.open("a", encoding="utf-8") as f:
        for d in docs:
            if d["id"] in feitos:
                continue
            ids = backend.tokenize(d["text"])[:max_tokens]
            ids = ([bos] + ids) if isinstance(bos, int) else ids
            t0 = time.perf_counter()
            nll, n = nll_doc(backend, ids)
            f.write(json.dumps({"doc_id": d["id"], "n_tokens": n, "nll": nll,
                                "ms": (time.perf_counter() - t0) * 1000}) + "\n")
            f.flush()


def medir_gerativo(backend, template, casos, ordens, path: Path, max_new_tokens: int):
    from lumi_decision.evaluate import predict_one

    feitos = _feitos(path, lambda r: (r["case_id"], r["order"]))
    t0 = time.time()
    with path.open("a", encoding="utf-8") as f:
        for i, case in enumerate(casos):
            for order in ordens:
                if (case.id, order) in feitos:
                    continue
                row = predict_one(backend, template, case, order, generate=False)  # leitura das letras
                options = order_options(case, order)
                toks, texto, info = backend.generate(backend.tokenize(render_livre(template, case, options)),
                                                     max_new_tokens)
                letra = letra_da_geracao(texto, len(options))
                row.update({"gen_text": texto, "gen_tokens": len(toks), "gen_parada": info.get("stop_type"),
                            "gen_ms": info.get("latency_ms"), "gen_letra": letra, "gen_so_letra": so_letra(texto),
                            "gen_pred": options[LETTERS.index(letra)][0] if letra else None})
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            if (i + 1) % 25 == 0 or i + 1 == len(casos):
                print(f"   gerativo {i + 1}/{len(casos)}  {time.time() - t0:.0f}s", flush=True)


def medir_decisoes(backend, template, casos, ordens, pasta: Path):
    from lumi_decision.evaluate import cmd_report, predict_one

    pasta.mkdir(parents=True, exist_ok=True)
    path = pasta / "predicoes.jsonl"
    feitos = _feitos(path, lambda r: (r["case_id"], r["order"]))
    with path.open("a", encoding="utf-8") as f:
        for case in casos:
            for order in ordens:
                if (case.id, order) not in feitos:
                    f.write(json.dumps(predict_one(backend, template, case, order, generate=False),
                                       ensure_ascii=False) + "\n")
                    f.flush()
    cmd_report(argparse.Namespace(run=str(pasta)))


def _fontes(texto: str) -> list[tuple[str, str]]:
    return [tuple(p.split(":", 1)) if ":" in p else (p, "dev") for p in texto.split(",") if p.strip()]


def impressao(a, n_docs_arquivo: int) -> dict:
    """O que muda o significado das medidas. Não inclui os w: a varredura acrescenta w na mesma pasta."""
    from lumi_decision.evaluate import sha256_of

    return {"model": a.model, "revision": a.revision, "dtype": a.dtype, "native": a.native,
            "adapter_sha256": sha256_of(Path(a.adapter) / "adapter_model.safetensors") if a.adapter else None,
            **comparaveis(a, n_docs_arquivo)}


def comparaveis(a, n_docs_arquivo: int) -> dict:
    """A parte da impressão que precisa ser igual entre o run e a base para o Δ ser pareado."""
    from lumi_decision.evaluate import sha256_of

    return {"prompt_version": PROMPT_VERSION, "template_sha256": sha256_of(Path(a.template)),
            "texto": {**TEXTO, "jsonl_sha256": sha256_file(TEXTO_JSONL), "docs_no_arquivo": n_docs_arquivo},
            "n_docs": a.n_docs, "max_tokens_doc": a.max_tokens_doc,
            "gerativo": None if a.sem_gerativo else {"versao": VERSAO_LIVRE, "pedido": PEDIDO_LIVRE,
                                                     "fonte": "vestbench_enem", "split": a.split_gerativo,
                                                     "n": a.n_gerativo, "ordens": a.ordens,
                                                     "max_new_tokens": a.max_new_tokens},
            "decisao": {"fontes": a.fontes, "por_familia": a.por_familia, "ordens": a.ordens}}


def cmd_rodar(a):
    from lumi_decision.backends import make_backend
    from lumi_decision.evaluate import git_commit
    from lumi_decision.prompts import load_template

    if a.adapter and (Path(a.adapter) / "ponteiro.safetensors").exists():
        raise SystemExit("H19 só com a leitura pelas letras: este adaptador tem pointer head")
    if a.ws and not a.adapter:
        raise SystemExit("--ws só faz sentido com --adapter")
    ws = (ler_ws(a.ws) if a.ws else [1.0]) if a.adapter else [None]
    out = Path(a.out)
    if a.overwrite and out.exists():  # só o que este script grava
        for p in out.iterdir():
            if p.is_dir() and (p.name == "base" or re.fullmatch(r"w[0-9.e+-]+", p.name)):
                shutil.rmtree(p)
        (out / "meta.json").unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    if not TEXTO_JSONL.exists():
        raise SystemExit(f"falta {TEXTO_JSONL}: rode `preparar` no PC e copie para o /raid")
    docs_todos = _ler(TEXTO_JSONL)
    docs = docs_todos[: a.n_docs]
    fp = impressao(a, len(docs_todos))
    meta_path = out / "meta.json"
    old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if old and None in (old["impressao"].get("gerativo"), fp["gerativo"]):
        # o ENEM pode entrar (ou ficar de fora) numa rodada seguinte sem invalidar o resto da pasta
        fp["gerativo"] = fp["gerativo"] or old["impressao"].get("gerativo")
    if old and old.get("impressao") != fp:
        raise SystemExit(f"{out} tem medidas de outra configuração; use outra pasta ou --overwrite.\n"
                         f"antes: {old.get('impressao')}\nagora: {fp}")
    template = load_template(Path(a.template))
    enem = [] if a.sem_gerativo else _casos("vestbench_enem", a.split_gerativo, a.n_gerativo)
    ordens = a.ordens.split(",")
    decisoes = {(f, s): _casos(f, s, a.por_familia) for f, s in _fontes(a.fontes)}
    backend = make_backend("hf", model=a.model, revision=a.revision, dtype=a.dtype, trust_remote_code=not a.native,
                           **({"adapter": a.adapter} if a.adapter else {}))
    meta = {"impressao": fp, "args": {k: v for k, v in vars(a).items() if k != "func"},
            "bos_token_id": getattr(backend.tok, "bos_token_id", None),
            "execucoes": old.get("execucoes", []) + [{"inicio": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_commit(),
                                                      "ws": ws, "backend": backend.describe()}]}
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for w in ws:
        pasta = out / nome_w(w)
        pasta.mkdir(exist_ok=True)
        if w is not None:
            print(f">> w = {w:g}: {escalar_lora(backend.model, w)} camadas LoRA escaladas", flush=True)
        t0 = time.time()
        medir_ppl(backend, docs, pasta / "ppl.jsonl", a.max_tokens_doc)
        print(f"   perplexidade {ppl_de(_ler(pasta / 'ppl.jsonl')):.3f} ({len(docs)} docs, {time.time() - t0:.0f}s)",
              flush=True)
        if enem:
            medir_gerativo(backend, template, enem, ordens, pasta / "gerativo.jsonl", a.max_new_tokens)
        for (f, s), casos in decisoes.items():
            medir_decisoes(backend, template, casos, ordens, pasta / f"decisao_{f}_{s}")
        print(f">> {nome_w(w)} pronto ({time.time() - t0:.0f}s)", flush=True)
    if hasattr(backend, "close"):
        backend.close()


# ---------------------------------------------------------------- resumo

def _grupo(r) -> str:
    return f"{r['source']}|{'reservadas' if r['held_out'] else 'vistas'}"


def _como_geracao(rows):
    return [{**r, "pred": r["gen_pred"]} for r in rows]


def _completos(rows):
    """Só os casos com todas as ordens (um job interrompido pode deixar a última ordem de fora)."""
    ordens = {r["order"] for r in rows}
    por = defaultdict(set)
    for r in rows:
        por[r["case_id"]].add(r["order"])
    return [r for r in rows if por[r["case_id"]] == ordens]


def resumir_pasta(pasta: Path) -> dict:
    from lumi_decision import metrics

    res = {"w": w_do_nome(pasta.name)}
    ppl = _ler(pasta / "ppl.jsonl")
    if ppl:
        res["ppl"] = {"docs": len(ppl), "tokens": sum(r["n_tokens"] for r in ppl), "ppl": ppl_de(ppl)}
    gen = _completos(_ler(pasta / "gerativo.jsonl"))
    if gen:
        toks = sorted(r["gen_tokens"] for r in gen)
        res["gerativo"] = {
            "n_linhas": len(gen), "acc_geracao": metrics.order_mean_accuracy(_como_geracao(gen)),
            "acc_letras": metrics.order_mean_accuracy(gen),
            "extraida": sum(r["gen_letra"] is not None for r in gen) / len(gen),
            "so_letra": sum(r["gen_so_letra"] for r in gen) / len(gen),
            "parou_no_limite": sum(r["gen_parada"] == "limit" for r in gen) / len(gen),
            "geracao_igual_letras": sum(r["gen_pred"] == r["pred"] for r in gen) / len(gen),
            "tokens_p50": toks[len(toks) // 2],
            "muda_com_ordem_geracao": metrics.permutation_stats(_como_geracao(gen)).get("decisao_muda_entre_ordens")}
    res["decisao"] = {}
    for g, rs in sorted(_linhas_decisao(pasta).items()):
        rs = _completos(rs)
        if rs:
            res["decisao"][g] = {"n": len(rs), "acc": metrics.order_mean_accuracy(rs)["media"], "ece": metrics.ece(rs),
                                 "muda_com_ordem": metrics.permutation_stats(rs).get("decisao_muda_entre_ordens")}
            if g.startswith("bfcl"):
                res["decisao"][g].update(separar_nenhuma(rs))
    return res


def separar_nenhuma(rows: list[dict]) -> dict:
    """BFCL: acerto quando a certa é "nenhuma" e quantas vezes diz "nenhuma" quando havia função (como na H17)."""
    com = [r for r in rows if r["gold"] != NENHUMA_ID]
    sem = [r for r in rows if r["gold"] == NENHUMA_ID]
    f = lambda rs, ok: (sum(ok(r) for r in rs) / len(rs)) if rs else None  # noqa: E731
    return {"acc_nenhuma": f(sem, lambda r: r["pred"] == NENHUMA_ID), "nenhuma_falsa": f(com, lambda r: r["pred"] == NENHUMA_ID)}


def _linhas_decisao(pasta: Path) -> dict:
    por = defaultdict(list)
    for d in sorted(pasta.glob("decisao_*")):
        for r in _ler(d / "predicoes.jsonl"):
            por[_grupo(r)].append(r)
    return por


def comparar_pastas(ref: Path, novo: Path) -> dict:
    """Δ de novo contra ref (pareado, IC 95%) e o veredito. Uma parte que não pareia (outros documentos ou casos)
    vira {"erro": ...} sem derrubar as outras."""
    from lumi_decision import metrics

    out, erros = {"decisao": {}}, {}

    def parte(nome, f):
        try:
            return f()
        except ValueError as e:
            erros[nome] = str(e)
            return None

    pa, pb = _ler(ref / "ppl.jsonl"), _ler(novo / "ppl.jsonl")
    if pa and pb and (c := parte("ppl", lambda: bootstrap_ppl(pa, pb))):
        b = {r["doc_id"]: r["nll"] for r in pb}
        out["ppl"] = {**c, "veredito": veredito_ppl(c["delta"], *c["ic95"]),
                      "max_dif_nll_doc": max(abs(r["nll"] - b[r["doc_id"]]) for r in pa)}
    ga, gb = _ler(ref / "gerativo.jsonl"), _ler(novo / "gerativo.jsonl")
    if ga and gb and (c := parte("geracao", lambda: metrics.paired_bootstrap(_como_geracao(ga), _como_geracao(gb)))):
        out["geracao"] = {**c, "veredito": veredito_gen(c["delta"], *c["ic95"])}
        out["letras_enem"] = metrics.paired_bootstrap(ga, gb)
    da, db = _linhas_decisao(ref), _linhas_decisao(novo)
    for g in sorted(set(da) & set(db)):
        if c := parte(f"decisao {g}", lambda g=g: metrics.paired_bootstrap(da[g], db[g])):
            out["decisao"][g] = c
    out["veredito"] = veredito(out.get("ppl", {}).get("veredito"), out.get("geracao", {}).get("veredito"))
    if erros:
        out["erros"] = erros
    return out


def _pastas_w(run: Path) -> list[Path]:
    ps = [p for p in run.iterdir() if p.is_dir() and (p.name == "base" or re.fullmatch(r"w[0-9.e+-]+", p.name))]
    return sorted(ps, key=lambda p: -1.0 if p.name == "base" else float(p.name[1:]))


def _pct(x):
    return "—" if x is None else f"{100 * x:+.1f}%"


def _ic(d):
    return f"{100 * d['delta']:+.1f} [{100 * d['ic95'][0]:+.1f}; {100 * d['ic95'][1]:+.1f}]"


def cmd_resumo(a):
    run = Path(a.run)
    pastas = _pastas_w(run)
    if not pastas:
        raise SystemExit(f"{run} não tem pastas de w")
    ref, nome_ref = None, None
    if a.base:
        refs = _pastas_w(Path(a.base))
        ref = next((p for p in refs if p.name in ("base", "w0")), None)
        nome_ref = f"{a.base}/{ref.name}" if ref else None
        mb, mr = Path(a.base) / "meta.json", run / "meta.json"
        if ref and mb.exists() and mr.exists():
            ib, ir = (json.loads(m.read_text(encoding="utf-8"))["impressao"] for m in (mb, mr))
            dif = [k for k in ("prompt_version", "template_sha256", "texto", "n_docs", "max_tokens_doc", "gerativo",
                               "decisao") if ib.get(k) != ir.get(k)]
            if dif:
                print(f">> AVISO: base e run diferem em {dif}; os Δ dessas partes podem não ser pareáveis")
    elif any(p.name == "w0" for p in pastas):
        ref = next(p for p in pastas if p.name == "w0")
        nome_ref = "w0 (o Lumi original pelo próprio adaptador)"
    res = {"run": str(run), "referencia": nome_ref, "criterio": {"limiar_ppl": LIMIAR_PPL, "limiar_gen": LIMIAR_GEN},
           "por_w": {}}
    for p in pastas:
        r = resumir_pasta(p)
        if ref is not None and p.resolve() != ref.resolve():
            r["contra_referencia"] = comparar_pastas(ref, p)
        res["por_w"][p.name] = r
    if a.base and ref is not None and (run / "w0").exists():  # trava: w = 0 tem que repetir o Lumi sem adaptador
        c = comparar_pastas(ref, run / "w0")
        ta = {(r["case_id"], r["order"]): r["gen_text"] for r in _ler(ref / "gerativo.jsonl")}
        tb = {(r["case_id"], r["order"]): r["gen_text"] for r in _ler(run / "w0" / "gerativo.jsonl")}
        comuns = set(ta) & set(tb)
        res["trava_w0_igual_base"] = {
            "max_dif_nll_doc": c.get("ppl", {}).get("max_dif_nll_doc"),
            "delta_decisao": {g: v["delta"] for g, v in c["decisao"].items()},
            "geracao_texto_igual": (sum(ta[k] == tb[k] for k in comuns) / len(comuns)) if comuns else None,
            **({"erros": c["erros"]} if c.get("erros") else {})}

    lin = [f"# H19: {run.name}", "", f"Referência dos Δ: {nome_ref or 'nenhuma'}. Critério: degrada se a perplexidade "
           f"sobe mais que {LIMIAR_PPL:.0%} ou a geração no ENEM cai mais que {100 * LIMIAR_GEN:.0f} pontos, com o IC 95% "
           "do mesmo lado; não degrada se o IC inteiro fica aquém do limiar nas duas.", "",
           "| w | PPL | Δ PPL % [IC] | ENEM geração | Δ pts [IC] | ENEM letras | Δ pts [IC] | extraída | só letra | "
           "no limite | veredito |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for nome, r in res["por_w"].items():
        c = r.get("contra_referencia", {})
        g = r.get("gerativo", {})
        lin.append(" | ".join([
            f"| {nome}", f"{r['ppl']['ppl']:.3f}" if "ppl" in r else "—",
            _ic(c["ppl"]) if "ppl" in c else "—",
            f"{100 * g['acc_geracao']['media']:.1f}" if g else "—", _ic(c["geracao"]) if "geracao" in c else "—",
            f"{100 * g['acc_letras']['media']:.1f}" if g else "—", _ic(c["letras_enem"]) if "letras_enem" in c else "—",
            _pct(g.get("extraida")).lstrip("+") if g else "—", _pct(g.get("so_letra")).lstrip("+") if g else "—",
            _pct(g.get("parou_no_limite")).lstrip("+") if g else "—", c.get("veredito", "—")]) + " |")
    grupos = sorted({k for r in res["por_w"].values() for k in r["decisao"]})
    if grupos:
        lin += ["", "Decisões (acerto médio das ordens; Δ pts [IC] contra a referência):", "",
                "| w | " + " | ".join(grupos) + " |", "|---|" + "---:|" * len(grupos)]
        for nome, r in res["por_w"].items():
            cel = []
            for k in grupos:
                d = r["decisao"].get(k)
                dd = r.get("contra_referencia", {}).get("decisao", {}).get(k)
                cel.append("—" if d is None else f"{100 * d['acc']:.1f}" + (f" ({_ic(dd)})" if dd else ""))
            lin.append(f"| {nome} | " + " | ".join(cel) + " |")
    if grupos:
        lin += ["", "Calibração (ECE das decisões) e o \"nenhuma\" no BFCL:", "",
                "| w | " + " | ".join(f"ECE {k}" for k in grupos) + " | BFCL: acerta \"nenhuma\" | BFCL: diz \"nenhuma\" sem ser |",
                "|---|" + "---:|" * (len(grupos) + 2)]
        for nome, r in res["por_w"].items():
            cel = ["—" if r["decisao"].get(k) is None else f"{r['decisao'][k]['ece']:.3f}" for k in grupos]
            b = next((r["decisao"][k] for k in grupos if k.startswith("bfcl") and k in r["decisao"]), {})
            cel += [_pct(b.get("acc_nenhuma")).lstrip("+"), _pct(b.get("nenhuma_falsa")).lstrip("+")]
            lin.append(f"| {nome} | " + " | ".join(cel) + " |")
    for nome, r in res["por_w"].items():
        if r.get("contra_referencia", {}).get("erros"):
            lin += ["", f"Não pareou em {nome}: {json.dumps(r['contra_referencia']['erros'], ensure_ascii=False)}"]
    if "trava_w0_igual_base" in res:
        lin += ["", "Trava (w = 0 tem que repetir o Lumi sem adaptador; tudo perto de 0): "
                f"{json.dumps(res['trava_w0_igual_base'], ensure_ascii=False)}"]
    lin += ["", "Pelo motivo certo? Exemplos da geração (1ª questão na ordem canônica):", ""]
    for nome in res["por_w"]:
        gen = [r for r in _ler(run / nome / "gerativo.jsonl") if r["order"] == "canonical"][:1]
        for r in gen:
            txt = " ".join(r["gen_text"].split())[:400]
            lin.append(f"- {nome}, {r['case_id']} (gabarito {r['gold']}, extraída {r['gen_letra']}): {txt}")
    txt = "\n".join(lin) + "\n"
    (run / "resumo.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("preparar", help="baixa o FineWeb-2 PT (test, revisão fixada) e grava o recorte")
    pr.add_argument("--n", type=int, default=1000, help="documentos gravados (o `rodar` usa os primeiros --n-docs)")
    pr.add_argument("--ancora", type=int, default=0,
                    help="H21: grava também N documentos para a âncora do treino, fora dos --n da avaliação")
    pr.set_defaults(func=cmd_preparar)
    r = sub.add_parser("rodar")
    r.add_argument("--model", required=True)
    r.add_argument("--revision", default=None)
    r.add_argument("--dtype", default="bfloat16")
    r.add_argument("--native", action="store_true", help="implementação nativa do transformers (a do treino)")
    r.add_argument("--adapter", default=None, help="pasta do adaptador LoRA (PEFT)")
    r.add_argument("--ws", default=None, help="pesos do adaptador, ex.: 0,0.25,0.5,0.75,1 (padrão: 1)")
    r.add_argument("--template", default=str(RAIZ / "artifacts" / "lumi" / "chat_template.jinja"))
    r.add_argument("--n-docs", type=int, default=256)
    r.add_argument("--max-tokens-doc", type=int, default=1024)
    r.add_argument("--n-gerativo", type=int, default=300, help="questões do ENEM, sorteadas por hash")
    r.add_argument("--split-gerativo", default="explorar", choices=["explorar", "confirmar"],
                   help="metade do ENEM; a confirmar só roda uma vez, com a receita congelada")
    r.add_argument("--max-new-tokens", type=int, default=384)
    r.add_argument("--sem-gerativo", action="store_true", help="pula o ENEM (ex.: o VestBench não está no /raid)")
    r.add_argument("--ordens", default="canonical,reversed")
    r.add_argument("--fontes", default="felhen:dev,telepatia:dev,traces:dev,bfcl:dev")
    r.add_argument("--por-familia", type=int, default=0, help="decisões: amostra por família (0 = todas)")
    r.add_argument("--overwrite", action="store_true")
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_rodar)
    s = sub.add_parser("resumo")
    s.add_argument("run")
    s.add_argument("--base", default=None, help="run do Lumi sem adaptador (ex.: runs/h19_lumi); padrão: o w0 do run")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_resumo)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
