"""H22: replay com as respostas do próprio Lumi em provas fora do ENEM.

A âncora da H21 (`kl_texto` em `src/lumi_decision/lora.py`) puxa o modelo para o Lumi original em cada token de um
documento. Lá o documento era texto da web; aqui é uma questão de prova já no chat template mais a resposta que o
Lumi original deu. O ENEM fica inteiro de fora (nem `enem`, nem `enem_challenge`, e 13-gramas contra as 1584
questões) e continua sendo o teste da H19.

Dois formatos, sorteados por hash do id:
  livre (2/3): o pedido livre da H19 (`render_livre`) + a geração gulosa do Lumi, sem raciocínio, até 384 tokens;
  letra (1/3): o prompt de sempre ("Responda apenas com a letra...") + a letra que a leitura do Lumi escolhe.

Passos:
  1. No PC (precisa de pyarrow; baixa ~15 MB do Hugging Face):
       uv run --quiet --python .venv/bin/python --with pyarrow python scripts/h22_replay.py preparar
     e copie para o /raid: data/h22/provas.jsonl
  2. No cluster: slurm/h22_gerar.sbatch (roda `gerar`), que grava data/h22/replay_lumi.jsonl, o arquivo da âncora:
       sbatch slurm/h18_ferramentas.sbatch n10e10 --ancora-texto-beta 1 \
              --ancora-texto-arquivo data/h22/replay_lumi.jsonl --ancora-texto-tokens 1024
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from lumi_decision.data import (DATA_DIR, DISCARDED, VESTBENCH, TextosProtegidos, bucket,  # noqa: E402
                                read_jsonl, sha256_file)
from lumi_decision.prompts import LETTERS, order_options, render  # noqa: E402
from lumi_decision.schema import Case  # noqa: E402

PROVAS = ("comvest", "fuvest", "oab", "poscomp", "revalida")  # fora: enem, enem_challenge, bluex (Unicamp+USP)
PROVAS_JSONL = DATA_DIR / "h22" / "provas.jsonl"
REPLAY_JSONL = DATA_DIR / "h22" / "replay_lumi.jsonl"
MISTO_JSONL = DATA_DIR / "h22" / "replay_misto.jsonl"
SAL = "h22-replay-v1"
SAL_FORMATO = "h22-formato-v1"
FRACAO_LETRA = 1 / 3
N_PADRAO = 1500
MAX_TOKENS = 1024  # o `--ancora-texto-tokens` do treino; documento maior sai (o ancora_ids cortaria a resposta)


# ---------------------------------------------------------------- preparar (PC)

def formato(case_id: str) -> str:
    return "letra" if bucket(case_id, SAL_FORMATO) < FRACAO_LETRA else "livre"


def texto_da_questao(c) -> str:
    return "\n".join([c.state, c.question] + [t for _, t in c.options])


def recorte(por_prova: dict[str, list], n: int) -> list:
    """Rodízio entre as provas, ordem por hash dentro de cada uma, até `n` questões."""
    filas = {p: sorted(cs, key=lambda c: hashlib.sha256(f"{SAL}:{c.id}".encode()).hexdigest())
             for p, cs in sorted(por_prova.items())}
    out, i = [], 0
    while len(out) < n and any(i < len(f) for f in filas.values()):
        out += [f[i] for f in filas.values() if i < len(f)][: n - len(out)]
        i += 1
    return out


def filtrar(casos: list, protegidos: TextosProtegidos) -> tuple[list, dict]:
    ok, motivos = [], {"posicional": 0, "enem_13gramas": 0}
    for c in casos:
        if c.split == DISCARDED:
            motivos["posicional"] += 1
        elif protegidos.contem(texto_da_questao(c)):
            motivos["enem_13gramas"] += 1
        else:
            ok.append(c)
    return ok, motivos


def cmd_preparar(a):
    from huggingface_hub import hf_hub_download

    from lumi_decision.data import convert_vestbench, vestbench_cases

    raw = DATA_DIR / "vestbench" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    por_prova, relatorio = {}, {}
    enem = vestbench_cases({}, "enem")
    protegidos = TextosProtegidos([texto_da_questao(c) for c in enem], 13)
    for prova in PROVAS:
        destino = raw / f"{prova}.parquet"
        if not destino.exists():
            p = Path(hf_hub_download(VESTBENCH["repo"], f"data/{prova}/test.parquet", repo_type="dataset",
                                     revision=VESTBENCH["revision"], local_dir=raw / "_hf"))
            destino.write_bytes(p.read_bytes())
        convert_vestbench(prova)  # confere o sha256 do parquet
        casos = vestbench_cases({}, prova)  # confere o sha256 do jsonl
        ok, motivos = filtrar(casos, protegidos)
        por_prova[prova] = ok
        relatorio[prova] = {"validas": len(casos), "usaveis": len(ok), **motivos}
        print(f"{prova}: {len(casos)} válidas, {len(ok)} usáveis, fora {motivos}", flush=True)
    escolhidos = recorte(por_prova, a.n)
    PROVAS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with PROVAS_JSONL.open("w", encoding="utf-8", newline="\n") as f:
        for c in escolhidos:
            f.write(json.dumps({**c.to_dict(), "formato": formato(c.id)}, ensure_ascii=False) + "\n")
    meta = {"provas": relatorio, "n": len(escolhidos), "sal": SAL, "sal_formato": SAL_FORMATO,
            "fracao_letra": FRACAO_LETRA, "vestbench": VESTBENCH, "sha256": sha256_file(PROVAS_JSONL),
            "por_formato": {k: sum(1 for c in escolhidos if formato(c.id) == k) for k in ("livre", "letra")}}
    (PROVAS_JSONL.parent / "provas_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


# ---------------------------------------------------------------- gerar (cluster)

def ler_casos(path: Path) -> list[tuple[Case, str]]:
    out = []
    for r in read_jsonl(path):
        fmt = r.pop("formato")
        r["options"] = [tuple(o) for o in r["options"]]
        out.append((Case(**r), fmt))
    return out


def sem_bos(texto: str, bos_txt: str | None) -> str:
    """O `ancora_ids` do treino já põe o BOS na frente; o do template sai daqui para não ficar duplicado."""
    return texto[len(bos_txt):] if bos_txt and texto.startswith(bos_txt) else texto


def documento_letra(prompt: str, row: dict) -> tuple[str, str]:
    letra = LETTERS[row["presented"].index(row["pred"])]
    return prompt + letra, letra


def cmd_gerar(a):
    from h19_degradacao import letra_da_geracao, render_livre

    from lumi_decision.backends import make_backend
    from lumi_decision.evaluate import predict_one
    from lumi_decision.prompts import load_template

    casos = ler_casos(Path(a.provas))[: a.limite or None]
    template = load_template(Path(a.template))
    backend = make_backend("hf", model=a.model, revision=a.revision, dtype=a.dtype, trust_remote_code=not a.native)
    bos_id = getattr(backend.tok, "bos_token_id", None)
    bos_txt = backend.tok.convert_ids_to_tokens(bos_id) if isinstance(bos_id, int) else None
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    feitos = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    longos = Path(str(out) + ".longos")
    feitos |= {r["id"] for r in read_jsonl(longos)} if longos.exists() else set()
    t0 = time.time()
    with out.open("a", encoding="utf-8") as f, longos.open("a", encoding="utf-8") as fl:
        for i, (case, fmt) in enumerate(casos):
            if case.id in feitos:
                continue
            options = order_options(case, "canonical")
            row = predict_one(backend, template, case, "canonical", generate=False)
            letra_leitura = LETTERS[row["presented"].index(row["pred"])]
            if fmt == "letra":
                texto, letra = documento_letra(render(template, case, options), row)
                gen = None
            else:
                prompt = render_livre(template, case, options)
                toks, gen, info = backend.generate(backend.tokenize(prompt), a.max_new_tokens)
                texto, letra = prompt + gen, letra_da_geracao(gen, len(options))
            texto = sem_bos(texto, bos_txt)
            n_tok = len(backend.tokenize(texto)) + (1 if isinstance(bos_id, int) else 0)
            reg = {"id": case.id, "text": texto, "formato": fmt, "prova": case.family, "n_tokens": n_tok,
                   "letra_lumi": letra, "letra_leitura": letra_leitura,
                   "gabarito": LETTERS[[o[0] for o in options].index(case.gold)]}
            (fl if n_tok > a.max_tokens else f).write(json.dumps(reg, ensure_ascii=False) + "\n")
            (fl if n_tok > a.max_tokens else f).flush()
            if (i + 1) % 50 == 0 or i + 1 == len(casos):
                print(f"   {i + 1}/{len(casos)}  {time.time() - t0:.0f}s", flush=True)
    regs = read_jsonl(out)
    resumo = {"n": len(regs), "longos": len(read_jsonl(longos)), "sha256": sha256_file(out),
              "modelo": a.model, "revisao": a.revision, "bos_removido": bos_txt}
    for fmt in ("livre", "letra"):
        rs = [r for r in regs if r["formato"] == fmt]
        resumo[fmt] = {"n": len(rs), "acerto_lumi": sum(r["letra_lumi"] == r["gabarito"] for r in rs) / max(len(rs), 1),
                       "sem_letra": sum(r["letra_lumi"] is None for r in rs)}
    Path(str(out) + ".meta.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False))


# ---------------------------------------------------------------- misto

def cmd_misto(a):
    """Metade prova, metade FineWeb (a âncora da H21), num arquivo só: o `ancora_texto_arquivo` lê um."""
    prova = read_jsonl(Path(a.replay))
    texto = read_jsonl(Path(a.texto))
    rng = random.Random(0)
    texto = sorted(texto, key=lambda d: d["id"])
    rng.shuffle(texto)
    docs = prova + [{"id": f"fineweb:{d['id']}", "text": d["text"], "formato": "texto"} for d in texto[: len(prova)]]
    Path(a.out).write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8")
    print(f"{a.out}: {len(prova)} de prova + {len(docs) - len(prova)} de texto, sha256 {sha256_file(Path(a.out))}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("preparar")
    pr.add_argument("--n", type=int, default=N_PADRAO)
    pr.set_defaults(func=cmd_preparar)
    g = sub.add_parser("gerar")
    g.add_argument("--model", required=True)
    g.add_argument("--revision", default=None)
    g.add_argument("--dtype", default="bfloat16")
    g.add_argument("--native", action="store_true")
    g.add_argument("--template", default=str(RAIZ / "artifacts" / "lumi" / "chat_template.jinja"))
    g.add_argument("--provas", default=str(PROVAS_JSONL))
    g.add_argument("--out", default=str(REPLAY_JSONL))
    g.add_argument("--max-new-tokens", type=int, default=384)
    g.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    g.add_argument("--limite", type=int, default=0, help="só as primeiras N questões (sanidade)")
    g.set_defaults(func=cmd_gerar)
    m = sub.add_parser("misto")
    m.add_argument("--replay", default=str(REPLAY_JSONL))
    m.add_argument("--texto", default=str(DATA_DIR / "h19" / "fineweb2_por_ancora.jsonl"))
    m.add_argument("--out", default=str(MISTO_JSONL))
    m.set_defaults(func=cmd_misto)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
