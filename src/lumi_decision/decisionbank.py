"""H20: muitas tarefas, com a parte `decider` do DecisionBank (jgeuter/DecisionBank, revisão fixada). Só TREINO.

A curadoria parte da do Palhares (`Palharess/lumi-decision`, `analises/e5_dados.md` e `src/lumi_decision/
decisionbank.py`): mesma revisão e mesmos sha256 das partes, licenças comparadas por igualdade numa lista fechada.
A diferença é a parte: ele usou a `j11_generator` (6 famílias, rótulo por código); a H20 precisa de muitas famílias, e
só a `decider` tem (79, os datasets públicos do próprio decider-4b).

Na `decider` o alvo é metade o rótulo original do dataset e metade o Qwen3.8-27B. Entra só a linha em que a
distribuição-alvo põe pelo menos `CONCORDANCIA` numa opção: com metade da massa num rótulo, isso só acontece se o
Qwen também escolheu aquela opção (os dois concordam). O gabarito é essa opção.

Ficam fora as famílias que se confundem com o que a gente mede ou já treina:
- ferramenta, roteamento e agente (`toolace`, `glaive_tools`, `routing`, `agenttraj`, `mind2web`): é a H18 e o BFCL;
- checagem de fatos (`fever`, `liar2`): é o tipo da reservada `factck_veracidade` do Felhen.
Sai também o texto que repete (igual ou 13-grama) alguma avaliação: as das nossas fontes, o ENEM, o BFCL e o MetaTool.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .data import DATA_DIR, DISCARDED, read_jsonl, sha256_file, source_dir, text_group
from .schema import Case

REPO = "jgeuter/DecisionBank"
REVISAO = "fbeee67758966fe78bfb008b28fc771924c0bc71"
SHARDS = {  # sha256 do SHA256SUMS do próprio repositório na revisão fixada (os mesmos do Palhares)
    "data/DecisionBank-625k/train-00000-of-00012.jsonl": "31fac127734f40bba69c0212b1168c086e9554d09d02682c2e1db0abfcc7846d",
    "data/DecisionBank-625k/train-00001-of-00012.jsonl": "8451fd2acefda730f1f19f8dfb0b02abbe060d56244b39c3d573959c5a7c2b48",
    "data/DecisionBank-625k/train-00002-of-00012.jsonl": "315944313cde7b031e4cf6d6947d96374fdacc20985bc759e2dfd1eb5930e97a",
    "data/DecisionBank-625k/train-00003-of-00012.jsonl": "9724877f02a5b69f257e0fbe536e75742a5446ca40d2334b9e43053df940b356",
    "data/DecisionBank-625k/train-00004-of-00012.jsonl": "cb3bcfddba416a0c5d2cae9ebca5c0b0485cd353c62528acc40879cf8aa428fa",
    "data/DecisionBank-625k/train-00005-of-00012.jsonl": "5b4dc17482d4a22377755f400db2bdbd2e5f194d3e7e0058d1bb3683f4904c9d",
    "data/DecisionBank-625k/train-00006-of-00012.jsonl": "ef3c5753a852f24e3705e3ca94a4fbbbf8febcccd2d34385fac6cbda3733b64e",
    "data/DecisionBank-625k/train-00007-of-00012.jsonl": "4c128d11c642ff8acd625fa284fd79ac1ccd070ff5c78d24dce4841c3cdc03d8",
    "data/DecisionBank-625k/train-00008-of-00012.jsonl": "13a7af61fdf92544abb318a757bd4a93364ad413e6c1a999d0da2e82eb5be2c1",
    "data/DecisionBank-625k/train-00009-of-00012.jsonl": "67fb230f2a8f3fea885acd9e89acdbfb5785225a76931922b0f9081dc5ca74c4",
    "data/DecisionBank-625k/train-00010-of-00012.jsonl": "360bde8255bf37876a3137488e8beaaacb1efd67b0aaa4118cee690a9d276c46",
    "data/DecisionBank-625k/train-00011-of-00012.jsonl": "8ffff644d4e2101d57a88eeb3722f94fc3437b5ad01b4c47466f8a7b75e77ef4",
}
PARTE = "decider"
# Lista fechada, por igualdade (um padrão `cc-by-*` pegaria `cc-by-nc-*`): a do e5_dados.md.
LICENCAS = {"apache-2.0", "mit", "cc0-1.0", "cc-by-3.0", "cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0"}
FAMILIAS_FORA = {
    "toolace": "ferramenta (H18/BFCL)", "glaive_tools": "ferramenta (H18/BFCL)", "routing": "roteamento (H17)",
    "agenttraj": "agente (H18/BFCL)", "mind2web": "agente (H18/BFCL)",
    "fever": "checagem de fatos (factck_veracidade)", "liar2": "checagem de fatos (factck_veracidade)",
}
CONCORDANCIA = 0.75
MAX_OPCOES = 16
SAL = "h20-decisionbank-v1"
N_TOTAL = 10000
N_POUCAS = 10
H20_DIR = DATA_DIR / "decisionbank"


def _opcoes(row) -> list[tuple[str, str]]:
    out = []
    for i, o in enumerate(row["options"]):
        if isinstance(o, dict):
            out.append((str(o.get("id", i)), str(o.get("description", o.get("text", "")))))
        else:
            out.append((str(i), str(o)))
    return out


def motivo(row: dict) -> str | None:
    """Por que a linha fica fora (ou None). A ordem fixa o motivo contado."""
    if row.get("part") != PARTE:
        return "parte"
    if row.get("source_license") not in LICENCAS:
        return "licença"
    if row.get("family") in FAMILIAS_FORA:
        return FAMILIAS_FORA[row["family"]]
    n = len(row.get("options") or [])
    if not 2 <= n <= MAX_OPCOES:
        return "nº de opções"
    if len({i for i, _ in _opcoes(row)}) != n:
        return "ids de opção repetidos"
    dist = row.get("target_distribution")
    try:
        xs = [float(x) for x in dist]
    except (TypeError, ValueError):
        return "sem distribuição-alvo"
    if len(xs) != n or not all(math.isfinite(x) and x >= 0 for x in xs) or sum(xs) <= 0:
        return "distribuição malformada"
    if max(xs) / sum(xs) < CONCORDANCIA:
        return "rótulo e Qwen discordam"
    return None


def caso(row: dict) -> Case:
    ops = _opcoes(row)
    xs = [float(x) for x in row["target_distribution"]]
    gold = ops[max(range(len(xs)), key=xs.__getitem__)][0]
    return Case(id=f"decisionbank:{row['id']}", group_id=text_group("decisionbank", row["state"]),
                source="decisionbank", family=f"db_{row['family']}", split="train", held_out=False,
                qtype=row.get("qtype") or "choice", state=row["state"], question=row["question"], options=ops, gold=gold,
                meta={"fonte_original": row.get("source_dataset"), "licenca": row.get("source_license"),
                      "revisao": REVISAO})


def caminhos_padrao() -> list[Path]:
    base = source_dir("decisionbank")
    out = []
    for rel, sha in SHARDS.items():
        p = base / rel
        if sha256_file(p) != sha:
            raise ValueError(f"{p} não é a revisão fixada do DecisionBank (sha256 diferente)")
        out.append(p)
    return out


def baixar() -> list[Path]:
    from huggingface_hub import hf_hub_download

    base = source_dir("decisionbank")
    for rel in SHARDS:
        hf_hub_download(REPO, rel, repo_type="dataset", revision=REVISAO, local_dir=base)
    return caminhos_padrao()


# Além das avaliações das fontes de LOADERS (o `lora.build_training_set` já tira essas), o texto não pode repetir o
# ENEM, o BFCL nem o MetaTool, que medem a H20.
PROTEGE = ("vestbench_enem", "bfcl", "metatool")


def tirar_sobreposicao(por: dict[str, list[Case]], cfg: dict | None = None) -> int:
    """Tira (no lugar) os casos com texto igual ou 13-grama em comum com alguma avaliação. Devolve quantos."""
    from .data import LOADERS, drop_eval_overlap, load_cases, load_config

    cfg = cfg or load_config()
    outros = [c for s in list(LOADERS) + list(PROTEGE) for c in load_cases(s, cfg)]
    todos = [c for cs in por.values() for c in cs]
    n = drop_eval_overlap(todos, outros)
    for f in list(por):
        por[f] = [c for c in por[f] if c.split == "train"]
        if not por[f]:
            del por[f]
    return n


def elegiveis(paths=None) -> tuple[dict[str, list[Case]], dict[str, int]]:
    """{família: casos elegíveis} e a contagem dos motivos de descarte."""
    por, motivos = {}, {}
    for p in paths if paths is not None else caminhos_padrao():
        with Path(p).open(encoding="utf-8") as f:
            for linha in f:
                if f'"part": "{PARTE}"' not in linha:  # atalho: só a parte decider é decodificada
                    continue
                row = json.loads(linha)
                m = motivo(row)
                if m:
                    motivos[m] = motivos.get(m, 0) + 1
                    continue
                c = caso(row)
                por.setdefault(c.family, []).append(c)
    return por, motivos


def _ordem(c: Case) -> str:
    return hashlib.sha256(f"{SAL}:{c.id}".encode()).hexdigest()


def selecionar(por: dict[str, list[Case]], n_total: int = N_TOTAL, n_poucas: int = N_POUCAS) -> dict[str, list[Case]]:
    """Os dois braços com o MESMO total:
    - poucas: `n_poucas` famílias (sorteadas por hash entre as que têm casos para a cota inteira), n_total/n_poucas cada;
    - muitas: todas as famílias, cota igual; a sobra de família pequena vai para as outras em rodízio."""
    fams = sorted(por, key=lambda f: hashlib.sha256(f"{SAL}:familia:{f}".encode()).hexdigest())
    filas = {f: sorted(por[f], key=_ordem) for f in fams}
    cota = n_total // n_poucas
    poucas_f = [f for f in fams if len(filas[f]) >= cota][:n_poucas]
    if len(poucas_f) < n_poucas:
        raise ValueError(f"só {len(poucas_f)} famílias têm {cota} casos")
    poucas = [c for f in poucas_f for c in filas[f][:cota]]
    muitas, pos = [], {f: 0 for f in fams}
    while len(muitas) < n_total and any(pos[f] < len(filas[f]) for f in fams):
        for f in fams:
            if len(muitas) < n_total and pos[f] < len(filas[f]):
                muitas.append(filas[f][pos[f]])
                pos[f] += 1
    return {"poucas": poucas, "muitas": muitas}


def gravar(bracos: dict[str, list[Case]], base: Path = H20_DIR) -> dict:
    base.mkdir(parents=True, exist_ok=True)
    resumo = {}
    for nome, cs in bracos.items():
        p = base / f"h20_{nome}.jsonl"
        p.write_text("".join(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in cs), encoding="utf-8")
        fams = {}
        for c in cs:
            fams[c.family] = fams.get(c.family, 0) + 1
        resumo[nome] = {"n": len(cs), "familias": len(fams), "por_familia": fams, "sha256": sha256_file(p)}
    return resumo


def h20_cases(nome: str):
    """Loader do braço gravado (`db_poucas` / `db_muitas` em `data.TRAIN_ONLY`)."""
    def ler(cfg=None) -> list[Case]:
        out = []
        for r in read_jsonl(H20_DIR / f"h20_{nome}.jsonl"):
            r["options"] = [tuple(o) for o in r["options"]]
            out.append(Case(**r))
        return out
    return ler


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["baixar", "preparar"])
    p.add_argument("--n-total", type=int, default=N_TOTAL)
    p.add_argument("--n-poucas", type=int, default=N_POUCAS)
    a = p.parse_args(argv)
    if a.cmd == "baixar":
        print([str(x) for x in baixar()])
        return
    por, motivos = elegiveis()
    motivos["texto em avaliação"] = tirar_sobreposicao(por)
    resumo = gravar(selecionar(por, a.n_total, a.n_poucas))
    resumo["elegiveis_por_familia"] = {f: len(cs) for f, cs in sorted(por.items())}
    resumo["descartes"] = motivos
    resumo["regras"] = {"revisao": REVISAO, "licencas": sorted(LICENCAS), "fora": FAMILIAS_FORA,
                        "concordancia": CONCORDANCIA, "max_opcoes": MAX_OPCOES, "sal": SAL}
    (H20_DIR / "h20_meta.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: (v if k in ("descartes",) else v) for k, v in resumo.items()
                      if k not in ("elegiveis_por_familia",)}, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
