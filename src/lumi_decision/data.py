"""Download fixado por revisão, conversão para `Case` e atribuição determinística de splits.

Uso:
    lumi-dados baixar            # datasets + chat template/tokenizer do Lumi em revisões fixas
    lumi-dados resumo            # contagens por fonte/split/família
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import string
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

from . import REPO_ROOT
from .schema import Case

DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
SPLITS_CONFIG = REPO_ROOT / "configs" / "splits.toml"

FELHEN_TASKS = ("camara_tema", "factck_veracidade", "faquad_resposta", "juristcu_area",
                "olid_alvo", "olid_ofensivo", "scielo_area")

# Revisões fixadas: mudar qualquer uma delas exige registrar no README e nos resultados.
SOURCES = {
    "felhen": {
        "repo": "felhen-ai/ptbr-typed-decisions-bench", "repo_type": "dataset",
        "revision": "f4028c3712f2eae307bfd9e605746000ce1f1fa3",
        "files": [f"data/{t}/{s}.jsonl" for t in FELHEN_TASKS for s in ("train", "dev", "test")],
    },
    "telepatia": {
        "repo": "telepatia-ai/typed-decisions-pt-es", "repo_type": "dataset",
        "revision": "8c85a4d2017c12599857ad083f87536fa6424596",
        "files": ["data/train.pt.jsonl", "data/test.pt.jsonl"],
    },
    "traces": {
        "repo": "annajuliaasf/tool-calling-traces-ptbr", "repo_type": "dataset",
        "revision": "021b543b8d01a5efa39011fbfda029a90696fdff",
        "files": ["treino.jsonl", "validacao.jsonl", "teste.jsonl", "tools_catalogo.jsonl"],
    },
    # Eikos (CC BY 4.0): `main` depois do PR #2 (770d6bdf), que tirou os documentos do FinEntity.
    # Só `core/train` entra, e só no E3b; nunca é avaliado. Ver `eikos_cases`.
    "eikos": {
        "repo": "caiovicentino1/eikos-decisions", "repo_type": "dataset",
        "revision": "cebb4a26687cb14742fd07c0ebe17387ee51d369",
        "files": ["data/core/train.jsonl"],
    },
    # H17 (Apache-2.0): escolha de função; só avaliação. Ver `harness.bfcl_cases`.
    "bfcl": {
        "repo": "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "repo_type": "dataset",
        "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "files": ["BFCL_v3_multiple.json", "BFCL_v3_live_multiple.json", "BFCL_v3_irrelevance.json",
                  "BFCL_v3_live_irrelevance.json", "possible_answer/BFCL_v3_multiple.json",
                  "possible_answer/BFCL_v3_live_multiple.json"],
    },
    # H17 (Apache-2.0): o mesmo BFCL v3 com os pedidos em pt-PT; só avaliação. Ver `harness.BFCL_PT`.
    "bfcl_pt": {
        "repo": "jgalego/bfcl-pt-pt", "repo_type": "dataset",
        "revision": "1df66cf0e2f9c75ef169744c953ae9eef8ea78a9",
        "files": ["BFCL_v3_multiple.json", "BFCL_v3_live_multiple.json", "BFCL_v3_irrelevance.json",
                  "BFCL_v3_live_irrelevance.json", "possible_answer/BFCL_v3_multiple.json",
                  "possible_answer/BFCL_v3_live_multiple.json"],
    },
    # H20 (só treino): a parte `decider` do DecisionBank; os sha256 das partes e os filtros ficam em `decisionbank.py`.
    "decisionbank": {
        "repo": "jgeuter/DecisionBank", "repo_type": "dataset",
        "revision": "fbeee67758966fe78bfb008b28fc771924c0bc71",
        "files": [f"data/DecisionBank-625k/train-{i:05d}-of-00012.jsonl" for i in range(12)],
    },
    "lumi": {
        "repo": "ceia-br/lumi-4b", "repo_type": "model",
        "revision": "27b30f40b930fd05cee5e1c1f8790f70fa5b816d",
        "files": ["chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "config.json",
                  "generation_config.json"],
    },
}


def source_dir(name: str) -> Path:
    base = ARTIFACTS_DIR if SOURCES[name]["repo_type"] == "model" else DATA_DIR
    return base / name


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(names: list[str] | None = None) -> list[dict]:
    from huggingface_hub import hf_hub_download

    from .harness import SHA256_FIXADOS

    records = []
    for name in names or list(SOURCES):
        spec = SOURCES[name]
        dest = source_dir(name)
        for filename in spec["files"]:
            path = Path(hf_hub_download(spec["repo"], filename, repo_type=spec["repo_type"],
                                        revision=spec["revision"], local_dir=dest))
            sha = sha256_file(path)
            esperado = SHA256_FIXADOS.get(name, {}).get(filename)
            if esperado and sha != esperado:
                raise ValueError(f"{path}: sha256 {sha}, esperado {esperado} (revisão {spec['revision']})")
            records.append({"source": name, "repo": spec["repo"], "revision": spec["revision"],
                            "file": filename, "bytes": path.stat().st_size, "sha256": sha})
            print(f"{name}: {filename}", flush=True)
    manifest = DATA_DIR / "manifesto.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else []
    keep = [r for r in old if (r["source"], r["file"]) not in {(x["source"], x["file"]) for x in records}]
    manifest.write_text(json.dumps(keep + records, indent=2, ensure_ascii=False), encoding="utf-8")
    return records


def load_config(path: Path = SPLITS_CONFIG) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


def bucket(key: str, salt: str) -> float:
    """Número em [0, 1) estável para uma chave; base de todas as divisões aleatórias."""
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16**12


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- agrupamento por texto

DISCARDED = "descartado"  # linha de treino removida por repetir texto de dev/teste ou de família reservada


def text_group(prefix: str, text: str) -> str:
    """Grupo = texto normalizado. O mesmo texto em tarefas diferentes (ex.: as duas OLID) cai no
    mesmo grupo, e grupos nunca podem cruzar splits."""
    norm = " ".join(text.casefold().split())
    return f"{prefix}:txt:{hashlib.sha1(norm.encode()).hexdigest()[:16]}"


def purge_train(cases: list[Case]) -> None:
    """Treino/calibração não podem repetir texto de dev/teste oficiais nem de famílias reservadas.
    Essas linhas viram `descartado` (o teste oficial é preservado). Dev repetido no teste também."""
    protected = {c.group_id for c in cases if c.split in ("dev", "test") or c.held_out}
    test_groups = {c.group_id for c in cases if c.split == "test"}
    for c in cases:
        if c.split in ("train", "calib") and not c.held_out and c.group_id in protected:
            c.meta["descarte"] = "texto em dev/teste/reservada"
            c.split = DISCARDED
        elif c.split == "dev" and c.group_id in test_groups:
            c.meta["descarte"] = "texto também no teste"
            c.split = DISCARDED


def _normalizar(text: str) -> str:
    return " ".join(text.casefold().split())


class TextosProtegidos:
    """H18: textos de avaliação que nenhum caso de treino pode repetir, nem por inteiro (depois de normalizar) nem em
    qualquer sequência de `n` palavras (a regra do `drop_eval_overlap`, para textos de fora das nossas fontes)."""

    def __init__(self, textos, n: int = 13):
        self.n = n
        self.exatos = {_normalizar(t) for t in textos}
        self.grams: set[int] = set()
        for t in textos:
            self.grams |= _shingles(t, n)

    def contem(self, text: str) -> bool:
        return _normalizar(text) in self.exatos or not self.grams.isdisjoint(_shingles(text, self.n))


def _sem_nome(opcao: tuple[str, str]) -> str:
    """"nome: descrição" -> "descrição" (a mesma função com outro nome também conta como repetida)."""
    i, d = opcao
    return d[len(i) + 2:] if d.startswith(f"{i}: ") else d


def purge_ngrams(cases: list[Case], protegidos: TextosProtegidos, motivo: str) -> int:
    """Como o `purge_train`, mas por sobreposição de n-gramas com textos de fora (H18: o BFCL inteiro). Caso ainda
    ativo cujo estado ou alguma opção (com ou sem o nome) repete um texto protegido vira `descartado`. Devolve quantos."""
    k = 0
    for c in cases:
        if c.split == DISCARDED:
            continue
        if protegidos.contem(c.state) or any(protegidos.contem(d) or protegidos.contem(_sem_nome((i, d)))
                                             for i, d in c.options):
            c.split, c.meta["descarte"] = DISCARDED, motivo
            k += 1
    return k


# ---------------------------------------------------------------- Felhen

NOUL_OPTIONS = [("True", "Sim"), ("False", "Não")]


def felhen_cases(cfg: dict) -> list[Case]:
    salt, conf = cfg["salt"], cfg["felhen"]
    held = set(conf["held_out_tasks"])
    cases = []
    calib_frac = {}
    for task in FELHEN_TASKS:
        for split in ("train", "dev", "test"):
            rows = read_jsonl(source_dir("felhen") / "data" / task / f"{split}.jsonl")
            if split == "train":
                calib_frac[task] = min(1.0, conf["calib_per_task"] / max(1, len(rows)))
            for i, row in enumerate(rows):
                if row["type"] == "noul":
                    options, gold = NOUL_OPTIONS, str(bool(row["gold"]))
                else:
                    options, gold = list(row["criteria"].items()), str(row["gold"])
                cases.append(Case(
                    id=f"felhen:{task}:{split}:{i}", group_id=text_group("felhen", row["text"]),
                    source="felhen", family=task, split=split, held_out=task in held, qtype=row["type"],
                    state=row["text"], question=row["instructions"], options=options, gold=gold,
                    meta={"official_split": split},
                ))
    purge_train(cases)
    # Calibração decidida por GRUPO: o limiar do grupo é o maior entre as tarefas vistas em que ele
    # aparece, para que o mesmo texto nunca fique em calib numa tarefa e em treino em outra.
    thr = defaultdict(float)
    for c in cases:
        if c.split == "train" and not c.held_out:
            thr[c.group_id] = max(thr[c.group_id], calib_frac[c.family])
    for c in cases:
        if c.split == "train" and not c.held_out and bucket(c.group_id, salt) < thr[c.group_id]:
            c.split = "calib"
    return cases


# ---------------------------------------------------------------- Typed Decisions PT

def _telepatia_options(q: dict) -> list[tuple[str, str]]:
    if q["type"] == "score":
        return [(str(i), d) for i, d in enumerate(q["criteria"])]
    if q["type"] == "noul":
        # Em noul a instrução é uma afirmação; critérios costumam vir vazios.
        crit = q.get("criteria") or {}
        return [("true", crit.get("true") or "Sim, a afirmação é verdadeira."),
                ("false", crit.get("false") or "Não, a afirmação é falsa.")]
    return [(str(k), d) for k, d in q["criteria"].items()]


def telepatia_cases(cfg: dict) -> list[Case]:
    salt, conf = cfg["salt"], cfg["telepatia"]
    held = set(conf["held_out_workflows"])
    cases = []
    for official in ("train", "test"):
        for row in read_jsonl(source_dir("telepatia") / "data" / f"{official}.pt.jsonl"):
            wf = row["workflow"]
            if official == "test":
                split = "test"
            elif wf in held:
                split = "dev"  # família reservada: usada só para medir transferência
            else:
                b = bucket(row["id"], salt)
                split = "dev" if b < conf["dev_frac"] else (
                    "calib" if b < conf["dev_frac"] + conf["calib_frac"] else "train")
            state = json.dumps(row["state"], ensure_ascii=False, indent=2)
            for key, q in row["questions"].items():
                g = row["gold"][key]
                probs = {str(k): float(v) for k, v in g["probabilities"].items()}
                total = sum(probs.values())
                cases.append(Case(
                    id=f"telepatia:{row['id']}:{key}", group_id=f"telepatia:{row['id']}",
                    source="telepatia", family=wf, split=split, held_out=wf in held,
                    qtype=q["type"], state=state, question=q["instructions"],
                    options=_telepatia_options(q), gold=str(g["label"]),
                    gold_dist={k: v / total for k, v in probs.items()},
                    meta={"official_split": official, "question_key": key,
                          "gold_peak": max(probs.values()) / total},
                ))
    return cases


# ---------------------------------------------------------------- Tool Calling Traces PT-BR

NO_TOOL = ("no_tool", "Responder diretamente, sem chamar nenhuma ferramenta.")
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def _trigrams(text: str) -> Counter:
    t = f"  {' '.join(text.casefold().split())}  "
    return Counter(t[i:i + 3] for i in range(len(t) - 2))


def _cosine(a: Counter, b: Counter) -> float:
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = sum(v * v for v in a.values()) ** 0.5
    nb = sum(v * v for v in b.values()) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def traces_cases(cfg: dict) -> list[Case]:
    salt, conf = cfg["salt"], cfg["traces"]
    base = source_dir("traces")
    tools = {t["nome"]: t for t in read_jsonl(base / "tools_catalogo.jsonl")}
    held_tipos = set(conf["held_out_tipos"])
    held_tools = {n for n, t in tools.items() if t["tipo"] in held_tipos}
    grams = {n: _trigrams(f"{n} {t['descricao']}") for n, t in tools.items()}
    cases = []
    for official, split in (("treino", "train"), ("validacao", "dev"), ("teste", "test")):
        for i, row in enumerate(read_jsonl(base / f"{official}.jsonl")):
            msgs = row["messages"]
            user = next(m["content"] for m in msgs if m["role"] == "user")
            first = next(m["content"] for m in msgs if m["role"] == "assistant")
            m = _TOOL_CALL.search(first)
            gold = json.loads(m[1])["nome_tool"] if m else NO_TOOL[0]
            if gold != NO_TOOL[0] and gold not in tools:
                raise ValueError(f"ferramenta desconhecida {gold} em {official}:{i}")
            held = gold in held_tools
            # Treino nunca mostra ferramentas reservadas, nem como distratoras. Em dev/teste as distratoras
            # vêm do catálogo inteiro: assim "a ferramenta que nunca apareceu no treino" não é sinônimo de
            # gabarito (ver `traces_shortcut_stats`). Mesmo assim o Traces é só diagnóstico para ferramentas
            # inéditas; a conclusão vem de catálogos reservados montados sem olhar o gabarito.
            pool = [n for n in tools if n != gold and (split != "train" or n not in held_tools)]
            q = _trigrams(user)
            rivals = sorted(pool, key=lambda n: (-_cosine(q, grams[n]), n))
            n_rivals = conf["menu_size"] - 1 - (gold != NO_TOOL[0])
            names = ([gold] if gold != NO_TOOL[0] else []) + rivals[:n_rivals]
            options = [(n, f"{n}: {tools[n]['descricao']}") for n in sorted(names)] + [NO_TOOL]
            cid = f"traces:{official}:{i}"
            cases.append(Case(
                id=cid, group_id=text_group("traces", user), source="traces",
                family=tools[gold]["tipo"] if gold in tools else "no_tool",
                split=split, held_out=held, qtype="choice", state=user,
                question="Qual ação o assistente deve tomar para atender ao pedido?",
                options=options, gold=gold,
                meta={"official_split": official,
                      "ferramentas_reservadas_no_menu": sorted(n for n in names if n in held_tools)},
            ))
    purge_train(cases)
    # Calibração: fração dos estados de treino vistos, sorteada por grupo (texto).
    for c in cases:
        if c.split == "train" and not c.held_out and bucket(c.group_id, salt) < conf.get("calib_frac", 0.0):
            c.split = "calib"
    return cases


def traces_shortcut_stats(cases: list[Case]) -> dict:
    """Quanto o atalho "escolha a ferramenta reservada do menu" acertaria, por split de avaliação."""
    out = {}
    for sp in ("dev", "test"):
        held = [c for c in cases if c.split == sp and c.held_out]
        seen = [c for c in cases if c.split == sp and not c.held_out]
        out[sp] = {
            "reservados": len(held),
            "gabarito_e_a_unica_reservada_no_menu": sum(c.meta["ferramentas_reservadas_no_menu"] == [c.gold] for c in held),
            "vistos": len(seen),
            "vistos_com_reservada_no_menu": sum(bool(c.meta["ferramentas_reservadas_no_menu"]) for c in seen),
        }
    return out


# ---------------------------------------------------------------- Eikos (só treino, E3b)

EIKOS_SHA256 = "2e5546946d28a7c9c479cd335752f2ca9ca430c94748fcec3574043c7e04d0b6"  # data/core/train.jsonl
EIKOS_FILTER_VERSION = "eikos-filtro-v1"
# Exclusões por SEMELHANÇA DE TAREFA com as famílias reservadas (mesmo com outro texto e outro nome):
# sem isso, "transferência para família inédita" deixaria de valer. Regex sobre instrução + estado + tópico.
EIKOS_EXCLUDE = {
    "invoice_processing": re.compile(
        r"invoice|fatura|nota fiscal|notas fiscais|purchase order|ordem de compra|pedido de compra|\bPO-?\d"
        r"|accounts payable|contas a pagar|duplicate (payment|charge|bill)|pagamento duplicado|three.?way match",
        re.I),
    "factck_veracidade": re.compile(
        r"fact.?check|checagem|misinformation|disinformation|desinforma|fake news|not[íi]cia falsa"
        r"|veracidade|veracity", re.I),
    "juristcu_area": re.compile(
        r"\bTCU\b|tribunal de contas|ac[óo]rd[ãa]o|jurisprud|court of audit", re.I),
}
EIKOS_EXCLUDE_SOURCES = ("prog_fin:t_three_way",)  # conferência fatura × pedido × recebimento


def _eikos_reason(row: dict) -> str | None:
    if row.get("source") in EIKOS_EXCLUDE_SOURCES:
        return "tarefa: invoice_processing"
    text = f"{row.get('topic', '')}\n{row['instructions']}\n{row['state']}"
    for fam, rx in EIKOS_EXCLUDE.items():
        if rx.search(text):
            return f"tarefa: {fam}"
    if not 2 <= len(row["options"]) <= 26:
        return "nº de opções"
    return None


def eikos_cases(cfg: dict, langs: set[str] | None = None, path: Path | None = None) -> list[Case]:
    """`core/train` do Eikos como casos de treino. Exclusões viram `descartado` com o motivo em
    `meta["descarte"]` (a auditoria conta por motivo). A sobreposição de TEXTO com dev/teste/reservadas
    das outras fontes é tirada depois, em `drop_eval_overlap`, porque precisa delas carregadas.
    `path` só para testes; o arquivo padrão precisa ter o sha256 da revisão fixada."""
    if path is None:
        path = source_dir("eikos") / "data" / "core" / "train.jsonl"
        if sha256_file(path) != EIKOS_SHA256:
            raise ValueError(f"{path} não é a revisão fixada do Eikos (sha256 diferente)")
    cases = []
    for row in read_jsonl(path):
        labels = [o["label"] for o in row["options"]]
        probs = [float(p) for p in row["target_probs"]]
        z = sum(probs)
        reason = _eikos_reason(row)
        if reason is None and langs is not None and row["lang"] not in langs:
            reason = "idioma"
        meta = {"official_split": "train", "lang": row["lang"], "topic": row["topic"],
                "origem": row["source"], "filtro": EIKOS_FILTER_VERSION}
        if reason:
            meta["descarte"] = reason
        cases.append(Case(
            id=f"eikos:{row['id']}", group_id=text_group("eikos", row["state"]), source="eikos",
            family=row["family"], split=DISCARDED if reason else "train", held_out=False,
            qtype=row["question_type"], state=row["state"], question=row["instructions"],
            options=[(o["label"], o.get("description") or o["label"]) for o in row["options"]],
            gold=str(row["expected"]), gold_dist={k: p / z for k, p in zip(labels, probs)} if z > 0 else None,
            meta=meta,
        ))
    return cases


_WORD = re.compile(r"\w+", re.U)


def _shingles(text: str, n: int = 13) -> set[int]:
    w = _WORD.findall(text.casefold())
    return {hash(" ".join(w[i:i + n])) for i in range(max(0, len(w) - n + 1))}


def drop_eval_overlap(train: list[Case], others: list[Case], n: int = 13) -> int:
    """Tira do treino casos cujo estado repete (texto normalizado igual, ou qualquer sequência de `n`
    palavras) um texto de dev/teste/calib ou de família reservada das outras fontes. Devolve quantos."""
    prot = [c for c in others if c.split in ("dev", "test", "calib") or c.held_out]
    exact = {" ".join(c.state.casefold().split()) for c in prot}
    grams = set().union(*(_shingles(c.state, n) for c in prot)) if prot else set()
    k = 0
    for c in train:
        if c.split != "train":
            continue
        if " ".join(c.state.casefold().split()) in exact or not grams.isdisjoint(_shingles(c.state, n)):
            c.split, c.meta["descarte"] = DISCARDED, "texto em avaliação"
            k += 1
    return k


def eikos_audit(cfg: dict | None = None) -> dict:
    """Contagens das exclusões do Eikos, para registro antes do E3b."""
    cfg = cfg or load_config()
    cases = eikos_cases(cfg)
    others = [c for s in ("felhen", "telepatia", "traces") for c in LOADERS[s](cfg)]
    n_overlap = drop_eval_overlap(cases, others)
    kept = [c for c in cases if c.split == "train"]
    return {
        "revisao": SOURCES["eikos"]["revision"], "filtro": EIKOS_FILTER_VERSION, "linhas": len(cases),
        "mantidas": len(kept), "por_motivo": dict(Counter(c.meta.get("descarte") for c in cases if c.split != "train")),
        "sobreposicao_texto": n_overlap,
        "mantidas_por_idioma": dict(Counter(c.meta["lang"] for c in kept)),
        "mantidas_por_familia": dict(Counter(c.family for c in kept).most_common()),
        "mantidas_por_tipo": dict(Counter(c.qtype for c in kept)),
        "descartadas_por_familia_eikos": dict(Counter(c.family for c in cases if c.split != "train").most_common()),
    }


# ---------------------------------------------------------------- ferramentas (H18, só treino)

# Escolha de função de fora do BFCL. As duas são Apache-2.0 (cartão e API do Hugging Face, conferidos em 08/12/2026).
# Revisão e sha256 do arquivo (LFS) fixados; baixar com `python scripts/baixar_ferramentas.py`.
FERRAMENTAS = {
    "toolace": {"repo": "Team-ACE/ToolACE", "revision": "6bda777c88d21e5a204703c1ee45597a8fa4f734",
                "arquivo": "data.json", "licenca": "apache-2.0",
                "sha256": "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e"},
    "glaive": {"repo": "glaiveai/glaive-function-calling-v2", "revision": "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac",
               "arquivo": "glaive-function-calling-v2.json", "licenca": "apache-2.0",
               "sha256": "e9b5d671812b5ca2fbd7b625a37d5c99a19576c37252cdc806defe256aea6dad"},
}
FERRAMENTAS_NENHUMA = 0.10  # fração de casos com a função certa tirada (Hammer, 2410.04587: ótimo perto de 10%)
FERRAMENTAS_MASCARA = 0.0   # fração de casos com os nomes das funções trocados por cadeias aleatórias (Hammer)
FERRAMENTAS_ESCLARECER = 0.0  # H18b: fração de "nenhuma" natural (falta informação / sem chamada) no total
FERRAMENTAS_TIPOS_NATURAIS = "falta_info,sem_chamada"  # H24: tipos de "nenhuma" natural que entram na fração
FERRAMENTAS_PARES = 0.0  # H25: fração dos casos com chamada que viram um par near-miss (ver `ferramentas_cases`)
FERRAMENTAS_PROXIMOS_MIN = 0.2  # H25: cosseno mínimo com a certa para um distrator "do mesmo assunto"
FERRAMENTAS_PROXIMOS_AMOSTRA = 600  # H25: funções do pool sorteadas por caso para procurar as do mesmo assunto
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
_GLAIVE_TURNO = re.compile(r"(?:^|\n)[ \t]*(USER|ASSISTANT|FUNCTION RESPONSE):[ \t]?")
_GLAIVE_CHAMADA = re.compile(r"<functioncall>\s*\{\s*\"name\"\s*:\s*\"([^\"]+)\"")
_TOOLACE_CHAMADA = re.compile(r"^\[\s*[^\[\]()]+\(")
_ROTULO = {"user": "Usuário", "assistant": "Assistente"}  # como o `harness._estado` do BFCL


def _chave_funcao(nome: str) -> str:
    """"get_weather", "Get Weather" e "getWeather" são a mesma função para o menu."""
    return re.sub(r"[\W_]+", "", nome.casefold())


class _Tfidf:
    """Cosseno de palavras com peso TF-IDF (IDF do pool da fonte). Separa "mesma função com outro nome" de "mesmo
    molde de descrição" ("Retrieve detailed information about..."), o que o cosseno de trigramas não faz."""

    def __init__(self, textos):
        self.df = Counter(w for t in textos for w in set(self.palavras(t)))
        self.n = len(textos)
        self.cache = {}

    @staticmethod
    def palavras(text: str) -> list[str]:
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)  # camelCase -> palavras
        return [w for w in re.findall(r"[a-z0-9]+", text.casefold()) if len(w) > 1]

    def vetor(self, text: str) -> dict:
        if text not in self.cache:
            v = {w: c * math.log((self.n + 1) / (self.df.get(w, 0) + 1)) for w, c in Counter(self.palavras(text)).items()}
            z = math.sqrt(sum(x * x for x in v.values()))
            self.cache[text] = {w: x / z for w, x in v.items()} if z else {}
        return self.cache[text]

    def cos(self, a: str, b: str) -> float:
        va, vb = self.vetor(a), self.vetor(b)
        return sum(x * vb.get(w, 0.0) for w, x in va.items())


def _json_ou_jsonl(path: Path) -> list:
    text = path.read_text(encoding="utf-8")
    return json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]


def _funcoes_do_sistema(sistema: str) -> list[dict]:
    """Funções em JSON no prompt de sistema: objetos soltos (glaive) ou uma lista (ToolACE)."""
    dec, out, i = json.JSONDecoder(), [], 0
    while True:
        js = [k for k in (sistema.find("{", i), sistema.find("[", i)) if k >= 0]
        if not js:
            return out
        try:
            obj, i = dec.raw_decode(sistema, min(js))
        except json.JSONDecodeError:
            i = min(js) + 1
            continue
        for f in obj if isinstance(obj, list) else [obj]:
            if (isinstance(f, dict) and isinstance(f.get("name"), str) and f["name"].strip()
                    and ("description" in f or "parameters" in f)):
                out.append(f)


def _turnos_glaive(chat: str) -> list[tuple[str, str]]:
    partes = _GLAIVE_TURNO.split(chat)
    papel = {"USER": "user", "ASSISTANT": "assistant", "FUNCTION RESPONSE": "tool"}
    return [(papel[partes[k]], partes[k + 1].replace("<|endoftext|>", "").strip()) for k in range(1, len(partes) - 1, 2)]


def _chamadas_glaive(text: str, nomes: list[str]) -> list[str | None] | None:
    achadas = _GLAIVE_CHAMADA.findall(text)
    return [n if n in nomes else None for n in achadas] or None


def _chamadas_toolace(text: str, nomes: list[str]) -> list[str | None] | None:
    """`[Nome A(x=1), Nome B(y="a, b")]` -> ["Nome A", "Nome B"]. None se o turno não é uma chamada; None dentro da
    lista para uma chamada a função fora do menu. Os nomes podem ter espaços, então casam pelo prefixo `nome(`."""
    t = text.strip()
    if not (t.endswith("]") and _TOOLACE_CHAMADA.match(t)):
        return None
    partes, cur, prof, aspas, esc = [], [], 0, None, False
    for ch in t[1:-1]:
        if esc:
            esc = False
        elif aspas:
            if ch == "\\":
                esc = True
            elif ch == aspas:
                aspas = None
        elif ch in "\"'":
            aspas = ch
        elif ch in "([{":
            prof += 1
        elif ch in ")]}":
            prof -= 1
        elif ch == "," and prof == 0:
            partes.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    partes.append("".join(cur).strip())
    out = []
    for p in partes:
        cands = [n for n in nomes if p.startswith(n + "(") and p.endswith(")")]
        out.append(max(cands, key=len) if cands else None)
    return out


_OUTRA_CHAMADA = re.compile(r"<functioncall>|\bto=\s*\w|\{\s*\"name\"\s*:")


def _sinal_de_chamada(turnos: list[tuple[str, str]], nomes: list[str]) -> bool:
    """Há chamada que o leitor não entendeu? (resposta de função, `AI to=f: {...}` e `{"name": ...}` do glaive, `f(`).
    Citar o nome sem parênteses não conta ("faltam argumentos para chamar `f`" é justamente o caso que queremos)."""
    if any(p not in _ROTULO for p, _ in turnos):
        return True
    fala = "\n".join(t for p, t in turnos if p == "assistant")
    return bool(_OUTRA_CHAMADA.search(fala)) or any(re.search(re.escape(n) + r"\s*\(", fala) for n in nomes)


def _primeiro_pedido(turnos: list[tuple[str, str]], tipo: str) -> dict | None:
    """As falas até a primeira do usuário (inclusive), para um caso "nenhuma" natural; None se não der."""
    j = next((k for k, (p, _) in enumerate(turnos) if p == "user"), None)
    if j is None or any(p not in _ROTULO for p, _ in turnos[: j + 1]):
        return None
    estado = "\n".join(f"{_ROTULO[p]}: {t}" for p, t in turnos[: j + 1])
    return None if _CJK.search(estado) else {"tipo": tipo, "estado": estado, "usuario": [turnos[j][1]]}


def _registro_ferramenta(origem: str, i: int, row: dict) -> dict:
    """Uma linha da fonte -> {funções do menu, turnos até a 1ª chamada, função chamada} ou {"motivo": ...}.
    O caso principal é o pedido até a PRIMEIRA chamada. Em "natural" vai o caso "nenhuma" que a própria conversa dá
    (H18b; o BFCL conta "falta informação para chamar" como "nenhuma"):
    - `falta_info`: o assistente pediu esclarecimento antes de chamar; o caso para na primeira fala do usuário.
    - `sem_chamada`: a conversa tem menu e nenhuma chamada (o assistente respondeu direto ou só pediu dados)."""
    funcs = [dict(f, name=f["name"].strip()) for f in _funcoes_do_sistema(row.get("system") or "")]
    if origem == "glaive":
        turnos, achar = _turnos_glaive(row.get("chat") or ""), _chamadas_glaive
    else:
        papel = {"user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant"}
        turnos = [(papel.get(t.get("from"), "tool"), str(t.get("value", "")).strip()) for t in row.get("conversations") or []]
        achar = _chamadas_toolace
    reg = {"origem": origem, "i": i, "funcs": funcs}  # as funções entram no pool mesmo se a linha for descartada
    nomes = [f["name"] for f in funcs]
    if not funcs:
        return reg | {"motivo": "sem funções no menu"}
    if len({_chave_funcao(n) for n in nomes}) != len(nomes) or any(_chave_funcao(n) == "nenhuma" for n in nomes):
        return reg | {"motivo": "nomes de função repetidos"}
    for k, (papel_k, text) in enumerate(turnos):
        chamadas = achar(text, nomes) if papel_k == "assistant" else None
        if chamadas is not None:
            break
    else:
        reg["motivo"] = "sem chamada"
        # Chamada que o leitor não entendeu viraria um "nenhuma" falso: só conversa sem nenhum sinal de chamada.
        if not _sinal_de_chamada(turnos, nomes):
            nat = _primeiro_pedido(turnos, "sem_chamada")
            if nat:
                reg["natural"] = nat
        return reg
    if None in chamadas:
        return reg | {"motivo": "chamada fora do menu"}
    if len(set(chamadas)) > 1:
        return reg | {"motivo": "várias funções na mesma chamada"}
    antes = turnos[:k]
    if any(p not in _ROTULO for p, _ in antes):
        return reg | {"motivo": "resposta de função antes da chamada"}
    usuario = [t for p, t in antes if p == "user"]
    if not usuario:
        return reg | {"motivo": "sem pedido do usuário"}
    estado = "\n".join(f"{_ROTULO[p]}: {t}" for p, t in antes)
    if _CJK.search(estado):
        return reg | {"motivo": "idioma"}
    reg |= {"gold": chamadas[0], "estado": estado, "usuario": usuario}
    # Houve resposta sem chamada entre o 1º pedido e a chamada: o 1º pedido sozinho não bastava.
    if len(usuario) >= 2 and not _sinal_de_chamada(antes, nomes):
        nat = _primeiro_pedido(antes, "falta_info")
        if nat:
            reg["natural"] = nat
    return reg


def textos_bfcl(cfg: dict | None = None, base: Path | None = None, conferir: bool = True) -> list[str]:
    """Os textos do BFCL inteiro (as 4 categorias, inclusive os casos descartados): o estado, cada fala sem o rótulo
    e cada função com a descrição completa, com e sem o nome. É o que a descontaminação da H18 protege."""
    from .harness import NENHUMA, bfcl_cases

    out = []
    for c in bfcl_cases(cfg, base=base, conferir=conferir, max_desc=10**9):
        out.append(c.state)
        out += [re.sub(r"^\w+: ", "", ln) for ln in c.state.splitlines() if ln.strip()]
        fs = [o for o in c.options if o[0] != NENHUMA[0]]
        out += [d for _, d in fs] + [s for s in map(_sem_nome, fs) if s.strip()]
    return out


def ferramentas_cases(cfg: dict, nenhuma: float | None = None, mascara: float | None = None,
                      esclarecer: float | None = None, base: Path | None = None, bfcl_base: Path | None = None,
                      conferir: bool = True, tipos_naturais: str | None = None,
                      pares: float | None = None) -> list[Case]:
    """H18: escolha de função (ToolACE + glaive) como decisão tipada, no formato do `harness.bfcl_cases`.

    - Estado: as falas até a primeira chamada de função ("Usuário: ..."). Pergunta e opção "nenhuma" do BFCL.
    - Menu: a função chamada + k distratores (k de 3 a 7, sorteado por caso). Primeiro as outras funções do próprio
      menu da conversa, depois as do pool comum da mesma fonte (um pool só misturaria estilos de nome e daria um
      atalho). Nenhum distrator tem o nome da certa nem descrição parecida com a dela (cosseno TF-IDF >=
      `similaridade_max`); os do pool também não podem lembrar o pedido (>= `similaridade_pedido_max`). Assim não há
      duas respostas certas, nem um "nenhuma" falso.
    - "Nenhuma" no estilo Hammer: numa fração `nenhuma` dos casos com chamada (sorteio por id), a certa sai e entra
      mais um distrator; o gabarito vira "nenhuma". O nº de opções é sempre k + 2, para não denunciar o gabarito. O
      sorteio é por limiar no mesmo hash: os casos do braço de 10% estão todos no de 20%.
    - "Nenhuma" natural (H18b; o BFCL conta "falta informação para chamar" como "nenhuma"), numa fração `esclarecer`
      do total de casos de cada fonte, separada da fabricada:
      `falta_info` = conversa em que o assistente pediu esclarecimento antes de chamar, cortada na primeira fala do
      usuário, com o mesmo menu do caso com chamada (a certa continua lá) e no mesmo grupo dele (mesmo split);
      `sem_chamada` = conversa com menu e sem chamada, na primeira fala do usuário, com as funções dela + o pool.
      Os que sobram fora da fração ficam `descartado` ("fora da fração de esclarecer"), para a auditoria contá-los.
      A fração é um prefixo da mesma ordem por hash: os casos de 10% estão todos nos de 20%.
      `tipos_naturais` (H24, padrão "falta_info,sem_chamada"): quais tipos entram na fração; os outros saem
      ("tipo de natural fora do braço"). O `falta_info` tem a certa no menu e gabarito "nenhuma".
    - Pares near-miss (H25; o `none_pair` do Kev e o near-miss de arXiv 2610.35981): numa fração `pares` dos casos com
      chamada (não os de "nenhuma" fabricado), o menu vira k distratores do mesmo assunto (cosseno com a certa entre
      `FERRAMENTAS_PROXIMOS_MIN` e `similaridade_max`, os mais parecidos primeiro, podendo lembrar o pedido) + a certa,
      e entra um gêmeo `<id>:par_sem` com o mesmo pedido e k + 1 distratores do mesmo assunto, gabarito "nenhuma".
      Os dois ficam no mesmo grupo (mesmo split). Sem distratores do mesmo assunto suficientes, o caso fica como era.
      O teto por família do treino sorteia por id, então pode separar os gêmeos.
    - Máscara (Hammer): numa fração `mascara` dos casos, os nomes de TODAS as funções do menu viram cadeias aleatórias.
    - Descontaminação: pedido ou função que repete texto do BFCL (inteiro ou 13 palavras seguidas) sai; a função sai
      também do pool. No fim, `purge_ngrams` confere de novo os casos montados.
    - Split train/dev por grupo com o sal de `[ferramentas]` em configs/splits.toml; texto repetido fica só na
      primeira ocorrência (os casos com chamada vêm antes, então um texto com chamada nunca vira "nenhuma"). Nada é
      reservado: é fonte só de treino (o dev é sanidade).

    `base`, `bfcl_base` e `conferir=False` só para testes."""
    from .harness import MAX_DESC, NENHUMA, PERGUNTA_BFCL, _descricao

    conf = cfg["ferramentas"]
    salt = conf["salt"]
    nenhuma = conf.get("nenhuma", FERRAMENTAS_NENHUMA) if nenhuma is None else nenhuma
    mascara = conf.get("mascara", FERRAMENTAS_MASCARA) if mascara is None else mascara
    esclarecer = conf.get("esclarecer", FERRAMENTAS_ESCLARECER) if esclarecer is None else esclarecer
    tipos_naturais = conf.get("tipos_naturais", FERRAMENTAS_TIPOS_NATURAIS) if tipos_naturais is None else tipos_naturais
    tipos = {t.strip() for t in tipos_naturais.split(",") if t.strip()}
    pares = conf.get("pares", FERRAMENTAS_PARES) if pares is None else pares
    if not 0.0 <= pares <= 1.0:
        raise ValueError(f"fração inválida: pares={pares}")
    if not tipos <= {"falta_info", "sem_chamada"}:
        raise ValueError(f"tipos_naturais inválido: {tipos_naturais}")
    if not (0.0 <= nenhuma < 1.0 and 0.0 <= mascara <= 1.0 and 0.0 <= esclarecer < 1.0):
        raise ValueError(f"frações inválidas: nenhuma={nenhuma}, mascara={mascara}, esclarecer={esclarecer}")
    kmin, kmax = conf["distratores"]
    base = base or DATA_DIR / "ferramentas"
    regs = []
    for origem, spec in FERRAMENTAS.items():
        path = base / origem / spec["arquivo"]
        if conferir and sha256_file(path) != spec["sha256"]:
            raise ValueError(f"{path} não é a revisão fixada de {spec['repo']} (sha256 diferente)")
        regs += [_registro_ferramenta(origem, i, row) for i, row in enumerate(_json_ou_jsonl(path))]

    prot = TextosProtegidos(textos_bfcl(cfg, base=bfcl_base, conferir=conferir), conf.get("ngrama", 13))
    sujas = set()
    for r in regs:  # função que repete texto do BFCL, com ou sem o nome (qualquer versão com esse nome), sai de tudo
        for f in r["funcs"]:
            d = _descricao(f, 10**9)
            if prot.contem(d) or (_sem_nome((f["name"], d)).strip() and prot.contem(_sem_nome((f["name"], d)))):
                sujas.add(_chave_funcao(f["name"]))
    # Um pool por fonte: misturar daria um atalho de estilo (glaive em snake_case, ToolACE em "Title Case").
    pools, tfidf = {}, {}
    for origem in FERRAMENTAS:
        p = {}
        for r in regs:
            if r["origem"] == origem:
                for f in r["funcs"]:
                    p.setdefault(_chave_funcao(f["name"]), (f["name"], _descricao(f, MAX_DESC)))
        tfidf[origem] = _Tfidf([d for _, d in p.values()])
        pools[origem] = [v for k, v in sorted(p.items()) if k not in sujas and k != "nenhuma" and not _CJK.search(v[1])]

    def sortear_proximos(cid, r, certa, n):
        """H25: até n distratores do pool do mesmo assunto da certa (cosseno em [PROXIMOS_MIN, similaridade_max)),
        os mais parecidos primeiro, numa amostra fixa do pool."""
        sim, pool = tfidf[r["origem"]], pools[r["origem"]]
        amostra = random.Random(f"{salt}:proximos:{cid}").sample(pool, min(len(pool), FERRAMENTAS_PROXIMOS_AMOSTRA))
        usadas, cand = {_chave_funcao(certa[0])}, []
        for f in amostra:
            ch = _chave_funcao(f[0])
            if ch in usadas or ch in sujas:
                continue
            c = sim.cos(certa[1], f[1])
            if FERRAMENTAS_PROXIMOS_MIN <= c < conf["similaridade_max"]:
                cand.append((-c, f[0], f))
                usadas.add(ch)
        return [f for _, _, f in sorted(cand)[:n]]

    def sortear(cid, r, usuario, certa, n):
        """Até n distratores: as funções da própria conversa primeiro, depois o pool da fonte."""
        sim, pool, pedido = tfidf[r["origem"]], pools[r["origem"]], " ".join(usuario)
        usadas = {_chave_funcao(certa[0])} if certa else set()
        fs = [(f["name"], _descricao(f, MAX_DESC)) for f in sorted(r["funcs"], key=lambda f: f["name"])]
        rng = random.Random(f"{salt}:{cid}")
        proprias = [f for f in fs if not certa or f[0] != certa[0]]
        rng.shuffle(proprias)
        dist = []

        def aceita(f, do_pool):
            ch = _chave_funcao(f[0])
            return (ch not in usadas and ch not in sujas
                    and (not certa or sim.cos(certa[1], f[1]) < conf["similaridade_max"])
                    and (not do_pool or sim.cos(pedido, f[1]) < conf["similaridade_pedido_max"]))

        for f in proprias:
            if len(dist) < n and aceita(f, False):
                dist.append(f)
                usadas.add(_chave_funcao(f[0]))
        for _ in range(50 * n):
            if len(dist) >= n or not pool:
                break
            f = pool[rng.randrange(len(pool))]
            if aceita(f, True):
                dist.append(f)
                usadas.add(_chave_funcao(f[0]))
        return dist

    def montar(cid, menu, gold, meta):
        """Máscara (numa fração) e ordem canônica por hash; devolve as opções e o gabarito."""
        if bucket(cid, f"{salt}:mascara") < mascara:
            rm, novos, tomados = random.Random(f"{salt}:mascara:{cid}"), {}, {NENHUMA[0]}
            for nome, _ in menu:
                novo = NENHUMA[0]
                while novo in tomados:
                    novo = rm.choice(string.ascii_lowercase) + "".join(
                        rm.choices(string.ascii_lowercase + string.digits, k=rm.randint(5, 11)))
                novos[nome] = novo
                tomados.add(novo)
            menu = [(novos[n], novos[n] + d[len(n):]) for n, d in menu]
            gold = novos.get(gold, gold)
            meta["mascara"] = True
        menu = sorted(menu, key=lambda f: hashlib.sha256(f"{salt}:{cid}:{f[0]}".encode()).hexdigest())
        meta["n_funcoes"] = len(menu)
        return menu + [NENHUMA], gold

    def caso(cid, grupo, r, estado, opcoes, gold, meta, motivo):
        if motivo:
            meta["descarte"] = motivo
        return Case(id=cid, group_id=grupo, source="ferramentas", family=r["origem"],
                    split=DISCARDED if motivo else ("dev" if bucket(grupo, salt) < conf["dev_frac"] else "train"),
                    held_out=False, qtype="choice", state=estado, question=PERGUNTA_BFCL, options=opcoes, gold=gold,
                    meta=meta)

    def meta0(r):
        return {"official_split": "train", "origem": r["origem"], "fonte": FERRAMENTAS[r["origem"]]["revision"]}

    textos, cases, naturais = set(), [], []
    # 1ª passada: os casos com chamada (e o "nenhuma" fabricado). Guarda o que os naturais vão precisar.
    for r in regs:
        cid = f"ferramentas:{r['origem']}:{r['i']}"
        if r.get("motivo") == "sem chamada" and "natural" in r:
            naturais.append((r, cid, None, None))  # o caso desta conversa é o natural
            continue
        meta, estado = meta0(r), r.get("estado", "")
        grupo = text_group("ferramentas", estado) if estado else cid
        motivo = r.get("motivo")
        if motivo is None and _chave_funcao(r["gold"]) in sujas:
            motivo = "função no BFCL"
        if motivo is None and (prot.contem(estado) or any(prot.contem(u) for u in r["usuario"])):
            motivo = "pedido no BFCL"
        if motivo is None and grupo in textos:
            motivo = "texto repetido"
        opcoes, gold = [NENHUMA], NENHUMA[0]
        if motivo is None:
            textos.add(grupo)
            certa = next((f["name"], _descricao(f, MAX_DESC)) for f in r["funcs"] if f["name"] == r["gold"])
            k = kmin + min(kmax - kmin, int(bucket(cid, f"{salt}:k") * (kmax - kmin + 1)))
            dist = sortear(cid, r, r["usuario"], certa, k + 1)
            if len(dist) <= k:
                motivo = "poucos distratores"
            else:
                fab = bucket(cid, f"{salt}:nenhuma") < nenhuma
                meta.update({"funcao_certa": certa[0], "nenhuma_fabricada": fab})
                prox = (sortear_proximos(cid, r, certa, k + 1)
                        if not fab and pares > 0 and bucket(cid, f"{salt}:pares") < pares else [])
                if len(prox) > k:  # H25: par near-miss, com a certa aqui e sem ela no gêmeo
                    meta["par"] = "com"
                    opcoes, gold = montar(cid, prox[:k] + [certa], certa[0], meta)
                    m2 = meta0(r) | {"funcao_certa": certa[0], "nenhuma_fabricada": False, "par": "sem"}
                    o2, _ = montar(f"{cid}:par_sem", prox[: k + 1], NENHUMA[0], m2)
                    cases.append(caso(f"{cid}:par_sem", grupo, r, estado, o2, NENHUMA[0], m2, None))
                else:
                    opcoes, gold = montar(cid, dist[: k + 1] if fab else dist[:k] + [certa],
                                          NENHUMA[0] if fab else certa[0], meta)
                if r.get("natural"):  # falta_info: o mesmo menu do caso com chamada (com a certa)
                    naturais.append((r, cid, grupo, (dist[:k] + [certa], certa)))
        cases.append(caso(cid, grupo, r, estado, opcoes, gold, meta, motivo))

    # 2ª passada: os "nenhuma" naturais, depois de todos os textos com chamada.
    for r, cid_pai, grupo_pai, herdado in naturais:
        nat = r["natural"]
        cid = f"{cid_pai}:falta_info" if nat["tipo"] == "falta_info" else cid_pai
        chave = text_group("ferramentas", nat["estado"])
        meta = meta0(r) | {nat["tipo"]: True, "nenhuma_fabricada": False}
        motivo, opcoes = None, [NENHUMA]
        if prot.contem(nat["estado"]) or any(prot.contem(u) for u in nat["usuario"]):
            motivo = "pedido no BFCL"
        elif chave in textos:
            motivo = "texto repetido"
        else:
            textos.add(chave)
            if herdado:
                menu, certa = herdado
                meta["funcao_certa"] = certa[0]
            else:
                k = kmin + min(kmax - kmin, int(bucket(cid, f"{salt}:k") * (kmax - kmin + 1)))
                menu = sortear(cid, r, nat["usuario"], None, k + 1)
                if len(menu) <= k:
                    motivo = "poucos distratores"
            if motivo is None:
                opcoes, _ = montar(cid, list(menu), NENHUMA[0], meta)
        cases.append(caso(cid, grupo_pai or chave, r, nat["estado"], opcoes, NENHUMA[0], meta, motivo))

    purge_ngrams(cases, prot, "texto no BFCL (checagem final)")
    # Fração dos naturais: e = naturais / (com chamada + naturais) em cada fonte; o resto fica de fora, contado.
    for origem in FERRAMENTAS:
        for c in cases:
            if c.family == origem and c.split != DISCARDED and _natural(c) and _natural(c) not in tipos:
                c.split, c.meta["descarte"] = DISCARDED, "tipo de natural fora do braço"
        da = [c for c in cases if c.family == origem and c.split != DISCARDED]
        nat = sorted((c for c in da if _natural(c)),
                     key=lambda c: hashlib.sha256(f"{salt}:esclarecer:{c.id}".encode()).hexdigest())
        cota = min(len(nat), round(esclarecer * (len(da) - len(nat)) / (1.0 - esclarecer)))
        for c in nat[cota:]:
            c.split, c.meta["descarte"] = DISCARDED, FORA_DA_FRACAO
    return cases


FORA_DA_FRACAO = "fora da fração de esclarecer"


def _natural(c: Case) -> str:
    """"falta_info", "sem_chamada" ou "" (caso com chamada)."""
    return "falta_info" if c.meta.get("falta_info") else ("sem_chamada" if c.meta.get("sem_chamada") else "")


def ferramentas_audit(cfg: dict | None = None, **kw) -> dict:
    """Contagens do loader `ferramentas` (frações padrão, salvo `kw`), para registro antes da H18."""
    cfg = cfg or load_config()
    cases = ferramentas_cases(cfg, **kw)
    ativos = [c for c in cases if c.split != DISCARDED]
    rot = lambda c: f"{c.family}|{_natural(c)}" if _natural(c) else c.family  # noqa: E731
    return {
        "fontes": {o: {k: s[k] for k in ("repo", "revision", "licenca", "sha256")} for o, s in FERRAMENTAS.items()},
        "config": cfg["ferramentas"], "nenhuma": kw.get("nenhuma", FERRAMENTAS_NENHUMA),
        "esclarecer": kw.get("esclarecer", FERRAMENTAS_ESCLARECER),
        "linhas": dict(Counter(c.family for c in cases if not c.id.endswith(":falta_info"))),
        "por_split": {f"{o}|{sp}": n for (o, sp), n in sorted(Counter((rot(c), c.split) for c in cases).items())},
        "descartes": {f"{o}|{m}": n for (o, m), n in sorted(Counter((rot(c), c.meta.get("descarte"))
                                                                    for c in cases if c.split == DISCARDED).items())},
        # Naturais que passaram por tudo (descontaminação, texto repetido, distratores): o teto de qualquer braço.
        "naturais_disponiveis": dict(Counter(rot(c) for c in cases if _natural(c) and (
            c.split != DISCARDED or c.meta.get("descarte") == FORA_DA_FRACAO))),
        "gabarito_nenhuma": sum(c.gold == "nenhuma" for c in ativos),
        "nenhuma_fabricada": sum(bool(c.meta.get("nenhuma_fabricada")) for c in ativos),
        "nenhuma_natural": dict(Counter(_natural(c) for c in ativos if _natural(c))),
        "mascarados": sum(bool(c.meta.get("mascara")) for c in ativos),
        "n_opcoes": dict(sorted(Counter(len(c.options) for c in ativos).items())),
        "funcoes_certas_distintas": len({_chave_funcao(c.meta["funcao_certa"]) for c in ativos
                                         if c.meta.get("funcao_certa")}),
    }


# ---------------------------------------------------------------- provas (VestBench-Jev), só avaliação

VESTBENCH = {"repo": "danielpedrozo/vestbench-jev", "revision": "64b3a109ff713c9e38018358b9fb465338d2c91d"}  # tag v1.3
VESTBENCH_PARQUET_SHA256 = {
    "enem": "d4e0f263241795190ca45cf13b4ea57791eac8fd2f6e12eb2f3d19280f7ad91e",
    # H22: provas fora do ENEM, só para o replay com as respostas do Lumi (scripts/h22_replay.py)
    "comvest": "860bbc70a446b33ba31b93afb5a42592f742fb38363a9cca4d8b1994c19fba29",
    "fuvest": "ddde4946c26d7e69a0de90619129a35f0f68801ddf27a98bd1bd4cabc3224d2a",
    "oab": "bd4c7921f9948de79a43eccff8f2720105f18d3d8944ae44217fc17d6528740d",
    "poscomp": "b325efc6ec0572e93f25527d2344290d4c7a5e8233530293a5fb087321cc42ea",
    "revalida": "a5be86676d31f33b737a93cde69c3dea02111e93eba6507db547469e4bf3d825",
}
VESTBENCH_JSONL_SHA256 = {  # saída de convert_vestbench
    "enem": "84c6f33c4af354750b3781c1becfc5a09fd53b60dc4943407f4373a302c51a82",
    "comvest": "638e7621b57b245f1b71f569da2f4d8bc17eab0134f9f3324a7251bec2e84ef2",
    "fuvest": "c15f803dcdc99c81cca043fe99dc1a67c0579aba6e1973f0a839b415ed16d5cf",
    "oab": "baca6bfcdd27215344eb00a93dd57159414276cac4dd0926154cb11945d70ef9",
    "poscomp": "4c455ac03b096cceb880667a8f3e2b1b799e0100601baaa97fd7f9a302f8db5a",
    "revalida": "185cc8e2fe106366fffbd6d21d1823018d41ae66ce8ddecf297297f99a1a68f9",
}
VESTBENCH_SALT = "vestbench-metades-v1"  # metade "explorar" x metade "confirmar" (intocada até as receitas congelarem)
# Alternativa que cita outras por posição ("A e C.", "todas as anteriores") muda de sentido ao inverter a ordem.
_POSICIONAL = re.compile(
    r"(todas|nenhuma)\s+(as|das)\s+(alternativas|anteriores|op[çc][õo]es|acima)"
    r"|^\s*\(?[a-e]\)?\s*(e|,)\s*\(?[a-e]\)?\s*\.?\s*$|\b(acima|anteriores)\s*\.?\s*$", re.I)


def convert_vestbench(exam: str) -> Path:
    """Parquet do VestBench-Jev (revisão fixada) -> JSONL só com as questões válidas. Roda no PC (pyarrow);
    o cluster lê o JSONL. Confere o sha256 do parquet baixado."""
    import pyarrow.parquet as pq

    src = DATA_DIR / "vestbench" / "raw" / f"{exam}.parquet"
    if sha256_file(src) != VESTBENCH_PARQUET_SHA256[exam]:
        raise ValueError(f"{src} não é o parquet da revisão fixada")
    out = DATA_DIR / "vestbench" / f"{exam}.jsonl"
    rows = [r for r in pq.read_table(src).to_pylist() if not r["excluded"]]
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "exam": r["exam"], "edition": r["exam_edition"], "year": r["year"],
                                "state": r["state"], "instructions": r["instructions"],
                                "options": [[o["label"], o["text"]] for o in r["options"]], "answer": r["answer"],
                                "has_latex": r["has_latex"]}, ensure_ascii=False) + "\n")
    return out


def vestbench_cases(cfg: dict, exam: str = "enem") -> list[Case]:
    """Questões válidas de uma prova como casos de AVALIAÇÃO (held_out; nunca treinam). Split `explorar` ou
    `confirmar` por hash do id; alternativas com referência posicional viram `descartado` (motivo registrado)."""
    path = DATA_DIR / "vestbench" / f"{exam}.jsonl"
    if sha256_file(path) != VESTBENCH_JSONL_SHA256[exam]:
        raise ValueError(f"{path} não corresponde à conversão fixada (sha256)")
    cases = []
    for r in read_jsonl(path):
        pos = any(_POSICIONAL.search(txt) for _, txt in r["options"])
        split = "explorar" if bucket(r["id"], VESTBENCH_SALT) < 0.5 else "confirmar"
        meta = {"edicao": r["edition"], "ano": r["year"], "latex": r["has_latex"], "fonte": VESTBENCH["revision"]}
        if pos:
            meta["descarte"] = "alternativa com referência posicional"
        cases.append(Case(
            id=f"vestbench:{r['id']}", group_id=f"vestbench:{r['id']}", source=f"vestbench_{exam}", family=exam,
            split=DISCARDED if pos else split, held_out=True, qtype="choice", state=r["state"],
            question=r["instructions"], options=[tuple(o) for o in r["options"]], gold=str(r["answer"]), meta=meta,
        ))
    return cases


# ---------------------------------------------------------------- arquivo de casos (ex.: piloto)

def file_cases(path: Path) -> list[Case]:
    """Lê casos no formato do piloto (lista JSON com id/group/task/text/question/options/gold)
    ou no formato `Case.to_dict()` (JSON ou JSONL)."""
    text = path.read_text(encoding="utf-8")
    rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    cases = []
    for r in rows:
        if "source" in r:
            cases.append(Case.from_dict(r))
            continue
        cases.append(Case(
            id=r["id"], group_id=r["id"], source="arquivo", family=r.get("task", r.get("group", "")),
            split="dev", held_out=False, qtype="choice", state=r["text"], question=r["question"],
            options=[tuple(o) for o in r["options"]], gold=str(r["gold"]), meta={"group": r.get("group")},
        ))
    return cases


def _f3_cases(cfg: dict) -> list[Case]:
    from .f3 import f3_cases
    return f3_cases(cfg)


def _res2_cases(cfg: dict) -> list[Case]:
    from .res2 import res2_cases
    return res2_cases(cfg)


def _bfcl_cases(cfg: dict) -> list[Case]:
    from .harness import bfcl_cases
    return bfcl_cases(cfg)


def _bfcl_longo_cases(cfg: dict) -> list[Case]:
    from .harness import MAX_DESC_LONGO, bfcl_cases
    return bfcl_cases(cfg, max_desc=MAX_DESC_LONGO, fonte="bfcl_longo")


def _bfcl_pt_cases(cfg: dict) -> list[Case]:
    from .harness import BFCL_PT, BFCL_PT_SHA256, bfcl_cases
    return bfcl_cases(cfg, base=DATA_DIR / "bfcl_pt", fonte="bfcl_pt", fixacao=BFCL_PT, sha256=BFCL_PT_SHA256,
                      prefixo="bfcl_pt")


def _h20_cases(nome: str) -> list[Case]:
    from .decisionbank import h20_cases
    return h20_cases(nome)()


def _metatool_cases(cfg: dict, metade: str | None = None) -> list[Case]:
    from .harness import metatool_cases
    return metatool_cases(cfg, metade=metade)


# ---------------------------------------------------------------- H26: pedidos em português escritos por um professor

H26_SAL = "h26-treino-v1"
H26_INTENCOES = 2125  # teto de intenções (2 casos cada): com os "nenhuma" dá uns 5 mil casos
H26_PRECISA = 0.5  # nos indiretos: certeza mínima do professor na opção e em "a pessoa precisa disso agora"
H26_NENHUMA = 0.15  # fração dos casos novos em que "nenhuma" é a certa
H26_NENHUMA2 = 0.30  # a mesma fração no braço `ind2` (2ª tentativa, 23/12)


def textos_dos_testes(cfg: dict | None = None) -> tuple[list[str], set[str]]:
    """Textos (pedidos e descrições) e nomes de opção de todos os testes de ferramenta e de agente: BFCL (en e pt),
    MetaTool, `pedidos_pt` e `agentes_pt`, metades A e B. Nada disso pode aparecer no treino da H26."""
    from .harness import NENHUMA, agentes_pt_cases, metatool_cases, pedidos_pt_cases

    textos, nomes = textos_bfcl(cfg), set()
    for c in [*_bfcl_pt_cases(cfg), *metatool_cases(cfg), *pedidos_pt_cases(), *agentes_pt_cases()]:
        textos += [c.state, re.sub(r"^\w+: ", "", c.state)]
        fs = [o for o in c.options if o[0] != NENHUMA[0]]
        textos += [d for _, d in fs] + [s for s in map(_sem_nome, fs) if s.strip()]
        if c.source in ("pedidos_pt", "agentes_pt"):
            nomes |= {_chave_funcao(n) for n, _ in fs}
    return textos, nomes


def pedidos_gerados_cases(cfg: dict, braco: str, base: Path | None = None,
                          protegidos: tuple[list[str], set[str]] | None = None) -> list[Case]:
    """H26: os pedidos de `scripts/gerar_pedidos_pt.py` (`data/h26`) que o professor acertou de novo nas 2 ordens
    (e, nos indiretos, que não pedem a ação com todas as letras e em que a pessoa precisa mesmo dela: `precisa.jsonl`).

    Entram as intenções com os dois jeitos diretos e pelo menos um indireto conferidos, para os braços terem as mesmas
    intenções e o mesmo tamanho: `ind` = um direto + um indireto; `dir` = os dois diretos. Os dois casos da intenção
    têm o mesmo menu (a certa + 3 a 6 das outras opções do assunto) e o mesmo grupo.
    "Nenhuma" é a certa em `H26_NENHUMA` dos casos: pedidos do assunto que o menu não resolve (45%), o mesmo pedido sem a
    certa (40%) e conversa (15%). No `ind`, metade desses pedidos é indireta; no `dir`, nenhum é.
    `ind2` = `ind` com `H26_NENHUMA2` de "nenhuma", quase metade disso no pedido indireto sem a certa (`sem_extra.jsonl`: o
    mesmo texto do caso com a certa, conferido de novo pelo professor sem ela no menu).
    Fica de fora o que repete texto de um teste (inteiro ou 13 palavras seguidas) e a opção com nome de um teste."""
    from .harness import NENHUMA, PERGUNTA_BFCL, _descricao

    if braco not in ("ind", "dir", "ind2"):
        raise ValueError(f"braço inválido: {braco}")
    base = base or DATA_DIR / "h26"
    textos, nomes_teste = protegidos or textos_dos_testes(cfg)
    prot = TextosProtegidos(textos)
    menus = {}
    for c in read_jsonl(base / "catalogo.jsonl"):
        fs = {o["nome"]: _descricao({"name": o["nome"], "description": o["descricao"]}) for o in c["opcoes"]}
        menus[c["id"]] = {n: d for n, d in fs.items() if _chave_funcao(n) not in nomes_teste
                          and not prot.contem(d) and not prot.contem(_sem_nome((n, d)))}
    precisa = {r["id"]: r["precisa"] for r in read_jsonl(base / "precisa.jsonl")}
    por_intencao, soltos, vistos = defaultdict(dict), defaultdict(list), set()
    extra = read_jsonl(base / "sem_extra.jsonl") if braco == "ind2" else []
    for r in [*read_jsonl(base / "conferidos.jsonl"), *extra]:
        fam, i = r["fam"], int(r["id"].rsplit(":", 1)[1])
        if not r["ok"] or prot.contem(r["pedido"]) or prot.contem(f"Usuário: {r['pedido']}"):
            continue
        if fam == "indireto" and min(precisa.get(r["id"], 0.0), *(x[1] for x in r["respostas"])) < H26_PRECISA:
            continue
        if fam in ("perto", "conversa"):
            soltos["conversa" if fam == "conversa" else "perto_dir" if i < 4 else "perto_ind"].append(r)
        else:
            por_intencao[r["intencao"]][f"{fam}{i}"] = r

    def caso(r, grupo, familia, tirar=None):
        fs = [n for n in menus[r["cat"]] if n not in (r["certa"], tirar)]
        k = min(len(fs), 3 + int(bucket(grupo, f"{H26_SAL}:k") * 4) + (r["certa"] == NENHUMA[0]))
        fs = sorted(fs, key=lambda n: hashlib.sha256(f"{H26_SAL}:menu:{grupo}:{n}".encode()).hexdigest())[:k]
        fs += [r["certa"]] if r["certa"] != NENHUMA[0] else []
        fs.sort(key=lambda n: hashlib.sha256(f"{H26_SAL}:ordem:{r['id']}:{n}".encode()).hexdigest())
        return Case(id=f"h26:{r['id']}", group_id=f"h26:{grupo}", source=f"pedidos_ger_{braco}", family=familia,
                    split="train", held_out=False, qtype="choice", state=f"Usuário: {r['pedido']}", question=PERGUNTA_BFCL,
                    options=[(n, menus[r["cat"]][n]) for n in fs] + [NENHUMA], gold=r["certa"],
                    meta={"official_split": "train", "tipo": r["fam"], "nenhuma_fabricada": r["fam"].startswith("sem_")})

    cases, sem = [], defaultdict(list)
    ordem = sorted(por_intencao, key=lambda it: hashlib.sha256(f"{H26_SAL}:intencao:{it}".encode()).hexdigest())
    for it in ordem:
        d = por_intencao[it]
        if len(cases) >= 2 * H26_INTENCOES:
            break
        ind = next((d[k] for k in (f"indireto{i}" for i in range(4)) if k in d), None)
        if not (ind and "direto0" in d and "direto1" in d) or d["direto0"]["certa"] not in menus[ind["cat"]]:
            continue
        trio = [_normalizar(r["pedido"]) for r in (d["direto0"], d["direto1"], ind)]
        if len(set(trio)) < 3 or vistos & set(trio):
            continue
        vistos |= set(trio)
        cases += [caso(d["direto0"], it, "pt_direto"),
                  caso(ind, it, "pt_indireto") if braco != "dir" else caso(d["direto1"], it, "pt_direto2")]
        for q in ("dir", "ind"):
            r = d.get("sem_direto0" if q == "dir" else "sem_indireto0" if braco != "ind2" else
                      f"sem_indireto{ind['id'].rsplit(':', 1)[1]}")
            if r:
                sem[q].append((r, it))
    fr = H26_NENHUMA2 if braco == "ind2" else H26_NENHUMA
    n = round(len(cases) * fr / (1 - fr))
    lados = {"dir": 1.0} if braco == "dir" else {"dir": 0.5, "ind": 0.5}
    conversa, perto = (0.07, 0.33) if braco == "ind2" else (0.15, 0.45)
    fila = [([(r, r["intencao"]) for r in soltos["conversa"]], conversa)]
    fila += [([(r, r["intencao"]) for r in soltos[f"perto_{q}"]], perto * f) for q, f in lados.items()]
    fila += [(sem[q], f) for q, f in ({"dir": 0.15, "ind": 0.45} if braco == "ind2" else
                                      {q: 0.40 * f for q, f in lados.items()}).items()]
    soma = 0.0
    for rs, f in fila:
        rs = sorted(rs, key=lambda x: hashlib.sha256(f"{H26_SAL}:nenhuma:{x[0]['id']}".encode()).hexdigest())
        quero = round(n * (soma + f)) - round(n * soma)  # arredonda no acumulado: o total é n nos dois braços
        soma += f
        if len(rs) < quero:
            raise ValueError(f"faltam casos de 'nenhuma': {len(rs)} de {quero}")
        cases += [caso(r, g, "pt_nenhuma", r["sem"]) for r, g in rs[:quero]]
    purge_ngrams(cases, prot, "texto de um teste (checagem final)")
    return cases


def _pedidos_pt_cases(cfg: dict, metade: str) -> list[Case]:
    from .harness import pedidos_pt_cases
    return pedidos_pt_cases(cfg, metade=metade)


def _agentes_pt_cases(cfg: dict, metade: str) -> list[Case]:
    from .harness import agentes_pt_cases
    return agentes_pt_cases(cfg, metade=metade)


def _bfcl_precisa_cases(cfg: dict) -> list[Case]:
    from .harness import bfcl_precisa_cases
    return bfcl_precisa_cases(cfg)


def _roteamento_cases(cfg: dict) -> list[Case]:
    from .harness import roteamento_cases
    return roteamento_cases(cfg)


LOADERS = {"felhen": felhen_cases, "telepatia": telepatia_cases, "traces": traces_cases}
# F3 (piloto de diversidade): fora de LOADERS para não mudar as auditorias e os dados dos treinos já feitos.
# Reservadas v2 (resultados/Antes do RLCD - E0 a M2.md): só avaliação, todas as famílias reservadas.
NEW_SOURCES = {"f3": _f3_cases, "res2": _res2_cases}
# Fontes só de treino (não entram em `lumi-dados resumo` nem na avaliação).
TRAIN_ONLY = {"eikos": eikos_cases, "eikos_pt": lambda cfg: eikos_cases(cfg, langs={"Brazilian Portuguese"}),
              "ferramentas": ferramentas_cases,  # H18: escolha de função (ToolACE + glaive), descontaminada do BFCL
              # H20: muitas x poucas famílias de decisão (DecisionBank, parte decider), já selecionadas em disco
              "db_poucas": lambda cfg: _h20_cases("poucas"), "db_muitas": lambda cfg: _h20_cases("muitas"),
              # H26: pedidos em português escritos por um professor; com e sem os indiretos
              "pedidos_ger_ind": lambda cfg: pedidos_gerados_cases(cfg, "ind"),
              "pedidos_ger_dir": lambda cfg: pedidos_gerados_cases(cfg, "dir"),
              "pedidos_ger_ind2": lambda cfg: pedidos_gerados_cases(cfg, "ind2")}
# Fontes só de avaliação, fora do fine-tuning (provas). Não entram em LOADERS (nem nas auditorias de treino).
EVAL_ONLY = {"vestbench_enem": lambda cfg: vestbench_cases(cfg, "enem"),
             "bfcl": _bfcl_cases, "bfcl_longo": _bfcl_longo_cases, "bfcl_pt": _bfcl_pt_cases,
             "bfcl_precisa": _bfcl_precisa_cases,
             "metatool": _metatool_cases,  # benchmark de ferramenta fora do BFCL (harness.METATOOL)
             "metatool_a": lambda cfg: _metatool_cases(cfg, "a"),  # H24: metade para escolher
             "metatool_b": lambda cfg: _metatool_cases(cfg, "b"),  # H24: metade para confirmar, uma vez
             "pedidos_pt_a": lambda cfg: _pedidos_pt_cases(cfg, "a"),  # pedidos diretos e indiretos em português
             "pedidos_pt_b": lambda cfg: _pedidos_pt_cases(cfg, "b"),  # assuntos guardados para confirmar um conserto
             "agentes_pt_a": lambda cfg: _agentes_pt_cases(cfg, "a"),  # H26: escolher agente ou modelo, em português
             "agentes_pt_b": lambda cfg: _agentes_pt_cases(cfg, "b"),  # guardada para confirmar, uma vez
             "roteamento": _roteamento_cases}  # H17: escolher a função (src/lumi_decision/harness.py)


def load_cases(source: str, cfg: dict | None = None) -> list[Case]:
    if source in LOADERS:
        return LOADERS[source](cfg or load_config())
    if source in TRAIN_ONLY:
        return TRAIN_ONLY[source](cfg or load_config())
    if source in EVAL_ONLY:
        return EVAL_ONLY[source](cfg or load_config())
    if source in NEW_SOURCES:
        return NEW_SOURCES[source](cfg or load_config())
    return file_cases(Path(source))


def check_integrity(cases: list[Case]) -> None:
    """Falha se um grupo (texto) aparece em mais de um split ativo, se um texto de família
    reservada aparece no treino/calibração de uma família vista, ou se o gabarito não está no menu.
    O treino oficial das famílias reservadas fica no arquivo, mas `training_cases` o exclui."""
    splits = defaultdict(set)
    held_groups = {c.group_id for c in cases if c.held_out}
    for c in cases:
        if c.split == DISCARDED:
            continue
        if not (c.held_out and c.split == "train"):
            splits[c.group_id].add(c.split)
        if c.held_out and c.split == "calib":
            raise ValueError(f"caso reservado em calibração: {c.id}")
        if not c.held_out and c.split in ("train", "calib") and c.group_id in held_groups:
            raise ValueError(f"texto de família reservada no treino/calibração: {c.id}")
        if c.gold not in {o[0] for o in c.options}:
            raise ValueError(f"gabarito fora das opções: {c.id}")
    crossing = [g for g, s in splits.items() if len(s) > 1]
    if crossing:
        raise ValueError(f"{len(crossing)} grupos cruzam splits, ex.: {crossing[:3]}")


def training_cases(cases: list[Case]) -> list[Case]:
    """Único ponto de entrada para dados de treino: exclui famílias reservadas."""
    return [c for c in cases if c.split == "train" and not c.held_out]


def summary(sources: list[str]) -> dict:
    cfg = load_config()
    out = {}
    for s in sources:
        cases = load_cases(s, cfg)
        check_integrity(cases)
        table = Counter((c.split, c.family, c.held_out) for c in cases)
        out[s] = {f"{sp}|{fam}|{'reservada' if h else 'vista'}": n for (sp, fam, h), n in sorted(table.items())}
        out[s]["_max_opcoes"] = max(len(c.options) for c in cases)
    return out


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="lumi-dados")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baixar")
    b.add_argument("fontes", nargs="*", default=None)
    r = sub.add_parser("resumo")
    r.add_argument("fontes", nargs="*", default=list(LOADERS))
    sub.add_parser("auditar-eikos")
    sub.add_parser("auditar-ferramentas")
    sub.add_parser("baixar-metatool")
    sub.add_parser("baixar-f3")
    sub.add_parser("auditar-f3")
    sub.add_parser("auditar-res2")
    cv = sub.add_parser("converter-vestbench")
    cv.add_argument("prova", default="enem", nargs="?")
    a = p.parse_args(argv)
    if a.cmd == "baixar":
        download(a.fontes or None)
    elif a.cmd == "converter-vestbench":
        print(convert_vestbench(a.prova))
    elif a.cmd == "baixar-metatool":
        from .harness import baixar_metatool
        print(baixar_metatool())
    elif a.cmd == "baixar-f3":
        from .f3 import baixar_f3
        print(json.dumps(baixar_f3(), indent=2))
    elif a.cmd == "auditar-f3":
        from .f3 import f3_audit
        print(json.dumps(f3_audit(load_config()), indent=2, ensure_ascii=False))
    elif a.cmd == "auditar-res2":
        from .res2 import res2_audit, res2_sobreposicao
        cfg = load_config()
        rep = res2_audit(cfg)
        rep["sobreposicao_com_treino_e_calib"] = res2_sobreposicao(cfg)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    elif a.cmd == "auditar-eikos":
        print(json.dumps(eikos_audit(), indent=2, ensure_ascii=False))
    elif a.cmd == "auditar-ferramentas":
        print(json.dumps(ferramentas_audit(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(summary(a.fontes), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
