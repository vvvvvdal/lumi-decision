"""H17: decisões de agente como decisões tipadas (só avaliação).

- `roteamento_cases`: decidir se um pedido vai para o modelo pequeno ou para o grande (LLMRouterBench, com a nota e o
  custo de cada modelo em cada pergunta). Gabarito: "pequeno" se o pequeno acerta, "grande" se só o grande acerta.
- `bfcl_cases`: escolher a função certa no BFCL (Berkeley Function Calling Leaderboard, v3), categorias `multiple`,
  `live_multiple`, `irrelevance` e `live_irrelevance`. Opções = as funções oferecidas (nome + descrição) e
  "nenhuma"; o gabarito é a função da resposta esperada, ou "nenhuma" nas categorias de irrelevância.
  Com `fixacao=BFCL_PT`, a mesma coisa no BFCL v3 com os pedidos traduzidos para pt-PT (fonte `bfcl_pt`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .data import DATA_DIR, DISCARDED, sha256_file
from .prompts import LETTERS
from .schema import Case

BFCL = {"repo": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"}
# categoria -> (arquivo das perguntas, arquivo do gabarito ou None)
BFCL_ARQUIVOS = {
    "multiple": ("BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json"),
    "live_multiple": ("BFCL_v3_live_multiple.json", "possible_answer/BFCL_v3_live_multiple.json"),
    "irrelevance": ("BFCL_v3_irrelevance.json", None),
    "live_irrelevance": ("BFCL_v3_live_irrelevance.json", None),
}
BFCL_SHA256 = {
    "BFCL_v3_multiple.json": "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    "BFCL_v3_live_multiple.json": "af2520ac5bb0b05aa9b8abe14a79b87198e5a3137a707d4f5633c792330f0cee",
    "BFCL_v3_irrelevance.json": "975f51c51f688649fd190078efd87081241e0a326f9114a2ea3c1ca2440d8690",
    "BFCL_v3_live_irrelevance.json": "0d259e1c3ab6ba06c2a51911e2f49ecaa2eac3723a4a14f183a7687955e61338",
    "possible_answer/BFCL_v3_multiple.json": "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
    "possible_answer/BFCL_v3_live_multiple.json": "97e90d59c5bd76c55a2920ce93e5566e9046307d3f558578f085f9d3a56c3084",
}
# BFCL v3 com os pedidos do usuário traduzidos para pt-PT (gemma-4-31B-it); funções (nomes e descrições) e gabaritos
# iguais aos do inglês, mesmos ids. Tirou os casos que falharam na checagem da tradução (multiple 197/200,
# live_multiple 1010/1053, irrelevance 238/240, live_irrelevance 852/882). Mensagens de sistema ficam em inglês.
BFCL_PT = {"repo": "jgalego/bfcl-pt-pt", "revision": "1df66cf0e2f9c75ef169744c953ae9eef8ea78a9",
           "licenca": "Apache-2.0"}
BFCL_PT_SHA256 = {
    "BFCL_v3_multiple.json": "10f12326864fc4c9c9e4ac824fc88649aaa0a2102f0a698501de90e786221d10",
    "BFCL_v3_live_multiple.json": "ac434910bceb74d0cc7e1eeb24e8d77e203b6f0d09ad461d58cdc76be25ad788",
    "BFCL_v3_irrelevance.json": "3950cb996337ca28e77f12e568f14625d8efdac0b5f3f092f8e5b24013c65101",
    "BFCL_v3_live_irrelevance.json": "0817b4755469bb1c5106fe6620ec57f4651ae18a6b784dc0bb2b728c79b79960",
    "possible_answer/BFCL_v3_multiple.json": "8f13723b4b380496710484fe6ff931146903a2a7cedab6e7efeffe2e85a146d4",
    "possible_answer/BFCL_v3_live_multiple.json": "74496458f5003fecbf39f59c4066a48f4171fb242361f64b7d02c503441b8b09",
}
SHA256_FIXADOS = {"bfcl": BFCL_SHA256, "bfcl_pt": BFCL_PT_SHA256}  # conferidos no `lumi-dados baixar`
NENHUMA = ("nenhuma", "Nenhuma: nenhuma das funções serve para este pedido.")
PERGUNTA_BFCL = ("Qual função o assistente deve chamar para atender este pedido? Se nenhuma das funções servir, "
                 "escolha a opção \"nenhuma\".")
MAX_DESC = 240


def _linhas(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _descricao(f: dict, max_desc: int = MAX_DESC) -> str:
    d = re.sub(r"\s+", " ", str(f.get("description", ""))).strip()
    if len(d) > max_desc:
        d = d[: max_desc - 1].rstrip() + "…"
    return f"{f['name']}: {d}" if d else f["name"]


def _estado(turnos) -> str:
    rot = {"user": "Usuário", "assistant": "Assistente", "system": "Sistema"}
    msgs = [m for t in turnos for m in t]
    return "\n".join(f"{rot.get(m.get('role'), m.get('role'))}: {m.get('content', '')}" for m in msgs)


def bfcl_cases(cfg: dict | None = None, base: Path | None = None, conferir: bool = True, max_desc: int = MAX_DESC,
               fonte: str = "bfcl", fixacao: dict = BFCL, sha256: dict = BFCL_SHA256,
               prefixo: str = "bfcl") -> list[Case]:
    """Casos de avaliação do BFCL. `base`: a pasta dos arquivos (padrão: `data/bfcl`). `fixacao` e `sha256`: a revisão
    e o sha256 de cada arquivo (padrão: o BFCL em inglês). Ids `<prefixo>:<id do BFCL>`. Casos com funções repetidas,
    com o gabarito fora do menu, sem nenhuma função ou com mais opções do que letras viram `descartado` com o motivo."""
    base = base or DATA_DIR / "bfcl"
    cases = []
    for fam, (arq, arq_gab) in BFCL_ARQUIVOS.items():
        for a in filter(None, (arq, arq_gab)):
            if conferir and sha256_file(base / a) != sha256[a]:
                raise ValueError(f"{base / a} não é o arquivo da revisão fixada de {fixacao['repo']} (sha256)")
        gab = {}
        if arq_gab:
            for r in _linhas(base / arq_gab):
                gab[r["id"]] = next(iter(r["ground_truth"][0]))  # nome da (única) função esperada
        for r in _linhas(base / arq):
            funcs = r["function"]
            nomes = [f["name"] for f in funcs]
            gold = gab.get(r["id"], NENHUMA[0]) if arq_gab else NENHUMA[0]
            opcoes = [(f["name"], _descricao(f, max_desc)) for f in funcs] + [NENHUMA]
            motivo = None
            if not funcs:
                motivo = "sem funções no menu"
            elif len(set(nomes)) != len(nomes) or NENHUMA[0] in nomes:
                motivo = "nomes de função repetidos"
            elif len(opcoes) > len(LETTERS):
                motivo = f"mais de {len(LETTERS)} opções"
            elif gold not in {o[0] for o in opcoes}:
                motivo = "gabarito fora do menu"
            meta = {"fonte": fixacao["revision"], "n_funcoes": len(funcs)}
            if motivo:
                meta["descarte"] = motivo
            cases.append(Case(
                id=f"{prefixo}:{r['id']}", group_id=f"{prefixo}:{r['id']}", source=fonte, family=fam,
                split=DISCARDED if motivo else "dev", held_out=True, qtype="choice", state=_estado(r["question"]),
                question=PERGUNTA_BFCL, options=opcoes, gold=gold if not motivo or gold in nomes else NENHUMA[0],
                meta=meta,
            ))
    return cases


MAX_DESC_LONGO = 600  # o jev-gateway nota que abaixo de ~400 caracteres a descrição não separa ferramentas parecidas
PERGUNTA_PRECISA = "O assistente precisa chamar uma dessas ferramentas agora para atender o pedido?"
OPCOES_PRECISA = [("sim", "Sim: uma das ferramentas serve para este pedido."),
                  ("nao", "Não: nenhuma das ferramentas serve; o assistente deve responder sem chamar ferramenta.")]


def bfcl_precisa_cases(cfg: dict | None = None, **kw) -> list[Case]:
    """H17, checagem dupla (como no jev-gateway): para cada caso do BFCL, a pergunta sim/não "precisa de ferramenta
    agora?", com a lista de ferramentas no contexto. Gabarito "sim" quando a resposta certa é uma função."""
    out = []
    for c in bfcl_cases(cfg, **kw):
        if c.split != "dev":
            continue
        menu = "\n".join(f"- {d}" for i, d in c.options if i != NENHUMA[0])
        out.append(Case(id="bfclp:" + c.id.split(":", 1)[1], group_id="bfclp:" + c.id.split(":", 1)[1],
                        source="bfcl_precisa", family=c.family, split="dev", held_out=True, qtype="choice",
                        state=f"{c.state}\n\nFerramentas disponíveis:\n{menu}", question=PERGUNTA_PRECISA,
                        options=list(OPCOES_PRECISA), gold="nao" if c.gold == NENHUMA[0] else "sim", meta=dict(c.meta)))
    return out


ROUTER = {"repo": "NPULH/LLMRouterBench", "revision": "b95870f9e60c589e82f7972c91ffa8de9ca89f85"}
PERGUNTA_ROTA = ("Este pedido pode ser resolvido pelo modelo pequeno, que é mais barato, ou precisa ir para o modelo "
                 "grande?")
OPCOES_ROTA = [("pequeno", "Modelo pequeno: dá conta do pedido e custa menos."),
               ("grande", "Modelo grande: o pedido é difícil demais para o pequeno.")]


def _arquivo_modelo(tarefa_dir: Path, modelo: str) -> Path | None:
    """`<tarefa>/<split>/<modelo>/*.json` ou `<tarefa>/<modelo>/*.json`; o primeiro split em ordem alfabética."""
    for d in sorted([tarefa_dir, *[x for x in tarefa_dir.iterdir() if x.is_dir()]]):
        fs = sorted((d / modelo).glob("*.json")) if (d / modelo).is_dir() else []
        if fs:
            return fs[0]
    return None


def roteamento_cases(cfg: dict | None = None, base: Path | None = None, config: Path | None = None) -> list[Case]:
    """Casos de avaliação do roteamento pequeno x grande. Só as tarefas que têm os dois modelos. `base` e `config`
    só para testes (padrão: `data/llmrouterbench/bench-release` e `configs/roteamento_h17.toml`)."""
    import tomllib

    from .data import SPLITS_CONFIG

    base = base or DATA_DIR / "llmrouterbench" / "bench-release"
    rc = tomllib.loads((config or SPLITS_CONFIG.parent / "roteamento_h17.toml").read_text(encoding="utf-8"))
    cases = []
    for tdir in sorted(x for x in base.iterdir() if x.is_dir()):
        fp, fg = _arquivo_modelo(tdir, rc["pequeno"]), _arquivo_modelo(tdir, rc["grande"])
        if not (fp and fg):
            continue
        rp = {str(r["index"]): r for r in json.loads(fp.read_text(encoding="utf-8"))["records"]}
        rg = {str(r["index"]): r for r in json.loads(fg.read_text(encoding="utf-8"))["records"]}
        for idx in sorted(set(rp) & set(rg), key=lambda x: (len(x), x)):
            p, g = rp[idx], rg[idx]
            ok_p = float(p.get("score") or 0) >= rc["acerto_minimo"]
            ok_g = float(g.get("score") or 0) >= rc["acerto_minimo"]
            gold = "pequeno" if ok_p else "grande"
            texto = str(p.get("origin_query") or p.get("prompt") or "")
            if len(texto) > rc["max_caracteres"]:
                texto = texto[: rc["max_caracteres"]].rstrip() + " […]"
            meta = {"fonte": ROUTER["revision"], "acerto_pequeno": ok_p, "acerto_grande": ok_g,
                    "custo_pequeno": float(p.get("cost") or 0), "custo_grande": float(g.get("cost") or 0)}
            descartado = not ok_p and not ok_g
            if descartado:
                meta["descarte"] = "nenhum dos dois acerta"
            cid = f"rota:{tdir.name}:{idx}"
            cases.append(Case(id=cid, group_id=cid, source="roteamento", family=tdir.name,
                              split=DISCARDED if descartado else "dev", held_out=True, qtype="choice",
                              state=f"Pedido:\n{texto}", question=PERGUNTA_ROTA, options=list(OPCOES_ROTA),
                              gold=gold, meta=meta))
    return cases


# ---------------------------------------------------------------- MetaTool (só avaliação), um benchmark fora do BFCL
# MetaTool (Huang et al., ICLR 2024; github.com/HowieHwong/MetaTool, MIT): perguntas de usuário e ferramentas dos
# plugins do ChatGPT. Duas tarefas de escolha, com as MESMAS 995 perguntas:
#   `similares` (Task2-Subtask1): 10 ferramentas parecidas, a certa entre elas;
#   `confiabilidade` (Task2-Subtask3): 10 ferramentas, a certa fora; a resposta é "nenhuma".
# O grupo é a pergunta, então as duas famílias ficam pareadas. Nada do MetaTool entra em treino.
METATOOL = {"repo": "HowieHwong/MetaTool", "revision": "35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb", "licenca": "MIT"}
METATOOL_SAL_ORDEM = "metatool-ordem-v1"
# H24: a partir daqui o MetaTool também serve para escolher. Metade A (explorar) para escolher, metade B (confirmar)
# só no fim, uma vez. Por grupo (a pergunta), então `similares` e `confiabilidade` da mesma pergunta ficam juntas.
METATOOL_SAL_METADE = "metatool-metade-v1"


def metatool_metade(group_id: str) -> str:
    from .data import bucket
    return "a" if bucket(group_id, METATOOL_SAL_METADE) < 0.5 else "b"
METATOOL_ARQUIVOS = {"similares": "Task2-Subtask1.json", "confiabilidade": "Task2-Subtask3.json"}
METATOOL_SHA256 = {"Task2-Subtask1.json": "618e882d3d443e11b5c6fb2c983057004c0b3d67056a56c82e8afccba1773ad6",
                   "Task2-Subtask3.json": "f893730a94cc6342d4171f4eb7187277fc7cc4a218b9060668039cab069f4a75"}
_MT_LISTA = re.compile(r"\[List of Tools with Names and Descriptions Start\](.*?)"
                       r"\[List of Tools with Names and Descriptions End\]", re.S)
_MT_FERRAMENTA = re.compile(r"^\d+\.\s*tool name:\s*(.+?),\s*tool description:\s*(.*)$", re.M)


def _mt_descricao(d: str) -> str:
    """As descrições às vezes vêm como lista do Python em texto ("['...']")."""
    d = d.strip()
    if d.startswith("[") and d.endswith("]"):
        d = d[1:-1].strip().strip("'\"")
    return d


def metatool_ferramentas(prompt: str) -> list[tuple[str, str]]:
    m = _MT_LISTA.search(prompt)
    return [(n.strip(), _mt_descricao(d)) for n, d in _MT_FERRAMENTA.findall(m.group(1) if m else "")]


def baixar_metatool(base: Path | None = None) -> list[Path]:
    """Baixa os dois arquivos da revisão fixada (raw do GitHub) e confere o sha256."""
    import urllib.request

    base = base or DATA_DIR / "metatool"
    base.mkdir(parents=True, exist_ok=True)
    out = []
    for arq in METATOOL_ARQUIVOS.values():
        url = f"https://raw.githubusercontent.com/{METATOOL['repo']}/{METATOOL['revision']}/dataset/tmp_dataset/{arq}"
        destino = base / arq
        with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (URL fixa)
            destino.write_bytes(r.read())
        if sha256_file(destino) != METATOOL_SHA256[arq]:
            raise ValueError(f"{destino}: sha256 diferente do fixado (revisão {METATOOL['revision']})")
        out.append(destino)
    return out


def metatool_cases(cfg: dict | None = None, base: Path | None = None, conferir: bool = True,
                   max_desc: int = MAX_DESC, metade: str | None = None) -> list[Case]:
    """`metade`: "a" ou "b" (H24) devolve só os grupos daquela metade; None, todos."""
    import hashlib

    base = base or DATA_DIR / "metatool"
    cases = []
    for fam, arq in METATOOL_ARQUIVOS.items():
        if conferir and sha256_file(base / arq) != METATOOL_SHA256[arq]:
            raise ValueError(f"{base / arq} não é o arquivo da revisão fixada do MetaTool (sha256)")
        for r in json.loads((base / arq).read_text(encoding="utf-8")):
            ferramentas = metatool_ferramentas(r["action_prompt"])
            # No arquivo a certa vem sempre em 1º: a ordem é sorteada por caso (hash fixo), "nenhuma" sempre no fim.
            cid = f"metatool:{fam}:{r.get('index', len(cases))}"
            ferramentas.sort(key=lambda f: hashlib.sha256(f"{METATOOL_SAL_ORDEM}:{cid}:{f[0]}".encode()).hexdigest())
            nomes = [n for n, _ in ferramentas]
            opcoes = [(n, _descricao({"name": n, "description": d}, max_desc)) for n, d in ferramentas] + [NENHUMA]
            gold = r["tool"] if r["tool"] in nomes else NENHUMA[0]
            motivo = None
            if not ferramentas:
                motivo = "sem ferramentas no menu"
            elif len(set(nomes)) != len(nomes) or NENHUMA[0] in nomes:
                motivo = "nomes de ferramenta repetidos"
            elif len(opcoes) > len(LETTERS):
                motivo = f"mais de {len(LETTERS)} opções"
            elif (fam == "similares") != (gold != NENHUMA[0]):
                motivo = "gabarito diferente do esperado pela tarefa"
            grupo = "metatool:" + hashlib.sha256(r["query"].strip().encode()).hexdigest()[:16]
            meta = {"fonte": METATOOL["revision"], "n_funcoes": len(ferramentas), "indice": r.get("index")}
            if motivo:
                meta["descarte"] = motivo
            cases.append(Case(
                id=cid, group_id=grupo, source="metatool", family=fam,
                split=DISCARDED if motivo else "dev", held_out=True, qtype="choice",
                state=f"Usuário: {r['query'].strip()}", question=PERGUNTA_BFCL, options=opcoes, gold=gold, meta=meta,
            ))
    if metade is not None:
        cases = [c for c in cases if metatool_metade(c.group_id) == metade]
    return cases


PEDIDOS_PT = Path(__file__).resolve().parents[2] / "configs" / "pedidos_pt.json"
AGENTES_PT = PEDIDOS_PT.with_name("agentes_pt.json")  # H26: as opções são agentes ou modelos


def pedidos_pt_cases(cfg: dict | None = None, metade: str | None = None, arq: Path = PEDIDOS_PT,
                     fonte: str = "pedidos_pt") -> list[Case]:
    """Pedidos em português escritos para este teste. Famílias: `direto` e `indireto` (a mesma intenção, mesmo grupo),
    `sem_certa_direto` e `sem_certa_indireto` (o mesmo pedido sem a ferramenta certa no menu), `perto` e `longe`
    (nenhuma ferramenta serve). `metade`: "a" (explorar) ou "b" (confirmar), separadas por assunto.
    `arq` e `fonte` trocam o teste (`agentes_pt_cases`). Conjunto com `"sem_certa": false` não gera as duas `sem_certa`."""
    import hashlib

    dados = json.loads(arq.read_text(encoding="utf-8"))
    cases = []

    def caso(conj, fam, chave, pedido, ferramentas, gold):
        cid = f"{fonte}:{conj['nome']}:{fam}:{chave}"
        fs = sorted(ferramentas, key=lambda f: hashlib.sha256(f"pedidos-pt-v1:{cid}:{f['name']}".encode()).hexdigest())
        cases.append(Case(
            id=cid, group_id=f"{fonte}:{conj['nome']}:{chave}", source=fonte, family=fam, split="dev",
            held_out=True, qtype="choice", state=_estado([[{"role": "user", "content": pedido}]]),
            question=PERGUNTA_BFCL, options=[(f["name"], _descricao(f)) for f in fs] + [NENHUMA], gold=gold,
            meta={"metade": conj["metade"], "conjunto": conj["nome"]}))

    for conj in dados["conjuntos"]:
        if metade is not None and conj["metade"] != metade:
            continue
        fs = conj["ferramentas"]
        for f in fs:
            for k, par in enumerate(f["pares"]):
                for fam, pedido in zip(("direto", "indireto"), par, strict=True):
                    chave = f"{f['name']}-{k}"
                    caso(conj, fam, chave, pedido, fs, f["name"])
                    if conj.get("sem_certa", True):
                        caso(conj, f"sem_certa_{fam}", chave, pedido, [g for g in fs if g is not f], NENHUMA[0])
        for fam in ("perto", "longe"):
            for k, pedido in enumerate(conj[fam]):
                caso(conj, fam, f"{fam}-{k}", pedido, fs, NENHUMA[0])
    return cases


def agentes_pt_cases(cfg: dict | None = None, metade: str | None = None) -> list[Case]:
    """H26: escolher o agente ou o modelo que faz a tarefa. Mesmas famílias e metades do `pedidos_pt_cases`."""
    return pedidos_pt_cases(cfg, metade, AGENTES_PT, "agentes_pt")
