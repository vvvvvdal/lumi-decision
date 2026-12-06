"""H17b: os decision models abertos de `configs/decisores_h17.toml` nos mesmos casos da H17.

Cada caso vira um pedido "System One" (o formato da API da TypeSafe que todos esses modelos aceitam):
estado = o estado do caso, uma pergunta `choice` com o texto da pergunta e as opções como critérios. Cada modelo
devolve uma probabilidade por opção pelo próprio código. As 2 ordens das opções são as mesmas da H17. A saída tem o
formato do `lumi-eval run` (`predicoes.jsonl`), então o `scripts/analise_h17.py` lê sem mudança.

Uso (no ambiente dos decisores, slurm/h17_decisores.sbatch):
    python scripts/h17_decisores.py clef_flash --source bfcl --out runs/h17_clef_flash_bfcl [--n 5]
O Strands roda pelo `load_decision_engine` do próprio pacote, sem o servidor (o `serve` quebra com o FastAPI do venv).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib
from collections import defaultdict
from pathlib import Path

# d1: com o pacote `kernels` instalado, o `use_kernelized_func` do transformers recusa o código remoto do d1, e o
# USE_HUB_KERNELS=0 não evita isso. Escondo o pacote antes de importar o transformers; ele cai no caminho em PyTorch.
if os.environ.get("H17_SEM_KERNELS") == "1":
    sys.modules["kernels"] = None

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from lumi_decision.data import load_cases  # noqa: E402
from lumi_decision.prompts import order_options  # noqa: E402

CONFIG = RAIZ / "configs" / "decisores_h17.toml"
Q = "decisao"


def pedido(case, ordem: str) -> tuple[dict, list[str]]:
    """O pedido System One de um caso numa ordem das opções, e a ordem apresentada."""
    opts = order_options(case, ordem)
    criterios = {oid: desc for oid, desc in opts}
    return ({"state": case.state, "questions": {Q: {"type": "choice", "instructions": case.question,
                                                    "criteria": criterios}}},
            [o[0] for o in opts])


def linha(case, ordem: str, apresentadas: list[str], probs: dict, ms: float) -> dict:
    faltam = set(apresentadas) - set(probs)
    if faltam:
        raise RuntimeError(f"{case.id}: o modelo não devolveu probabilidade para {sorted(faltam)}")
    z = sum(probs[o] for o in apresentadas) or 1.0
    p = {o: float(probs[o]) / z for o in apresentadas}
    return {"case_id": case.id, "group_id": case.group_id, "source": case.source, "family": case.family,
            "split": case.split, "held_out": case.held_out, "qtype": case.qtype, "order": ordem,
            "presented": apresentadas, "gold": case.gold, "probs": p, "pred": max(p, key=p.get),
            "cand_mass": 1.0, "readout": "system_one", "readout_ms": ms}


# ---- backends: cada um recebe uma lista de pedidos e devolve uma lista de {opção: probabilidade} ----

def _local(cfg: dict) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(cfg["id"], revision=cfg["revisao"]))


def backend_clef(cfg):
    import torch
    path = _local(cfg)
    sys.path.insert(0, str(path))
    from joint_schema_model import collate_records, encode_record, load_release_model
    model, proc = load_release_model(str(path), device="cuda")

    def rodar(pedidos):
        out = []
        for ped in pedidos:
            enc = encode_record(proc.tokenizer, ped, processor=proc)
            batch = collate_records([enc], proc.tokenizer.pad_token_id, torch.device("cuda"))
            with torch.inference_mode():
                logits = model(batch)[0]
            q = {qq.question_id: (qq, lg) for qq, lg in zip(enc.questions, logits)}
            qq, lg = q[Q]
            out.append(dict(zip(qq.option_ids, lg.float().softmax(-1).tolist())))
        return out
    return rodar


def _respostas(resp: dict) -> dict:
    return {k: float(v) for k, v in resp["answers"][Q]["probabilities"].items()}


def backend_pplx(cfg):
    path = _local(cfg)
    sys.path.insert(0, str(path / "source" / "src"))
    from pplx_decider import Decider
    d = Decider.from_pretrained(path, device="cuda")
    return lambda pedidos: [_respostas(r) for r in d.decide(pedidos)]


def backend_decider(cfg):
    from decider.infer import Decider
    d = Decider(str(_local(cfg)), device="cuda")
    return lambda pedidos: [_respostas(d.system_one(p["state"], p["questions"])) for p in pedidos]


def backend_d1(cfg):
    import torch
    from transformers import AutoModel
    m = AutoModel.from_pretrained(str(_local(cfg)), trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
    return lambda pedidos: [_respostas(m.system_one(p["state"], p["questions"])) for p in pedidos]


def backend_strands(cfg):
    from strands_decider.core import Request
    from strands_decider.decision import load_decision_engine
    eng = load_decision_engine(str(_local(cfg)), device="cuda")
    return lambda pedidos: [_respostas(eng.evaluate(Request.model_validate(p)).model_dump()) for p in pedidos]


BACKENDS = {"clef": backend_clef, "pplx": backend_pplx, "decider": backend_decider, "d1": backend_d1,
            "strands": backend_strands}


def selecionar(cases, split: str, n: int):
    cases = [c for c in cases if c.split == split]
    if n > 0:
        por = defaultdict(list)
        for c in cases:
            por[c.family].append(c)
        cases = [c for fam in sorted(por) for c in por[fam][:n]]
    return cases


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("modelo")
    p.add_argument("--source", default="bfcl")
    p.add_argument("--split", default="dev")
    p.add_argument("--orders", default="canonical,reversed")
    p.add_argument("--n", type=int, default=0, help="casos por família (sanidade); 0 = todos")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))[a.modelo]
    cases = selecionar(load_cases(a.source), a.split, a.n)
    rodar = BACKENDS[cfg["backend"]](cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    t0 = time.time()
    with (out / "predicoes.jsonl").open("w", encoding="utf-8") as f:
        for c in cases:
            for ordem in a.orders.split(","):
                ped, apres = pedido(c, ordem)
                t = time.perf_counter()
                probs = rodar([ped])[0]
                f.write(json.dumps(linha(c, ordem, apres, probs, 1000 * (time.perf_counter() - t)),
                                   ensure_ascii=False) + "\n")
                n += 1
    meta = {"modelo": a.modelo, **cfg, "source": a.source, "split": a.split, "orders": a.orders,
            "n_casos": len(cases), "n_linhas": n, "segundos": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f">> {a.modelo} {a.source}: {n} linhas em {meta['segundos']} s -> {out}")


if __name__ == "__main__":
    main()
