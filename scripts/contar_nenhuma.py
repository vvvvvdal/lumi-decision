"""Fase 0a: quanto "nenhuma das opções" existe nos dados de treino.

Testa a suspeita da H17: o SFT da H4 piorou em dizer que nenhuma função serve (−5,1 no `live_irrelevance`) porque
no treino quase nunca a resposta certa é "nenhuma". Por fonte, família e split: casos, fração com uma opção do tipo
"nenhuma" no menu, fração em que ela é a certa e, onde há `gold_dist` (Telepatia), a massa média nela. No fim, o
mesmo para o conjunto exato do `h4_log` (`lora.build_training_set`) e a lista das opções reconhecidas, para conferir
à mão que o reconhecimento não pegou classe comum.

Uso (no cluster, sem GPU): python scripts/contar_nenhuma.py --out analises/fase0_nenhuma.md
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

IDS = {"no_tool", "nenhuma", "__abster__"}
RX_ID = re.compile(r"^(no_?tool|nenhum|none|neutr|abster)", re.I)
RX_DESC = re.compile(r"^\W*(nenhum|none|no tool|n[ãa]o sei|nada se aplica|neutr)", re.I)
FONTES = ("felhen", "telepatia", "traces")


def eh_nenhuma(opt_id: str, desc) -> bool:
    """Opção do tipo "nenhuma / não sei / sem ferramenta", pelo id ou pelo começo da descrição."""
    return opt_id in IDS or bool(RX_ID.search(opt_id)) or bool(RX_DESC.search(str(desc or "")))


def contar(cases) -> tuple[dict, Counter]:
    """{(fonte, família, split, reservada): contagens} e as opções reconhecidas como "nenhuma"."""
    t = defaultdict(Counter)
    vistas = Counter()
    for c in cases:
        k = (c.source, c.family, c.split, c.held_out)
        desc = dict(c.options)
        nen = {i for i, d in c.options if eh_nenhuma(i, d)}
        t[k]["n"] += 1
        t[k]["menu"] += bool(nen)
        t[k]["gold"] += c.gold in nen
        if c.gold_dist:
            t[k]["com_dist"] += 1
            t[k]["massa"] += sum(p for i, p in c.gold_dist.items() if i in nen)
        for i in nen:
            vistas[(c.source, c.family, i, str(desc[i])[:60])] += 1
    return t, vistas


def resumir(t: dict, chave) -> dict:
    out = defaultdict(Counter)
    for k, v in t.items():
        out[chave(k)].update(v)
    return out


def linha(nome: str, v: Counter) -> str:
    n = v["n"] or 1
    massa = f"{v['massa'] / v['com_dist']:.1%}" if v["com_dist"] else "—"
    return f"| {nome} | {v['n']} | {v['menu'] / n:.1%} | {v['gold'] / n:.1%} | {v['gold']} | {massa} |"


CAB = ("| {} | casos | menu tem \"nenhuma\" | certa é \"nenhuma\" | nº certa é \"nenhuma\" | massa no gold_dist |\n"
       "|---|---:|---:|---:|---:|---:|")


def main(argv=None):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from lumi_decision.data import load_cases, load_config
    from lumi_decision.lora import build_training_set

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fontes", default=",".join(FONTES))
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    cfg = load_config()
    todos = [c for s in a.fontes.split(",") for c in load_cases(s, cfg)]
    t, vistas = contar(todos)
    h4 = build_training_set()
    th4, _ = contar(h4)

    L = ["# Fase 0a: \"nenhuma\" nos dados", ""]
    L += ["## Conjunto de treino do `h4_log` (build_training_set, teto 4000 por família)", "", CAB.format("fonte")]
    for s, v in sorted(resumir(th4, lambda k: k[0]).items()):
        L.append(linha(s, v))
    tot = Counter()
    for v in th4.values():
        tot.update(v)
    L += [linha("**total**", tot), ""]
    L += ["## Por fonte e split (todas as famílias vistas)", "", CAB.format("fonte · split")]
    for (s, sp), v in sorted(resumir({k: v for k, v in t.items() if not k[3]}, lambda k: (k[0], k[2])).items()):
        L.append(linha(f"{s} · {sp}", v))
    L += ["", "## Famílias com alguma opção \"nenhuma\" (split train)", "", CAB.format("fonte · família")]
    for (s, f, sp, held), v in sorted(t.items()):
        if sp == "train" and v["menu"]:
            L.append(linha(f"{s} · {f}{' (reservada)' if held else ''}", v))
    L += ["", "## Opções reconhecidas como \"nenhuma\" (conferir à mão)", "", "| fonte | família | id | descrição | casos |",
          "|---|---|---|---|---:|"]
    for (s, f, i, d), n in sorted(vistas.items()):
        L.append(f"| {s} | {f} | `{i}` | {d} | {n} |")
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
