"""H20: filtro da parte decider do DecisionBank e os dois braços com o mesmo total. Sem download."""

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from lumi_decision import decisionbank as db  # noqa: E402


def linha(i, fam="sst2", lic="mit", dist=(0.9, 0.1), part="decider", n=2):
    return {"id": f"{fam}-{i}", "part": part, "family": fam, "source_license": lic, "source_dataset": fam,
            "state": f"texto {fam} {i}", "question": "Qual o rótulo?",
            "options": [{"id": f"o{k}", "description": f"opção {k}"} for k in range(n)],
            "target_distribution": list(dist)[:n] + [0.0] * (n - len(dist)), "label": 0}


def test_motivos():
    assert db.motivo(linha(0)) is None
    assert db.motivo(linha(0, part="j11_generator")) == "parte"
    assert db.motivo(linha(0, lic="cc-by-nc-4.0")) == "licença"
    assert db.motivo(linha(0, lic="unknown")) == "licença"
    assert db.motivo(linha(0, fam="toolace")).startswith("ferramenta")
    assert db.motivo(linha(0, fam="fever")).startswith("checagem")
    assert db.motivo(linha(0, dist=(0.6, 0.4))) == "rótulo e Qwen discordam"
    assert db.motivo(linha(0, dist=(-0.5, 1.5))) == "distribuição malformada"
    assert db.motivo(linha(0, n=17)) == "nº de opções"


def test_caso_gabarito_pela_distribuicao():
    c = db.caso(linha(0, dist=(0.1, 0.9)))
    assert c.gold == "o1" and c.family == "db_sst2" and c.split == "train" and not c.held_out


def test_bracos_mesmo_total_e_poucas_familias(tmp_path):
    por = {f"db_f{k}": [db.caso(linha(i, fam=f"f{k}")) for i in range(30 if k < 4 else 3)] for k in range(8)}
    b = db.selecionar(por, n_total=40, n_poucas=2)
    assert len(b["poucas"]) == len(b["muitas"]) == 40
    assert len({c.family for c in b["poucas"]}) == 2
    assert len({c.family for c in b["muitas"]}) == 8  # as pequenas entram inteiras, a sobra vai para as grandes
    assert db.selecionar(por, n_total=40, n_poucas=2)["muitas"] == b["muitas"]  # determinístico
    resumo = db.gravar(b, base=tmp_path)
    assert resumo["poucas"]["n"] == 40
    lido = [json.loads(x) for x in (tmp_path / "h20_muitas.jsonl").read_text().splitlines()]
    assert len(lido) == 40


def test_elegiveis_le_so_a_parte_decider(tmp_path):
    p = tmp_path / "shard.jsonl"
    rows = [linha(0), linha(1, part="j11_generator"), linha(2, lic="other"), linha(3, fam="glaive_tools")]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    por, motivos = db.elegiveis([p])
    assert {f: len(cs) for f, cs in por.items()} == {"db_sst2": 1}
    assert motivos == {"licença": 1, "ferramenta (H18/BFCL)": 1}


def test_tira_texto_de_avaliacao(monkeypatch):
    from lumi_decision import data
    from lumi_decision.schema import Case

    texto = "um dois tres quatro cinco seis sete oito nove dez onze doze treze catorze"
    aval = Case(id="x:1", group_id="x:1", source="x", family="f", split="dev", held_out=True, qtype="choice",
                state=texto, question="?", options=[("a", "a"), ("b", "b")], gold="a")
    monkeypatch.setattr(data, "LOADERS", {})
    monkeypatch.setattr(data, "load_cases", lambda s, cfg=None: [aval] if s == "bfcl" else [])
    repetido = db.caso({**linha(0), "state": "prefixo " + texto})
    novo = db.caso(linha(1))
    por = {"db_sst2": [repetido, novo], "db_cola": [db.caso({**linha(2, fam="cola"), "state": texto})]}
    assert db.tirar_sobreposicao(por, cfg={}) == 2
    assert por == {"db_sst2": [novo]}
