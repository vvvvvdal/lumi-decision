"""H17b: o pedido System One de cada caso e a volta para o formato do `lumi-eval run` (sem GPU, backend falso)."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("jinja2")
from lumi_decision.schema import Case  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("h17_decisores", RAIZ / "scripts" / "h17_decisores.py")
dec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dec)


def _case(i=0, fam="multiple", gold="tri.get"):
    return Case(id=f"bfcl:m_{i}", group_id=f"bfcl:m_{i}", source="bfcl", family=fam, split="dev", held_out=True,
                qtype="choice", state="Usuário: área do triângulo", question="Qual função?",
                options=[("tri.get", "tri.get: área"), ("circ.get", "circ.get: círculo"), ("nenhuma", "Nenhuma")],
                gold=gold, meta={})


def test_pedido_nas_duas_ordens():
    c = _case()
    ped, apres = dec.pedido(c, "canonical")
    q = ped["questions"][dec.Q]
    assert ped["state"] == c.state and q["type"] == "choice" and q["instructions"] == c.question
    assert list(q["criteria"]) == apres == ["tri.get", "circ.get", "nenhuma"]
    assert q["criteria"]["tri.get"] == "tri.get: área"
    _, apres_r = dec.pedido(c, "reversed")
    assert apres_r == ["nenhuma", "circ.get", "tri.get"]


def test_linha_normaliza_e_confere_opcoes():
    c = _case()
    r = dec.linha(c, "canonical", ["tri.get", "circ.get", "nenhuma"], {"tri.get": 0.6, "circ.get": 0.2, "nenhuma": 0.4}, 3.0)
    assert r["pred"] == "tri.get" and abs(sum(r["probs"].values()) - 1) < 1e-9 and r["probs"]["tri.get"] == pytest.approx(0.5)
    assert r["case_id"] == c.id and r["order"] == "canonical" and r["gold"] == "tri.get" and r["cand_mass"] == 1.0
    with pytest.raises(RuntimeError):
        dec.linha(c, "canonical", ["tri.get", "circ.get", "nenhuma"], {"tri.get": 1.0}, 1.0)


def test_selecionar_por_familia():
    cs = [_case(i, fam) for i, fam in enumerate(["a", "a", "a", "b"])] + [Case(**{**_case(9).__dict__, "split": "descartado"})]
    assert [c.id for c in dec.selecionar(cs, "dev", 2)] == ["bfcl:m_0", "bfcl:m_1", "bfcl:m_3"]
    assert len(dec.selecionar(cs, "dev", 0)) == 4


def test_main_com_backend_falso(tmp_path, monkeypatch):
    cs = [_case(0), _case(1, gold="nenhuma")]
    monkeypatch.setattr(dec, "load_cases", lambda source: cs)
    # backend falso: sempre 70% na primeira opção apresentada
    def falso(cfg):
        def rodar(peds):
            out = []
            for p in peds:
                ops = list(p["questions"][dec.Q]["criteria"])
                out.append({o: (0.7 if i == 0 else 0.3 / (len(ops) - 1)) for i, o in enumerate(ops)})
            return out
        return rodar
    monkeypatch.setitem(dec.BACKENDS, "clef", falso)
    dec.main(["clef_flash", "--out", str(tmp_path / "r")])
    rows = [json.loads(x) for x in (tmp_path / "r" / "predicoes.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and {r["order"] for r in rows} == {"canonical", "reversed"}
    assert [r["pred"] for r in rows] == ["tri.get", "nenhuma", "tri.get", "nenhuma"]
    meta = json.loads((tmp_path / "r" / "meta.json").read_text())
    assert meta["revisao"] and meta["n_linhas"] == 4


def test_config_tem_revisoes_fixadas():
    import tomllib
    cfg = tomllib.loads((RAIZ / "configs" / "decisores_h17.toml").read_text(encoding="utf-8"))
    assert set(cfg) >= {"clef_flash", "pplx_flash", "decider_4b", "strands_e2b", "d1_2b"}
    for v in cfg.values():
        assert len(v["revisao"]) == 40 and v["backend"] in dec.BACKENDS


def test_conferir_lora_falha_com_adaptador_zerado():
    torch = pytest.importorskip("torch")
    from lumi_decision.backends.hf import conferir_lora

    class M(torch.nn.Module):
        def __init__(self, b):
            super().__init__()
            self.lora_A = torch.nn.Parameter(torch.ones(2, 2))
            self.lora_B = torch.nn.Parameter(torch.full((2, 2), b))

    with pytest.raises(RuntimeError):
        conferir_lora(M(0.0), "runs/x")
    assert conferir_lora(M(0.5), "runs/x") == 1
