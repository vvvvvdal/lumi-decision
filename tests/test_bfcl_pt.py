"""H17: a fonte `bfcl_pt` (BFCL v3 com os pedidos em pt-PT), com arquivos pequenos de exemplo."""

import json
from pathlib import Path

import pytest

pytest.importorskip("jinja2")
from lumi_decision import data, harness  # noqa: E402


def _escrever(base: Path, nome: str, linhas):
    p = base / nome
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in linhas), encoding="utf-8")


def _f(nome):
    return {"name": nome, "description": "Retrieve something.", "parameters": {}}


def _q(texto):
    return [[{"role": "user", "content": texto}]]


@pytest.fixture()
def base(tmp_path):
    _escrever(tmp_path, "BFCL_v3_multiple.json", [
        {"id": "multiple_0", "question": _q("Qual é a área de um triângulo com lados 3, 4 e 5?"),
         "function": [_f("triangle_properties.get"), _f("circle.area")]},
    ])
    _escrever(tmp_path, "possible_answer/BFCL_v3_multiple.json", [
        {"id": "multiple_0", "ground_truth": [{"triangle_properties.get": {"side1": [3]}}]},
    ])
    _escrever(tmp_path, "BFCL_v3_live_multiple.json", [])
    _escrever(tmp_path, "possible_answer/BFCL_v3_live_multiple.json", [])
    _escrever(tmp_path, "BFCL_v3_irrelevance.json", [
        {"id": "irrelevance_0", "question": _q("Que tempo vai fazer amanhã em Lisboa?"),
         "function": [_f("calculate_bmi")]},
    ])
    _escrever(tmp_path, "BFCL_v3_live_irrelevance.json", [
        {"id": "live_irrelevance_0", "question": _q("olá"), "function": []},  # sem funções
    ])
    return tmp_path


def _pt(base, **kw):
    return harness.bfcl_cases(base=base, conferir=False, fonte="bfcl_pt", fixacao=harness.BFCL_PT,
                              sha256=harness.BFCL_PT_SHA256, prefixo="bfcl_pt", **kw)


def test_bfcl_pt_com_funcao_e_nenhuma(base):
    cs = {c.id: c for c in _pt(base)}
    assert set(cs) == {"bfcl_pt:multiple_0", "bfcl_pt:irrelevance_0", "bfcl_pt:live_irrelevance_0"}
    m = cs["bfcl_pt:multiple_0"]
    assert m.source == "bfcl_pt" and m.split == "dev" and m.gold == "triangle_properties.get"
    assert [o[0] for o in m.options] == ["triangle_properties.get", "circle.area", "nenhuma"]
    assert m.state.startswith("Usuário: Qual é a área")
    assert m.meta["fonte"] == harness.BFCL_PT["revision"]
    irr = cs["bfcl_pt:irrelevance_0"]
    assert irr.gold == "nenhuma" and irr.split == "dev" and irr.family == "irrelevance"
    assert cs["bfcl_pt:live_irrelevance_0"].meta["descarte"] == "sem funções no menu"


def test_bfcl_pt_confere_o_sha256_da_traducao(base):
    with pytest.raises(ValueError, match="jgalego/bfcl-pt-pt"):
        harness.bfcl_cases(base=base, fixacao=harness.BFCL_PT, sha256=harness.BFCL_PT_SHA256)


def test_bfcl_sem_argumentos_continua_igual(base):
    """Os padrões novos de `bfcl_cases` reproduzem o BFCL em inglês: mesmos ids, revisão e casos."""
    padrao = harness.bfcl_cases(base=base, conferir=False)
    explicito = harness.bfcl_cases(base=base, conferir=False, fonte="bfcl", fixacao=harness.BFCL,
                                   sha256=harness.BFCL_SHA256, prefixo="bfcl")
    assert padrao == explicito
    assert {c.id for c in padrao} == {"bfcl:multiple_0", "bfcl:irrelevance_0", "bfcl:live_irrelevance_0"}
    assert all(c.source == "bfcl" and c.meta["fonte"] == harness.BFCL["revision"] for c in padrao)
    with pytest.raises(ValueError, match="gorilla-llm"):
        harness.bfcl_cases(base=base)


def test_bfcl_pt_registrado_e_fixado():
    assert "bfcl_pt" in data.EVAL_ONLY and "bfcl_pt" not in data.LOADERS
    spec = data.SOURCES["bfcl_pt"]
    assert spec["repo"] == harness.BFCL_PT["repo"] and spec["revision"] == harness.BFCL_PT["revision"]
    arquivos = {a for par in harness.BFCL_ARQUIVOS.values() for a in par if a}
    assert set(spec["files"]) == arquivos == set(harness.BFCL_PT_SHA256)
    assert harness.SHA256_FIXADOS["bfcl"] is harness.BFCL_SHA256


def test_load_cases_le_data_bfcl_pt(tmp_path, base, monkeypatch):
    """`load_cases("bfcl_pt")` lê `data/bfcl_pt` e confere o sha256 (aqui, o dos arquivos de exemplo)."""
    raiz = tmp_path / "data"
    raiz.mkdir()
    (raiz / "bfcl_pt").symlink_to(base, target_is_directory=True)
    monkeypatch.setattr(data, "DATA_DIR", raiz)
    monkeypatch.setattr(harness, "BFCL_PT_SHA256", {a: data.sha256_file(base / a) for a in harness.BFCL_PT_SHA256})
    cs = data.load_cases("bfcl_pt", cfg={})
    assert [c.id for c in cs if c.split == "dev"] == ["bfcl_pt:multiple_0", "bfcl_pt:irrelevance_0"]
