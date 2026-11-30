"""H17: roteamento pequeno x grande a partir do LLMRouterBench (`harness.roteamento_cases`), com arquivos falsos."""

import json
from pathlib import Path

import pytest

pytest.importorskip("jinja2")
from lumi_decision import harness  # noqa: E402


def _arq(base: Path, rel: str, notas):
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    recs = [{"index": i + 1, "origin_query": f"pergunta {i + 1}", "score": s, "cost": 0.01 * (i + 1)}
            for i, s in enumerate(notas)]
    p.write_text(json.dumps({"model_name": "x", "records": recs}), encoding="utf-8")


def test_gabarito_do_roteamento(tmp_path):
    base = tmp_path / "bench"
    _arq(base, "mmlu/test/P/a.json", [1.0, 0.0, 0.0, 1.0])
    _arq(base, "mmlu/test/G/b.json", [1.0, 1.0, 0.0, 0.0])
    _arq(base, "so_pequeno/test/P/a.json", [1.0])  # sem o grande: fica fora
    _arq(base, "arena/P/a.json", [0.0])           # sem split no caminho
    _arq(base, "arena/G/b.json", [1.0])
    cfg = tmp_path / "r.toml"
    cfg.write_text('pequeno = "P"\ngrande = "G"\nacerto_minimo = 0.5\nmax_caracteres = 5\n', encoding="utf-8")
    cs = {c.id: c for c in harness.roteamento_cases(base=base, config=cfg)}
    assert set(cs) == {"rota:mmlu:1", "rota:mmlu:2", "rota:mmlu:3", "rota:mmlu:4", "rota:arena:1"}
    assert cs["rota:mmlu:1"].gold == "pequeno" and cs["rota:mmlu:4"].gold == "pequeno"  # o pequeno acerta
    assert cs["rota:mmlu:2"].gold == "grande" and cs["rota:arena:1"].gold == "grande"   # só o grande acerta
    assert cs["rota:mmlu:3"].split == "descartado"                                        # nenhum acerta
    assert cs["rota:mmlu:1"].state == "Pedido:\npergu […]" and cs["rota:mmlu:2"].meta["custo_grande"] == 0.02


def test_politica_do_roteador():
    import importlib.util
    _p = Path(__file__).resolve().parents[1] / "scripts" / "analise_roteamento.py"
    s = importlib.util.spec_from_file_location("analise_roteamento", _p)
    ar = importlib.util.module_from_spec(s)
    s.loader.exec_module(ar)
    meta = {"a": {"acerto_pequeno": True, "acerto_grande": True, "custo_pequeno": 1.0, "custo_grande": 10.0},
            "b": {"acerto_pequeno": False, "acerto_grande": True, "custo_pequeno": 1.0, "custo_grande": 10.0}}
    p = {"a": 0.9, "b": 0.2}
    x = ar.politica(p, meta, 0.5)  # a -> pequeno, b -> grande: acerta os dois, custo 1 + 10
    assert x == {"acerto": 1.0, "custo": 11.0, "ao_grande": 0.5}
    assert ar.fixa(meta, ["a", "b"], "pequeno")["acerto"] == 0.5
    assert ar.fixa(meta, ["a", "b"], "oraculo") == {"acerto": 1.0, "custo": 11.0, "ao_grande": 0.5}
    rows = [{"case_id": "a", "probs": {"pequeno": 0.8}}, {"case_id": "a", "probs": {"pequeno": 0.6}}]
    assert ar.p_pequeno(rows) == {"a": pytest.approx(0.7)}
