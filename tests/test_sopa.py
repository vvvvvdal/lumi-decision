"""A sopa é a média exata de ΔW das sementes."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location("sopa", Path(__file__).resolve().parents[1] / "scripts" / "sopa_adaptadores.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
CFG = {"r": 4, "lora_alpha": 8, "target_modules": ["q"], "base_model_name_or_path": "x"}


def test_media_exata():
    es = [{"m.lora_A.weight": torch.randn(4, 10), "m.lora_B.weight": torch.randn(7, 4)} for _ in range(3)]
    sm, cm = m.sopa(es, [CFG] * 3)
    assert cm["r"] == 12 and cm["lora_alpha"] == 24 and sm["m.lora_A.weight"].shape == (12, 10)
    media = sum(2 * e["m.lora_B.weight"] @ e["m.lora_A.weight"] for e in es) / 3
    assert torch.allclose(2 * sm["m.lora_B.weight"] @ sm["m.lora_A.weight"], media, atol=1e-5)
    assert m.erro(es, [CFG] * 3, sm, cm) < 1e-5


def test_recusa_receitas_diferentes():
    e = {"m.lora_A.weight": torch.randn(4, 10), "m.lora_B.weight": torch.randn(7, 4)}
    with pytest.raises(ValueError):
        m.sopa([e, e], [CFG, {**CFG, "r": 8}])


def test_acha_fonte_na_cadeia(tmp_path):
    import json

    def run(nome, fontes, ini=""):
        d = tmp_path / nome
        d.mkdir()
        (d / "treino_meta.json").write_text(json.dumps(
            {"config": {"sources": fontes, "init_adapter": ini}, "por_familia": {f"{f}|x": 1 for f in fontes}}))
        return d
    base = run("base", ["felhen", "traces"])
    limpa = run("limpa", ["felhen"])
    assert "traces" in m.fontes_da_cadeia(run("a", ["felhen"], f"{base}/adapter"))[str(base)]
    assert not any("traces" in v for v in m.fontes_da_cadeia(run("b", ["felhen"], f"{limpa}/adapter")).values())
