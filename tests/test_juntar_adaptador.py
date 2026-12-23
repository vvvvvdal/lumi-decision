import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from juntar_adaptador import escala, juntar, nome_na_base  # noqa: E402

K = "base_model.model.model.layers.0.mixer.in_proj.lora_{}.weight"


def test_nome():
    assert nome_na_base(K.format("A")) == "backbone.layers.0.mixer.in_proj.weight"
    with pytest.raises(ValueError):
        nome_na_base("outra.coisa")


def test_junta_e_so_mexe_onde_ha_lora():
    base = {"backbone.layers.0.mixer.in_proj.weight": torch.randn(6, 4), "lm_head.weight": torch.randn(3, 4)}
    A, B, x = torch.randn(2, 4), torch.randn(6, 2), torch.randn(4)
    out, n = juntar(base, {K.format("A"): A, K.format("B"): B}, escala({"r": 2, "lora_alpha": 4}))
    assert n == 1 and out["lm_head.weight"] is base["lm_head.weight"]
    w = "backbone.layers.0.mixer.in_proj.weight"
    assert torch.allclose(out[w] @ x, base[w] @ x + 2 * (B @ (A @ x)), atol=1e-5)


def test_recusa_o_que_nao_sabe_juntar():
    with pytest.raises(ValueError):
        escala({"r": 2, "lora_alpha": 4, "use_dora": True})
    with pytest.raises(ValueError):
        juntar({}, {K.format("A"): torch.zeros(2, 4), K.format("B"): torch.zeros(6, 2)}, 1.0)
