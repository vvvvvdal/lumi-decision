import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analise_corte as ac  # noqa: E402


def r(pred, gold, conf):
    return {"pred": pred, "gold": gold, "probs": {pred: conf, "outra": 1 - conf}, "group_id": f"{pred}{gold}{conf}"}


def test_nenhuma_nao_conta_como_acao():
    m = ac.medir([r("a", "a", .9), r("nenhuma", "a", .99), r("a", "b", .9), r("a", "b", .6)], .8)
    assert (m["n"], m["acerto"], m["age"], m["errada"]) == (2, .5, .5, .25)


def test_menor_corte_que_serve_em_todos():
    x = [r("a", "a", .95)] * 9 + [r("a", "b", .70)] * 9
    y = [r("a", "a", .95)] * 9 + [r("a", "b", .80)] * 9
    assert ac.escolher({"x": x}) == .71 and ac.escolher({"x": x, "y": y}) == .81
    assert ac.escolher({"x": [r("a", "b", .999)]}) is None
