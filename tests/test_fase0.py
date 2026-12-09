"""Fase 0: contagem do "nenhuma", vazamento do treino curto e correções na inferência, com dados sintéticos."""

import importlib.util
import math
from pathlib import Path

import pytest

from lumi_decision.schema import Case

_S = Path(__file__).resolve().parents[1] / "scripts"


def _mod(nome):
    s = importlib.util.spec_from_file_location(nome, _S / f"{nome}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


cn = _mod("contar_nenhuma")
cv = _mod("checar_vazamento_h9")
ci = _mod("correcoes_inferencia")


def test_reconhece_nenhuma_sem_pegar_classe_comum():
    assert cn.eh_nenhuma("no_tool", "Responder diretamente, sem chamar nenhuma ferramenta.")
    assert cn.eh_nenhuma("nenhuma", "Nenhuma: nenhuma das funções serve para este pedido.")
    assert cn.eh_nenhuma("neutro", "Nenhuma emoção clara")
    assert not cn.eh_nenhuma("True", "Sim")
    assert not cn.eh_nenhuma("ofensivo", "O texto contém ofensa a alguém, mas nenhum xingamento")


def _caso(i, gold, opts, fam="f", split="train"):
    return Case(id=f"s:{i}", group_id=f"g{i}", source="s", family=fam, split=split, held_out=False, qtype="choice",
                state="x", question="q", options=opts, gold=gold)


def test_contar():
    opts = [("a", "A"), ("no_tool", "Responder diretamente")]
    t, vistas = cn.contar([_caso(0, "a", opts), _caso(1, "no_tool", opts), _caso(2, "a", [("a", "A"), ("b", "B")])])
    v = t[("s", "f", "train", False)]
    assert (v["n"], v["menu"], v["gold"]) == (3, 2, 1)
    assert sum(vistas.values()) == 2


def test_vazamento_cruza_test_e_dev():
    reg = [{"fonte": "felhen", "familia": "x", "split": "descartado", "grupos": ["g1", "g2"]},
           {"fonte": "felhen", "familia": "x", "split": "train", "grupos": ["g3"]}]
    gps = {("felhen", "x"): {"test": {"g1", "g2"}, "dev": {"g3"}}}
    r = cv.cruzar(reg, gps)
    assert [(x["split"], x["n"], x["no_test"], x["no_dev"]) for x in r] == [("descartado", 2, 2, 0), ("train", 1, 0, 1)]


def _par(cid, gold, p_can, p_rev, opts=("a", "b", "nenhuma")):
    """Duas linhas (canonical e reversed) com probabilidades por opção."""
    out = []
    for order, p, pres in (("canonical", p_can, list(opts)), ("reversed", p_rev, list(opts)[::-1])):
        out.append({"case_id": cid, "order": order, "gold": gold, "presented": pres, "probs": dict(p),
                    "pred": max(p, key=p.get), "family": "f", "cand_mass": 1.0})
    return out


def test_media_das_ordens():
    rows = _par("c0", "a", {"a": 0.6, "b": 0.3, "nenhuma": 0.1}, {"a": 0.2, "b": 0.7, "nenhuma": 0.1})
    m = ci.media_ordens(rows)
    assert len(m) == 1 and m[0]["probs"]["a"] == pytest.approx(0.4) and m[0]["pred"] == "b"


def _com_vies_de_posicao(conteudo: dict, opts, bonus_primeira: float):
    """Probabilidade observada = conteúdo × exp(bônus) na primeira posição apresentada."""
    def obs(pres):
        w = {i: conteudo[i] * (math.exp(bonus_primeira) if k == 0 else 1.0) for k, i in enumerate(pres)}
        s = sum(w.values())
        return {i: v / s for i, v in w.items()}
    return obs(list(opts)), obs(list(opts)[::-1])


def test_pride2_tira_vies_de_primeira_posicao():
    opts = ("a", "b", "c")
    rows = []
    for i in range(40):
        cont = {"a": 0.45, "b": 0.35, "c": 0.20} if i % 2 else {"a": 0.20, "b": 0.35, "c": 0.45}
        can, rev = _com_vies_de_posicao(cont, opts, 1.5)
        rows += _par(f"c{i}", max(cont, key=cont.get), can, rev, opts)
    vies_antes = ci.a17.medir(rows)["vies_ordem"]
    depois = ci.tirar_prior(rows, ci.prior_posicao(rows))
    assert vies_antes > 0.5
    assert ci.a17.medir(depois)["vies_ordem"] == 0.0
    assert ci.acuracia(depois) == 1.0


def test_vies_no_nenhuma_e_escolhido_no_ajuste():
    rows = []
    for i in range(20):  # metade é "nenhuma", e o modelo dá pouca massa a ela
        gold = "nenhuma" if i % 2 else "a"
        p = {"a": 0.6, "b": 0.1, "nenhuma": 0.3} if gold == "nenhuma" else {"a": 0.8, "b": 0.1, "nenhuma": 0.1}
        rows += _par(f"c{i}", gold, p, p)
    assert ci.acuracia(rows) == 0.5
    b = ci.ajustar_vies(rows, "nenhuma")
    assert b > 0 and ci.acuracia(ci.com_vies(rows, b, "nenhuma")) == 1.0
    assert ci.ajustar_vies([r for r in rows if r["gold"] == "a"], "nenhuma") <= 0


def test_avaliar_tem_os_metodos():
    rows = _par("c0", "nenhuma", {"a": 0.5, "b": 0.2, "nenhuma": 0.3}, {"a": 0.4, "b": 0.2, "nenhuma": 0.4})
    nomes = [m for m, _, _ in ci.avaliar(rows, rows)]
    assert nomes == ["original", "media_ordens", "pride2", "vies_nenhuma", "pride2+vies"]


def test_poucos_pega_n_casos_com_as_duas_ordens():
    rows = [r for i in range(10) for r in _par(f"c{i}", "a", {"a": 0.6, "b": 0.3, "nenhuma": 0.1},
                                               {"a": 0.6, "b": 0.3, "nenhuma": 0.1})]
    sel = ci.poucos(rows, 3)
    assert len(sel) == 6 and len({r["case_id"] for r in sel}) == 3
