"""H22: o arquivo do replay (provas fora do ENEM com as respostas do Lumi). Sem torch."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
spec = importlib.util.spec_from_file_location("h22_replay", RAIZ / "scripts" / "h22_replay.py")
h22 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h22)

from lumi_decision.data import DISCARDED, TextosProtegidos  # noqa: E402
from lumi_decision.schema import Case  # noqa: E402


def caso(cid, prova="fuvest", state="Texto da questão sobre fotossíntese e respiração celular.", split="explorar"):
    return Case(id=f"vestbench:{cid}", group_id=cid, source=f"vestbench_{prova}", family=prova, split=split,
                held_out=True, qtype="choice", state=state, question="Determine a alternativa correta.",
                options=[("A", "um"), ("B", "dois"), ("C", "três"), ("D", "quatro")], gold="B")


def test_formato_perto_de_um_terco_letra():
    n = sum(h22.formato(f"vestbench:x-{i}") == "letra" for i in range(3000))
    assert abs(n / 3000 - 1 / 3) < 0.03


def test_recorte_rodizio_entre_provas():
    por = {"a": [caso(f"a{i}", "a") for i in range(10)], "b": [caso(f"b{i}", "b") for i in range(2)]}
    out = h22.recorte(por, 6)
    assert len(out) == 6
    assert sum(c.family == "b" for c in out) == 2  # a menor entra inteira antes de a maior completar
    assert h22.recorte(por, 6) == out  # determinístico


def test_filtrar_tira_posicional_e_copia_do_enem():
    enem = ("No ENEM de 2016 a queima de pneus libera dióxido de enxofre e óxidos de nitrogênio que "
            "reagem com a água da chuva formando ácidos fortes que corroem monumentos")
    prot = TextosProtegidos([enem], 13)
    casos = [caso("ok"), caso("pos", split=DISCARDED), caso("copia", state="Leia: " + enem + ".")]
    ok, motivos = h22.filtrar(casos, prot)
    assert [c.id for c in ok] == ["vestbench:ok"]
    assert motivos == {"posicional": 1, "enem_13gramas": 1}


def test_sem_bos_e_documento_letra():
    assert h22.sem_bos("<s><|im_start|>user", "<s>") == "<|im_start|>user"
    assert h22.sem_bos("<|im_start|>user", "<s>") == "<|im_start|>user"
    assert h22.sem_bos("<|im_start|>user", None) == "<|im_start|>user"
    texto, letra = h22.documento_letra("PROMPT", {"presented": ["A", "B", "C", "D"], "pred": "C"})
    assert (texto, letra) == ("PROMPTC", "C")


@pytest.mark.skipif(not h22.PROVAS_JSONL.exists(), reason="data/h22/provas.jsonl não gerado (rode `preparar`)")
def test_provas_jsonl_sem_enem():
    linhas = [json.loads(x) for x in h22.PROVAS_JSONL.read_text(encoding="utf-8").splitlines()]
    assert len(linhas) == h22.N_PADRAO
    assert not any("enem" in r["id"].lower() or r["family"] not in h22.PROVAS for r in linhas)
    assert len({r["id"] for r in linhas}) == len(linhas)
    casos = h22.ler_casos(h22.PROVAS_JSONL)
    assert all(fmt == h22.formato(c.id) for c, fmt in casos)
