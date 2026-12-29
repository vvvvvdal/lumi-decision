import math

import pytest

from lumi_decision.decidir import Decisor, ler_ferramentas, montar_caso, texto
from lumi_decision.harness import MAX_DESC, NENHUMA, PERGUNTA_BFCL

FS = [{"name": "criar_evento", "description": "Cria um evento na agenda"}, {"name": "buscar_web", "description": "Busca na internet"}]


class Falso:
    """Tokeniza por caractere e devolve as probabilidades dadas, na ordem do menu."""
    props = {"chat_template": "{{ messages[0]['content'] }}\n"}

    def __init__(self, probs):
        self.p, self.prompt = probs, None

    def tokenize(self, s):
        return [ord(c) for c in s]

    def readout(self, ids, cands):
        self.prompt = "".join(map(chr, ids))
        assert [chr(c) for c in cands] == list("ABCDEFGH")[: len(self.p)]
        return [math.log(x) - 3 for x in self.p], {"latency_ms": 12.3}


def test_escolhe_e_diz_se_executa():
    b = Falso([.995, .003, .002])
    r = Decisor(backend=b).decidir("Marca dentista", FS)
    assert r["ferramenta"] == "criar_evento" and r["executar"] and r["confianca"] == pytest.approx(.995)
    assert "Usuário: Marca dentista" in b.prompt and PERGUNTA_BFCL in b.prompt
    assert "A. criar_evento: Cria um evento na agenda" in b.prompt and f"C. {NENHUMA[1]}" in b.prompt


def test_nao_executa_com_pouca_confianca_nem_com_nenhuma():
    assert not Decisor(backend=Falso([.6, .3, .1])).decidir("x", FS)["executar"]
    assert Decisor(backend=Falso([.6, .3, .1]), minimo=.5).decidir("x", FS)["executar"]
    r = Decisor(backend=Falso([.01, .01, .98])).decidir("x", FS)
    assert r["ferramenta"] == "nenhuma" and not r["executar"]


def test_quase_no_corte_nao_aparece_arredondado_para_cima():
    r = Decisor(backend=Falso([.9896, .01, .0004])).decidir("x", FS)
    assert not r["executar"] and "98.9%" in texto(r, .99) and "NÃO execute" in texto(r, .99)


def test_sem_nenhuma_e_conversa():
    b = Falso([.9, .1])
    r = Decisor(backend=b).decidir([{"role": "user", "content": "oi"}, {"role": "assistant", "content": "olá"}], FS, com_nenhuma=False)
    assert set(r["probs"]) == {"criar_evento", "buscar_web"} and "nenhuma" not in b.prompt
    assert "Usuário: oi\nAssistente: olá" in b.prompt


def test_mesmo_prompt_do_bfcl_e_formato_openai():
    openai = [{"type": "function", "function": f} for f in FS]
    assert ler_ferramentas(openai) == ler_ferramentas(FS)
    longa = ler_ferramentas([{"name": "x", "description": "a" * 999}])[0][1]
    assert len(longa) == len("x: ") + MAX_DESC


@pytest.mark.parametrize("fs", [[], [{"description": "sem nome"}], [FS[0], FS[0]], [{"name": "nenhuma"}],
                                [{"name": f"f{i}"} for i in range(26)]])
def test_menu_invalido(fs):
    with pytest.raises(ValueError):
        montar_caso("x", fs)


def test_pedido_vazio():
    with pytest.raises(ValueError):
        montar_caso("  ", FS)
