"""H19 (`scripts/h19_degradacao.py`): extração da letra da geração livre, peso do LoRA (w = 0 igual à base),
perplexidade, veredito e o resumo de ponta a ponta com arquivos pequenos. Os testes com torch/peft rodam no cluster."""

import argparse
import importlib.util
import json
import math
from pathlib import Path

import pytest

pytest.importorskip("jinja2")
pytest.importorskip("numpy")

from lumi_decision.prompts import load_template  # noqa: E402
from lumi_decision.schema import Case  # noqa: E402

_p = Path(__file__).resolve().parents[1] / "scripts" / "h19_degradacao.py"
_spec = importlib.util.spec_from_file_location("h19", _p)
h19 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h19)


# ---------------------------------------------------------------- extração da letra

@pytest.mark.parametrize("texto,esperada", [
    ("Resposta: C", "C"),
    ("O texto fala de efeito estufa, então reduzir o desmatamento ajuda.\n\nResposta: B", "B"),
    ("**Resposta:** D", "D"),
    ("Resposta: **E**", "E"),
    ("Resposta: (A)", "A"),
    ("Resposta: letra C", "C"),
    ("Resposta final: B", "B"),
    ("A resposta correta é a alternativa D.", "D"),
    ("Resposta: c)", "C"),
    ("Resposta: A) reduzir o calor", "A"),
    ("Resposta: A reduzir o calor irradiado", "A"),  # "A" é a letra, não o artigo
    ("Resposta: A alternativa C", "C"),  # aqui "A" é o artigo
    ("A alternativa correta é a B, pois o texto diz isso.", "B"),
    ("Primeiro pensei em A, mas a resposta é B.\nResposta: D", "D"),  # vale a última
    ("<think>talvez A</think>\nResposta: E", "E"),
    ("B", "B"),
    ("**B**", "B"),
    ("B) texto da opção", "B"),
    ("(D)", "D"),
    ("C\n\nPorque o texto diz isso.", "C"),
    ("The answer is B", "B"),  # padrões do H11
    ("A questão trata de energia.", None),  # "A" artigo no começo não é resposta
    ("E então concluímos que é isso.", None),
    ("Não sei responder.", None),
    ("Resposta: F", None),  # fora das 5 opções
])
def test_letra_da_geracao(texto, esperada):
    assert h19.letra_da_geracao(texto, 5) == esperada


def test_letra_fora_do_menu_curto():
    assert h19.letra_da_geracao("Resposta: D", 3) is None
    assert h19.letra_da_geracao("Resposta: C", 3) == "C"


@pytest.mark.parametrize("texto,esperado", [("B", True), ("**B**", True), (" B. ", True), ("(C)", True),
                                            ("Resposta: B", False), ("B) reduzir o calor", False)])
def test_so_letra(texto, esperado):
    assert h19.so_letra(texto) is esperado


def _caso(n=4, cid="c1"):
    return Case(id=cid, group_id=f"g:{cid}", source="vestbench_enem", family="enem", split="explorar", held_out=True,
                qtype="choice", state="Enunciado da questão.", question="Determine a alternativa correta.",
                options=[(chr(65 + i), f"opção {i}") for i in range(n)], gold="B")


def test_prompt_livre_troca_so_a_instrucao(tmp_path):
    from lumi_decision.prompts import order_options, user_message

    c = _caso()
    ops = order_options(c, "reversed")
    msg = h19.mensagem_livre(c, ops)
    assert msg.endswith(h19.PEDIDO_LIVRE) and h19.FIM_PADRAO not in msg
    assert msg[: -len(h19.PEDIDO_LIVRE)] == user_message(c, ops)[: -len(h19.FIM_PADRAO)]
    assert "A. opção 3" in msg  # ordem invertida
    tpl = tmp_path / "t.jinja"
    tpl.write_text("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                   "{% if add_generation_prompt %}<|im_start|>assistant\n"
                   "{% if not enable_thinking %}<think></think>{% endif %}{% endif %}", encoding="utf-8")
    p = h19.render_livre(load_template(tpl), c, ops)
    assert p.endswith("<|im_start|>assistant\n<think></think>") and h19.PEDIDO_LIVRE in p


# ---------------------------------------------------------------- peso do LoRA

class _Camada:
    def __init__(self, s=2.0, dora=False):
        self.scaling = {"default": s}
        self.lora_A = {"default": None}
        self.use_dora = {"default": dora}


class _Modelo:
    def __init__(self, camadas):
        self.camadas = camadas

    def modules(self):
        return [self, *self.camadas]


def test_escalar_lora_nao_acumula():
    m = _Modelo([_Camada(2.0), _Camada(0.5)])
    assert h19.escalar_lora(m, 0.0) == 2
    assert [c.scaling["default"] for c in m.camadas] == [0.0, 0.0]
    h19.escalar_lora(m, 0.5)  # parte do original, não do valor atual (que era 0)
    assert [c.scaling["default"] for c in m.camadas] == [1.0, 0.25]
    h19.escalar_lora(m, 1.0)
    assert [c.scaling["default"] for c in m.camadas] == [2.0, 0.5]


def test_escalar_lora_recusa_dora_e_modelo_sem_lora():
    with pytest.raises(ValueError):
        h19.escalar_lora(_Modelo([_Camada(dora=True)]), 0.5)
    with pytest.raises(ValueError):
        h19.escalar_lora(_Modelo([]), 0.5)


def test_escalar_lora_peft_w0_igual_base():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = torch.nn.Linear(6, 6), torch.nn.Linear(6, 3)

        def forward(self, x):
            return self.b(torch.relu(self.a(x)))

    torch.manual_seed(0)
    m, x = M(), torch.randn(4, 6)
    y_base = m(x).detach().clone()
    pm = peft.get_peft_model(m, peft.LoraConfig(r=2, lora_alpha=4, target_modules=["a", "b"],
                                                init_lora_weights=False)).eval()  # B aleatório (≠ 0)
    with torch.no_grad():
        y1 = pm(x)
        assert not torch.allclose(y1, y_base)
        assert h19.escalar_lora(pm, 0.0) == 2
        assert torch.equal(pm(x), y_base)  # w = 0: exatamente o modelo base
        h19.escalar_lora(pm, 1.0)
        assert torch.allclose(pm(x), y1)
        camada = pm.base_model.model.a  # numa camada só, a saída é linear em w
        h19.escalar_lora(pm, 0.0)
        s0 = camada(x)
        h19.escalar_lora(pm, 1.0)
        s1 = camada(x)
        h19.escalar_lora(pm, 0.5)
        assert torch.allclose(camada(x), (s0 + s1) / 2, atol=1e-6)


# ---------------------------------------------------------------- perplexidade

def test_nll_doc_igual_a_perda_do_modelo():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from lumi_decision.backends.hf import HFBackend

    class Tok:
        pad_token_id, eos_token_id, bos_token_id = 0, 1, 2

        def convert_tokens_to_ids(self, t):
            return 1

    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=50, n_embd=16, n_layer=2, n_head=2, n_positions=64)
    model = transformers.GPT2LMHeadModel(cfg).float()
    be = HFBackend(model_obj=model, tokenizer_obj=Tok(), device="cpu", eos_ids=[1])
    ids = [2, 5, 9, 13, 7, 30, 41, 3, 8, 22]
    nll, n = h19.nll_doc(be, ids, bloco=3)  # blocos pequenos de propósito
    with torch.no_grad():
        ref = model(input_ids=torch.tensor([ids]), labels=torch.tensor([ids])).loss.item() * (len(ids) - 1)
    assert n == len(ids) - 1
    assert nll == pytest.approx(ref, rel=1e-5)


def _ppl(ids, nll_por_token):
    return [{"doc_id": i, "n_tokens": 10 + k, "nll": nll_por_token * (10 + k)} for k, i in enumerate(ids)]


def test_ppl_e_bootstrap():
    base = _ppl(["a", "b", "c"], 2.0)
    assert h19.ppl_de(base) == pytest.approx(math.exp(2.0))
    igual = h19.bootstrap_ppl(base, base)
    assert igual["delta"] == 0 and igual["ic95"] == [0.0, 0.0]
    pior = h19.bootstrap_ppl(base, _ppl(["a", "b", "c"], 2.1))  # +0,1 nat por token em todos os documentos
    assert pior["delta"] == pytest.approx(math.exp(0.1) - 1)
    assert pior["ic95"] == pytest.approx([math.exp(0.1) - 1] * 2)
    with pytest.raises(ValueError):
        h19.bootstrap_ppl(base, _ppl(["a", "b"], 2.0))


def test_selecionar_docs():
    linhas = [{"id": f"d{i}", "text": "x" * (100 if i % 3 == 0 else 400)} for i in range(30)]
    a = h19.selecionar_docs(linhas, 5)
    assert a == h19.selecionar_docs(list(reversed(linhas)), 5)  # determinístico, não depende da ordem
    assert len(a) == 5 and all(len(d["text"]) >= h19.MIN_CHARS for d in a)
    assert len(h19.selecionar_docs(linhas, 100)) == 20  # os curtos ficam de fora


def test_ws_e_nomes():
    assert h19.ler_ws("0,0.25,0.5,0.75,1") == [0, 0.25, 0.5, 0.75, 1]
    assert [h19.nome_w(w) for w in (None, 0.0, 0.25, 1.0)] == ["base", "w0", "w0.25", "w1"]
    assert h19.w_do_nome("w0.75") == 0.75 and h19.w_do_nome("base") is None
    with pytest.raises(ValueError):
        h19.ler_ws("-1")


# ---------------------------------------------------------------- veredito e resumo

def test_veredito():
    assert h19.veredito_ppl(0.08, 0.06, 0.10) == "degrada"
    assert h19.veredito_ppl(0.01, -0.01, 0.03) == "não degrada"
    assert h19.veredito_ppl(0.04, 0.02, 0.07) == "inconclusivo"
    assert h19.veredito_gen(-0.05, -0.08, -0.02) == "degrada"
    assert h19.veredito_gen(0.0, -0.015, 0.015) == "não degrada"
    assert h19.veredito_gen(-0.01, -0.04, 0.02) == "inconclusivo"
    assert h19.veredito("não degrada", "degrada") == "degrada"
    assert h19.veredito("não degrada", "não degrada") == "não degrada"
    assert h19.veredito("não degrada", None) == "inconclusivo"  # sem o gerativo não dá para dizer que não degrada


def _linha(cid, order, gold, pred, **extra):
    probs = {k: (0.7 if k == pred else 0.1) for k in "ABCD"}
    return {"case_id": cid, "group_id": f"g:{cid}", "source": extra.pop("source", "vestbench_enem"), "family": "f",
            "held_out": True, "order": order, "gold": gold, "pred": pred, "probs": probs, **extra}


def _escrever(p: Path, linhas):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in linhas), encoding="utf-8")


def test_resumo_de_ponta_a_ponta(tmp_path):
    run = tmp_path / "h19_x"
    ids = [f"q{i}" for i in range(40)]
    for nome, nll, acerta_gen in (("w0", 2.0, True), ("w1", 2.3, False)):
        _escrever(run / nome / "ppl.jsonl", _ppl([f"d{i}" for i in range(20)], nll))
        gen = []
        for i, c in enumerate(ids):
            for o in ("canonical", "reversed"):
                gp = "B" if (acerta_gen or i % 2) else "A"
                gen.append(_linha(c, o, "B", "B", gen_pred=gp, gen_letra=gp, gen_text=f"Resposta: {gp}",
                                  gen_so_letra=False, gen_parada="eos", gen_tokens=20))
        _escrever(run / nome / "gerativo.jsonl", gen)
        _escrever(run / nome / "decisao_felhen_dev" / "predicoes.jsonl",
                  [_linha(c, o, "C", "C", source="felhen") for c in ids for o in ("canonical", "reversed")])
        # BFCL: metade com "nenhuma" certa; no w1 ele diz "nenhuma" também em 1 de cada 4 casos com função
        _escrever(run / nome / "decisao_bfcl_dev" / "predicoes.jsonl",
                  [_linha(c, o, "nenhuma" if i % 2 else "f", "nenhuma" if i % 2 or (nome == "w1" and i % 4 == 0)
                          else "f", source="bfcl") for i, c in enumerate(ids) for o in ("canonical", "reversed")])
    h19.cmd_resumo(argparse.Namespace(run=str(run), base=None, out=str(run / "resumo.md")))
    res = json.loads((run / "resumo.json").read_text(encoding="utf-8"))
    w1 = res["por_w"]["w1"]
    assert res["referencia"].startswith("w0")
    assert w1["gerativo"]["acc_geracao"]["media"] == pytest.approx(0.5)
    assert w1["gerativo"]["acc_letras"]["media"] == 1.0
    c = w1["contra_referencia"]
    assert c["ppl"]["delta"] == pytest.approx(math.exp(0.3) - 1) and c["ppl"]["veredito"] == "degrada"
    assert c["geracao"]["delta"] == pytest.approx(-0.5) and c["geracao"]["veredito"] == "degrada"
    assert c["decisao"]["felhen|reservadas"]["delta"] == 0
    assert c["veredito"] == "degrada"
    assert "contra_referencia" not in res["por_w"]["w0"]
    assert res["por_w"]["w0"]["decisao"]["bfcl|reservadas"]["nenhuma_falsa"] == 0
    assert w1["decisao"]["bfcl|reservadas"]["nenhuma_falsa"] == pytest.approx(0.5)
    assert w1["decisao"]["bfcl|reservadas"]["acc_nenhuma"] == 1.0
    md = (run / "resumo.md").read_text(encoding="utf-8")
    assert "| w1 |" in md and "diz \"nenhuma\" sem ser" in md and "ECE felhen|reservadas" in md


def test_resumo_trava_w0_contra_base(tmp_path):
    base, run = tmp_path / "h19_lumi", tmp_path / "h19_lumi_h4"
    linhas_gen = [_linha("q1", o, "B", "B", gen_pred="B", gen_letra="B", gen_text="Resposta: B", gen_so_letra=False,
                         gen_parada="eos", gen_tokens=5) for o in ("canonical", "reversed")]
    for pasta in (base / "base", run / "w0"):
        _escrever(pasta / "ppl.jsonl", _ppl(["d1", "d2"], 2.0))
        _escrever(pasta / "gerativo.jsonl", linhas_gen)
    _escrever(run / "w1" / "ppl.jsonl", _ppl(["d1", "d2", "d3"], 2.0))  # outro nº de documentos: não pareia
    for d in (base, run):
        (d / "meta.json").write_text(json.dumps({"impressao": {"n_docs": 2}}), encoding="utf-8")
    h19.cmd_resumo(argparse.Namespace(run=str(run), base=str(base), out=None))
    res = json.loads((run / "resumo.json").read_text(encoding="utf-8"))
    assert res["trava_w0_igual_base"]["max_dif_nll_doc"] == 0
    assert res["trava_w0_igual_base"]["geracao_texto_igual"] == 1.0
    assert "ppl" in res["por_w"]["w1"]["contra_referencia"]["erros"]
