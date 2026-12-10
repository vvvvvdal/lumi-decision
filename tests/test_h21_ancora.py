"""H21: âncora em texto (KL para o Lumi original em documentos em português), num GPT-2 minúsculo em CPU."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from lumi_decision import lora  # noqa: E402
from lumi_decision.data import ARTIFACTS_DIR  # noqa: E402
from lumi_decision.prompts import load_template  # noqa: E402
from lumi_decision.schema import Case  # noqa: E402

TOKENIZER = ARTIFACTS_DIR / "lumi" / "tokenizer.json"
pytestmark = pytest.mark.skipif(not TOKENIZER.exists(), reason="artefatos do Lumi não baixados")

TEXTOS = ["O gato subiu no telhado e não quis mais descer.", "Choveu muito em Goiânia nesta semana.",
          "A receita leva farinha, ovos e leite.", "O ônibus atrasou de novo hoje cedo.",
          "Ela estudou a noite inteira para a prova de cálculo.", "O mercado fecha às dez da noite."]


@pytest.fixture(scope="module")
def tok():
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), eos_token="<|im_end|>", pad_token="<unk>")


def _tiny(seed=0):
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(seed)
    # sem dropout no modelo base (como o Lumi): o modo treino não sorteia nada fora do LoRA
    return GPT2LMHeadModel(GPT2Config(vocab_size=131072, n_embd=16, n_layer=1, n_head=2, n_positions=2048,
                                      eos_token_id=11, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)).float()


def _com_lora(seed=0, deslocar=0.0):
    m = _tiny(seed)
    for p in m.parameters():
        p.requires_grad_(False)
    m = lora.apply_lora(m, r=4, alpha=8, dropout=0.0, targets=["c_attn"])
    if deslocar:  # como um --init-adapter: o adaptador já mexe na saída antes do treino
        with torch.no_grad():
            for n, p in m.named_parameters():
                if "lora_B" in n:
                    p.add_(deslocar)
    return m


def _ids(tok, texto):
    return tok(texto, add_special_tokens=False)["input_ids"]


def _kl_manual(base, modelo, ids):
    """KL(p_base || p_modelo) somado nas posições, numa conta só (sem blocos), por outro caminho."""
    x = torch.tensor([ids])
    with torch.no_grad():
        lp_b = torch.log_softmax(base(input_ids=x).logits[0].float(), dim=-1)
    lp_m = torch.log_softmax(modelo(input_ids=x).logits[0].float(), dim=-1)
    return torch.nn.functional.kl_div(lp_m, lp_b, log_target=True, reduction="sum")


def test_kl_zero_quando_o_adaptador_nao_tem_efeito(tok):
    m = _com_lora()  # B = 0: o adaptador não muda nada
    m.train()
    s, n = lora.kl_texto(m, _ids(tok, TEXTOS[0]), None, bloco=4)
    assert n == len(_ids(tok, TEXTOS[0])) and abs(float(s.detach())) < 1e-6
    assert m.training  # a referência passa por eval() e devolve o modo de treino


def test_referencia_e_o_modelo_base_sem_o_adaptador_inicial(tok):
    """`disable_adapter` tira o adaptador inteiro (inclusive o carregado no início): a referência é o modelo base."""
    m, base = _com_lora(deslocar=0.3), _tiny()
    ids = _ids(tok, TEXTOS[1])
    s, _ = lora.kl_texto(m, ids, None, bloco=3)
    s = float(s.detach())
    ref = float(_kl_manual(base, m, ids).detach())
    assert s > 1e-2
    assert s == pytest.approx(ref, rel=1e-3)  # FP32 num vocabulário de 131 mil: a soma cancela um pouco
    s_inteiro, _ = lora.kl_texto(m, ids, None, bloco=10_000)  # os blocos não mudam a conta
    assert s == pytest.approx(float(s_inteiro.detach()), rel=1e-4)


def test_perda_com_ancora_e_a_soma_esperada(tok):
    """Gradiente de (perda das opções)/n + ancora_texto_loss = gradiente de (perda das opções)/n + beta·KL médio
    calculado à parte; e o termo devolvido vale beta·KL médio."""
    from lumi_decision.prompts import load_template as lt

    beta = 0.7
    enc = lora.Encoder(lambda t: _ids(tok, t), lt(ARTIFACTS_DIR / "lumi" / "chat_template.jinja"), n_checks=2)
    c = Case(id="c0", group_id="g0", source="t", family="f", split="train", held_out=False, qtype="choice",
             state="estado", question="qual?", options=[(f"o{k}", f"opção {k}") for k in range(3)], gold="o1")
    exs = [enc(c, "canonical", soft=False)]
    docs = [_ids(tok, TEXTOS[2]), _ids(tok, TEXTOS[3])]

    def grads(m):
        g = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
        m.zero_grad(set_to_none=True)
        return g

    m = _com_lora(deslocar=0.05)
    m.train()
    perda, _, _ = lora.batch_loss(m, exs, pad_id=0)
    (perda / len(exs)).backward()
    termo, kl = lora.ancora_texto_loss(m, docs, None, beta, bloco=4)
    termo.backward()
    g_nosso = grads(m)

    base = _tiny()
    perda2, _, _ = lora.batch_loss(m, exs, pad_id=0)
    kl_ref = sum(_kl_manual(base, m, d) for d in docs) / sum(len(d) for d in docs)
    (perda2 / len(exs) + beta * kl_ref).backward()
    g_ref = grads(m)

    assert kl == pytest.approx(float(kl_ref), rel=1e-4) and kl > 0
    assert float(termo) == pytest.approx(beta * float(kl_ref), rel=1e-4)
    assert g_nosso.keys() == g_ref.keys() and g_nosso
    for n in g_nosso:
        assert torch.allclose(g_nosso[n], g_ref[n], rtol=1e-3, atol=1e-7), n


def test_rodizio_deterministico(tmp_path):
    arq = tmp_path / "docs.jsonl"
    arq.write_text("".join(json.dumps({"id": f"d{i}", "text": t}) + "\n" for i, t in enumerate(TEXTOS)), encoding="utf-8")
    a, b = lora.ancora_docs(arq, 0), lora.ancora_docs(arq, 0)
    assert [d["id"] for d in a] == [d["id"] for d in b]
    assert [d["id"] for d in lora.ancora_docs(arq, 1)] != [d["id"] for d in a]
    vistos = [d["id"] for p in range(3) for d in lora.ancora_lote(a, p, 2)]
    assert vistos == [d["id"] for d in a]  # 3 passos × 2 = uma volta, sem repetir
    assert lora.ancora_lote(a, 3, 2) == lora.ancora_lote(a, 0, 2)  # e recomeça
    assert lora.ancora_ids(lambda t: list(range(100)), "x", 5, bos=7) == [7, 0, 1, 2, 3, 4]
    assert lora.ancora_ids(lambda t: list(range(100)), "x", 5) == [0, 1, 2, 3, 4]


# ------------------------------------------------------------------ no treino

def _casos():
    cs = [Case(id=f"c{i}", group_id=f"g{i}", source="t", family="f", split="train", held_out=False, qtype="choice",
               state="estado " * (i % 7 + 1), question="qual?",
               options=[(f"o{k}", f"opção {k}") for k in range(2 + i % 3)], gold="o1") for i in range(24)]
    return cs


def _train(tmp, tok, cfg, **kw):
    return lora.train(cfg, tmp, model=_tiny(), tok=tok, device="cpu", cases=_casos(),
                      template=load_template(ARTIFACTS_DIR / "lumi" / "chat_template.jinja"), targets=["c_attn"], **kw)


KW = dict(batch_examples=6, token_budget=900, max_micro=4, r=4, alpha=8, dropout=0.0, lr=5e-3, seed=2)


def test_desligada_nao_chama_nada_novo(tok, tmp_path, monkeypatch):
    def proibido(*a, **k):
        raise AssertionError("a âncora não deveria ser chamada com beta = 0")

    for nome in ("ancora_docs", "ancora_lote", "ancora_ids", "kl_texto", "ancora_texto_loss"):
        monkeypatch.setattr(lora, nome, proibido)
    cfg = lora.TrainConfig(ancora_texto_arquivo=str(tmp_path / "nao_existe.jsonl"), **KW)
    res = _train(tmp_path / "r", tok, cfg)
    assert not res["interrompido"]
    linhas = [json.loads(x) for x in (tmp_path / "r" / "treino.jsonl").read_text().splitlines()]
    assert linhas and not any("kl_texto" in r for r in linhas)
    meta = json.loads((tmp_path / "r" / "treino_meta.json").read_text(encoding="utf-8"))
    assert "h21_ancora_texto" not in meta and meta["config"]["ancora_texto_beta"] == 0.0


def test_treino_com_ancora_loga_e_retoma_igual(tok, tmp_path):
    from safetensors.torch import load_file

    arq = tmp_path / "docs.jsonl"
    arq.write_text("".join(json.dumps({"id": f"d{i}", "text": t}) + "\n" for i, t in enumerate(TEXTOS)), encoding="utf-8")
    cfg = lora.TrainConfig(ancora_texto_beta=0.5, ancora_texto_tokens=8, ancora_texto_lote=2,
                           ancora_texto_arquivo=str(arq), **KW)
    full = _train(tmp_path / "direto", tok, cfg)
    assert not full["interrompido"]
    meta = json.loads((tmp_path / "direto" / "treino_meta.json").read_text(encoding="utf-8"))
    h21 = meta["h21_ancora_texto"]
    assert h21["n_docs"] == len(TEXTOS) and h21["beta"] == 0.5 and h21["docs_por_passo"] == 2 and h21["sha256"]
    linhas = [json.loads(x) for x in (tmp_path / "direto" / "treino.jsonl").read_text().splitlines()]
    assert linhas[-1]["kl_texto"] > 0  # o adaptador saiu do zero
    assert linhas[-1]["perda_ancora"] == pytest.approx(0.5 * linhas[-1]["kl_texto"])
    # a âncora muda o treino; o rodízio por passo deixa a retomada igual ao treino direto
    sem = _train(tmp_path / "sem", tok, lora.TrainConfig(ancora_texto_arquivo=str(arq), **KW))
    assert sem["passo"] == full["passo"]
    ld = lambda d: load_file(str(tmp_path / d / "adapter" / "adapter_model.safetensors"))  # noqa: E731
    a, s = ld("direto"), ld("sem")
    assert any(not torch.equal(a[k], s[k]) for k in a)
    part = _train(tmp_path / "parado", tok, cfg, _stop_after=2)
    assert part["interrompido"]
    _train(tmp_path / "parado", tok, cfg)
    b = ld("parado")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_checkpoint_antigo_sem_os_campos_novos_retoma(tok, tmp_path):
    arq = tmp_path / "docs.jsonl"
    arq.write_text("".join(json.dumps({"id": f"d{i}", "text": t}) + "\n" for i, t in enumerate(TEXTOS)), encoding="utf-8")
    cfg = lora.TrainConfig(**KW)
    _train(tmp_path / "x", tok, cfg, _stop_after=1)
    est = tmp_path / "x" / "checkpoint" / "estado.json"
    st = json.loads(est.read_text())
    for k in lora.CAMPOS_NOVOS:
        st["config"].pop(k)
    est.write_text(json.dumps(st))
    assert not _train(tmp_path / "x", tok, cfg)["interrompido"]
    _train(tmp_path / "y", tok, cfg, _stop_after=1)  # mas ligar a âncora no meio do caminho é recusado
    with pytest.raises(SystemExit, match="outra configuração"):
        _train(tmp_path / "y", tok, lora.TrainConfig(**{**cfg.__dict__, "ancora_texto_beta": 0.1,
                                                       "ancora_texto_arquivo": str(arq)}))


def test_linha_de_comando(monkeypatch):
    visto = {}

    def falso(cfg, out, resume=True):
        visto["cfg"] = cfg
        return {"interrompido": False}

    monkeypatch.setattr(lora, "train", falso)
    with pytest.raises(SystemExit):
        lora.main(["--out", "x", "--ancora-texto-beta", "0.1", "--ancora-texto-tokens", "256",
                   "--ancora-texto-lote", "4"])
    c = visto["cfg"]
    assert (c.ancora_texto_beta, c.ancora_texto_tokens, c.ancora_texto_lote) == (0.1, 256, 4)
    assert c.ancora_texto_arquivo == "data/h19/fineweb2_por_ancora.jsonl"
    assert lora.ancora_caminho(c.ancora_texto_arquivo).name == "fineweb2_por_ancora.jsonl"
    assert lora.ancora_caminho(c.ancora_texto_arquivo).is_absolute()
