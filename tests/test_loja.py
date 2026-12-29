import json
import sys
import threading
from http.client import HTTPConnection
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exemplos" / "loja"))
import servidor as s  # noqa: E402


def falso(nome, conf, segunda="nenhuma"):
    probs = {nome: conf, segunda: 1 - conf}
    return lambda _texto: {"ferramenta": nome, "confianca": conf, "probs": probs, "ms": 50}


def sit(at, n):
    return at._pedido(n)["situacao"]


def ids(at):
    return {v[0]: k for k, v in at.opcoes.items()}


def test_confianca_alta_age_sozinho():
    at = s.Atendimento(falso("rastrear_pedido", .995), .99)
    at.mensagem("meu pacote não chegou")
    assert "4821" in at.conversa[-1]["texto"] and at.decisao["veredito"] == "Agiu sozinho" and not at.opcoes


def test_confianca_baixa_pergunta_e_so_age_depois():
    at = s.Atendimento(falso("trocar_ou_devolver", .98), .99)
    at.mensagem("o tênis ficou apertado")
    assert sit(at, "4766") == "entregue" and at.decisao["veredito"] == "Perguntou antes"
    at.mensagem("sim")
    assert sit(at, "4766") == "troca aberta"


def test_cancelar_confirma_mesmo_com_certeza():
    at = s.Atendimento(falso("cancelar_pedido", .9999), .99)
    at.mensagem("cancela o 4821")
    assert sit(at, "4821") == "a caminho" and at.decisao["veredito"] == "Pediu confirmação"
    b = ids(at)["Cancelar o pedido"]
    at.apertar(b)
    assert sit(at, "4821") == "cancelado"
    with pytest.raises(ValueError):
        at.apertar(b)  # o mesmo botão não vale duas vezes


def test_cancelar_pergunta_qual_e_nao_desiste():
    at = s.Atendimento(falso("cancelar_pedido", .9999), .99)
    at.mensagem("quero cancelar")
    assert at.conversa[-1]["texto"] == s.QUAL["cancelar_pedido"]
    at.mensagem("4807")
    assert "4807" in at.conversa[-1]["texto"] and sit(at, "4807") == "aguardando pagamento"
    at.mensagem("não")
    assert {p["situacao"] for p in at.pedidos} == {"a caminho", "aguardando pagamento", "entregue"}


def test_sim_nao_escolhe_quando_ha_duas_acoes():
    at = s.Atendimento(falso("trocar_ou_devolver", .6, "cancelar_pedido"), .99)
    at.mensagem("não quero mais")
    assert len(at.opcoes) == 3 and at._resposta_curta("sim") is None


def test_pedido_que_nao_serve_e_nenhuma():
    at = s.Atendimento(falso("cancelar_pedido", .9999), .99)
    at.mensagem("cancela o 4766")
    assert "Não dá" in at.conversa[-1]["texto"] and sit(at, "4766") == "entregue"
    at = s.Atendimento(falso("nenhuma", .999, "rastrear_pedido"), .99)
    at.mensagem("vocês têm loja em Goiânia?")
    assert at.decisao["veredito"] == "Não agiu" and list(ids(at)) == ["Falar com atendente"]


def test_modelo_que_falha_nao_mexe_na_conversa():
    def quebra(_):
        raise RuntimeError("caiu")
    at = s.Atendimento(quebra, .99)
    with pytest.raises(RuntimeError):
        at.mensagem("oi")
    assert at.conversa == []


def test_http_recusa_outro_site_e_entrada_ruim():
    class M:
        situacao = "pronto"
    app = s.criar_app(s.Atendimento(falso("rastrear_pedido", .995), .99), M, 0)
    porta = app.server_address[1]
    threading.Thread(target=app.serve_forever, daemon=True).start()

    def post(rota, corpo, **h):
        c = HTTPConnection("127.0.0.1", porta, timeout=5)
        c.request("POST", rota, corpo.encode(), {"Content-Type": "application/json", **h})
        r = c.getresponse()
        return r.status, json.loads(r.read())

    try:
        assert post("/api/mensagem", '{"texto":"cadê"}')[0] == 200
        assert post("/api/mensagem", '{"texto":"cadê"}', Host="site-mau.com")[0] == 403
        assert post("/api/mensagem", "texto=x", **{"Content-Type": "text/plain"})[0] == 403
        assert post("/api/mensagem", "[1]")[0] == 400 and post("/api/mensagem", '{"texto":"  "}')[1]["erro"]
        assert post("/api/mensagem", json.dumps({"texto": "a" * 501}))[0] == 400
        assert post("/api/opcao", '{"id":"b999"}')[0] == 400
        assert post("/api/recomecar", "{}")[1]["conversa"] == []
    finally:
        app.shutdown()
        app.server_close()
