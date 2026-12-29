"""Demonstração: atendimento de uma loja online inventada, com o Lumi decision no PC.

O modelo só escolhe a ação. O programa confere os pedidos, pergunta quando a confiança fica abaixo do corte e sempre confirma
antes de cancelar. As respostas ao cliente são textos prontos.

Uso: python exemplos/loja/servidor.py --modelo MODELO.gguf --servidor llama-server   (abre em http://127.0.0.1:8020)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1] / "src"))

from lumi_decision.decidir import MINIMO, Decisor  # noqa: E402

LOJA = json.loads((AQUI / "loja.json").read_text(encoding="utf-8"))
FERRAMENTAS = json.loads((AQUI / "ferramentas.json").read_text(encoding="utf-8"))
NOMES = {"rastrear_pedido": "Rastrear pedido", "trocar_ou_devolver": "Trocar ou devolver",
         "segunda_via_boleto": "Segunda via do boleto", "cancelar_pedido": "Cancelar pedido",
         "falar_com_atendente": "Falar com atendente", "nenhuma": "Nenhuma serve"}
PERGUNTA = {"rastrear_pedido": "Você quer saber onde está um pedido?", "trocar_ou_devolver": "Você quer fazer uma troca ou devolução?",
            "segunda_via_boleto": "Você quer o boleto de novo?", "cancelar_pedido": "Você quer cancelar um pedido?",
            "falar_com_atendente": "Você quer falar com um atendente?"}
# Em que situação o pedido precisa estar para a ação valer.
VALE = {"rastrear_pedido": {"a caminho"}, "trocar_ou_devolver": {"entregue"}, "segunda_via_boleto": {"aguardando pagamento"},
        "cancelar_pedido": {"a caminho", "aguardando pagamento"}}
SEM_PEDIDO = {"rastrear_pedido": "Você não tem pedido a caminho agora.",
              "trocar_ou_devolver": "Só dá para trocar o que já foi entregue, e você não tem nenhum pedido assim.",
              "segunda_via_boleto": "Você não tem boleto em aberto.", "cancelar_pedido": "Você não tem pedido que dê para cancelar."}
QUAL = {"rastrear_pedido": "Qual pedido você quer rastrear?", "trocar_ou_devolver": "Qual produto você quer trocar ou devolver?",
        "segunda_via_boleto": "De qual pedido é o boleto?", "cancelar_pedido": "Qual pedido você quer cancelar?"}
OUTRA_MINIMA = 0.05  # a 2ª opção só vira botão se tiver pelo menos 5%
MAX_TEXTO = 500
SIM = re.compile(r"(sim|s|isso|pode|pode sim|quero|quero sim|isso mesmo|confirmo)[.! ]*", re.I)
NAO = re.compile(r"(n[aã]o|n|nenhum[a]?|deixa|deixa pra l[aá])[.! ]*", re.I)


class Atendimento:
    """Uma conversa. `decidir(texto)` devolve o dicionário do `Decisor`."""

    def __init__(self, decidir, minimo: float = MINIMO):
        self.decidir, self.minimo, self.trava = decidir, minimo, threading.Lock()
        self.recomecar()

    def recomecar(self) -> None:
        self.pedidos = copy.deepcopy(LOJA["pedidos"])
        self.conversa: list[dict] = []
        self.decisao: dict | None = None
        self.opcoes: dict[str, tuple] = {}  # botões que valem agora; o navegador só manda o id
        self._n = 0

    def estado(self) -> dict:
        return {"loja": LOJA["loja"], "cliente": LOJA["cliente"], "pedidos": self.pedidos, "conversa": self.conversa,
                "decisao": self.decisao, "opcoes": [{"id": k, "texto": v[0]} for k, v in self.opcoes.items()],
                "minimo": self.minimo}

    # ------------------------------------------------------------ entradas
    def mensagem(self, texto: str) -> None:
        texto = texto.strip()
        if not texto:
            raise ValueError("Escreva uma mensagem.")
        if len(texto) > MAX_TEXTO:
            raise ValueError(f"A mensagem passou de {MAX_TEXTO} letras.")
        botao = self._resposta_curta(texto)
        if botao:
            return self._apertar(botao, texto)
        r = self.decidir(texto)  # se o modelo falhar, nada na conversa muda
        self.conversa.append({"quem": "cliente", "texto": texto})
        self.opcoes = {}
        nome = r["ferramenta"]
        passou = r["confianca"] >= self.minimo
        self.decisao = {"pedido": texto, "escolha": nome, "ms": r["ms"], "opcoes": [
            {"nome": NOMES[k], "valor": v, "escolhida": k == nome} for k, v in r["probs"].items()]}
        if nome == "nenhuma":
            self._veredito("Não agiu", "Nenhuma ação da loja serve para esse pedido.")
            return self._diz("Aqui eu cuido de entrega, troca, boleto e cancelamento. Para outro assunto, fale com um atendente.",
                             [("Falar com atendente", "acao", "falar_com_atendente", None)])
        if not passou:
            self._veredito("Perguntou antes", f"A confiança ficou abaixo de {self.minimo:.0%}, então o programa pergunta.")
            outra = [k for k, v in r["probs"].items() if k not in (nome, "nenhuma") and v >= OUTRA_MINIMA][:1]
            if outra:
                return self._diz("Qual destas você quer?", [*((NOMES[k], "acao", k, None) for k in [nome, *outra]),
                                                          ("Nenhuma delas", "nao", None, None)])
            return self._diz(PERGUNTA[nome], [("Sim", "acao", nome, None), ("Não é isso", "nao", None, None)])
        self._veredito("Agiu sozinho", f"A confiança chegou a {self.minimo:.0%}, então o programa faz direto.")
        self._seguir(nome, self._citado(texto))

    def apertar(self, ident: str) -> None:
        if ident not in self.opcoes:
            raise ValueError("Essa opção não vale mais.")
        self._apertar(ident, self.opcoes[ident][0])

    # ------------------------------------------------------------ passos
    def _apertar(self, ident: str, texto: str) -> None:
        _, tipo, acao, numero = self.opcoes[ident]
        self.opcoes = {}
        self.conversa.append({"quem": "cliente", "texto": texto})
        if tipo == "nao":
            return self._diz("Tudo bem, não mexi em nada. Me conta de outro jeito ou fale com um atendente.",
                             [("Falar com atendente", "acao", "falar_com_atendente", None)])
        self._seguir(acao, numero, confirmado=tipo == "confirmar")

    def _resposta_curta(self, texto: str) -> str | None:
        """"sim", "não" ou o número do pedido, quando há uma pergunta aberta. Isso não precisa do modelo."""
        ids = list(self.opcoes)
        sim_nao = next((k for k in ids if self.opcoes[k][1] == "nao"), None)
        if sim_nao and NAO.fullmatch(texto):
            return sim_nao
        # com duas ações possíveis, "sim" não diz qual delas
        if ids and SIM.fullmatch(texto) and len([k for k in ids if k != sim_nao]) == 1:
            return ids[0]
        return next((k for k in ids if self.opcoes[k][3] and texto.strip(" .!") == self.opcoes[k][3]), None)

    def _citado(self, texto: str) -> str | None:
        return next((p["numero"] for p in self.pedidos if re.search(rf"\b{p['numero']}\b", texto)), None)

    def _pedido(self, numero: str) -> dict:
        return next(p for p in self.pedidos if p["numero"] == numero)

    def _seguir(self, acao: str, numero: str | None, confirmado: bool = False) -> None:
        if acao == "falar_com_atendente":
            return self._diz("Certo, vou passar a conversa para uma pessoa da equipe.")
        atendente = [("Falar com atendente", "acao", "falar_com_atendente", None)]
        servem = [p for p in self.pedidos if p["situacao"] in VALE[acao]]
        if numero and self._pedido(numero) not in servem:
            p = self._pedido(numero)
            if acao == "rastrear_pedido":
                return self._diz(f"O pedido {numero} está assim: {p['situacao']}, {p['detalhe']}.")
            return self._diz(f"Não dá para fazer isso com o pedido {numero}, porque a situação dele é: {p['situacao']}.", atendente)
        if not servem:
            return self._diz(SEM_PEDIDO[acao], atendente)
        if not numero and len(servem) > 1:
            return self._diz(QUAL[acao], [(f"{p['numero']}, {p['produto']}", "acao", acao, p["numero"]) for p in servem]
                             + [("Nenhum deles", "nao", None, None)])
        p = self._pedido(numero) if numero else servem[0]
        n, produto = p["numero"], p["produto"]
        if acao == "cancelar_pedido" and not confirmado:
            if self.decisao and self.decisao["veredito"] == "Agiu sozinho":
                self._veredito("Pediu confirmação", "Cancelar não tem volta, então o programa sempre confirma.")
            return self._diz(f"Vou cancelar o pedido {n} ({produto}). Isso não tem volta. Confirma?",
                             [("Cancelar o pedido", "confirmar", acao, n), ("Não cancelar", "nao", None, None)])
        if acao == "rastrear_pedido":
            return self._diz(f"Seu pedido {n} ({produto}) {p['detalhe']}.")
        if acao == "segunda_via_boleto":
            return self._diz(f"Enviei de novo o boleto do pedido {n} ({produto}). O valor é R$ {reais(p['valor'])}, e {p['detalhe']}.")
        if acao == "trocar_ou_devolver":
            p.update(situacao="troca aberta", detalhe="a etiqueta de envio foi para o seu e-mail")
            return self._diz(f"Abri a troca do pedido {n} ({produto}). A etiqueta de envio foi para o seu e-mail.")
        p.update(situacao="cancelado", detalhe="foi cancelado a seu pedido")
        self._diz(f"Pronto, o pedido {n} foi cancelado.")

    def _veredito(self, titulo: str, motivo: str) -> None:
        self.decisao.update(veredito=titulo, motivo=motivo)

    def _diz(self, texto: str, botoes: list[tuple] = ()) -> None:
        self.conversa.append({"quem": "loja", "texto": texto})
        for b in botoes:
            self._n += 1
            self.opcoes[f"b{self._n}"] = b


def reais(v: float) -> str:
    return f"{v:.2f}".replace(".", ",")


class Modelo:
    """Carrega em segundo plano, para a página abrir na hora."""

    def __init__(self, criar):
        self.d, self.erro = None, None
        self._criar = criar
        self._fio = threading.Thread(target=self._carregar, daemon=True)
        self._fio.start()

    def _carregar(self):
        try:
            self.d = self._criar()
        except (Exception, SystemExit) as e:  # noqa: BLE001  o motivo vai para a tela
            self.erro = str(e) or type(e).__name__

    @property
    def situacao(self) -> str:
        return "erro" if self.erro else "pronto" if self.d else "carregando"

    def decidir(self, texto: str) -> dict:
        if not self.d:
            raise RuntimeError("O modelo ainda não está pronto.")
        return self.d.decidir(texto, FERRAMENTAS)

    def fechar(self):
        self._fio.join(timeout=180)  # se fechar no meio da carga, espera para não deixar o modelo aberto na memória
        if self.d:
            self.d.b.close()


def criar_app(at: Atendimento, modelo, porta: int) -> ThreadingHTTPServer:
    class App(BaseHTTPRequestHandler):
        def _manda(self, codigo: int, corpo: bytes, tipo: str = "application/json; charset=utf-8") -> None:
            self.send_response(codigo)
            for k, v in (("Content-Type", tipo), ("Content-Length", str(len(corpo))), ("Cache-Control", "no-store"),
                         ("X-Content-Type-Options", "nosniff")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(corpo)

        def _json(self, codigo: int, **extra) -> None:
            self._manda(codigo, json.dumps({**at.estado(), "modelo": modelo.situacao, **extra}, ensure_ascii=False).encode())

        def _daqui(self) -> bool:
            """Só aceita a própria página: outro site aberto no navegador não mexe na demonstração."""
            p = self.server.server_address[1]
            return self.headers.get("Host") in (f"127.0.0.1:{p}", f"localhost:{p}")

        def do_GET(self):
            if not self._daqui():
                return self._manda(403, b"{}")
            if self.path == "/":
                return self._manda(200, (AQUI / "index.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/estado":
                with at.trava:
                    return self._json(200)
            self._manda(404, b"{}")

        def do_POST(self):
            if not self._daqui() or self.headers.get("Content-Type") != "application/json":
                return self._manda(403, b"{}")
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 <= n <= 10_000:
                    return self._manda(413, b"{}")
                dados = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(dados, dict):
                    raise ValueError
            except ValueError:
                return self._manda(400, b"{}")
            with at.trava:
                try:
                    if self.path == "/api/mensagem":
                        at.mensagem(str(dados.get("texto") or ""))
                    elif self.path == "/api/opcao":
                        at.apertar(str(dados.get("id") or ""))
                    elif self.path == "/api/recomecar":
                        at.recomecar()
                    else:
                        return self._manda(404, b"{}")
                except ValueError as e:
                    return self._json(400, erro=str(e))
                except (OSError, RuntimeError) as e:
                    print("modelo falhou:", e, file=sys.stderr)
                    return self._json(503, erro="O modelo não respondeu. Se continuar assim, feche a demonstração e abra de novo.")
                self._json(200)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", porta), App)


def main(argv=None):
    p = argparse.ArgumentParser(description="Demonstração: atendimento de uma loja inventada com o Lumi decision")
    p.add_argument("--modelo", default=os.environ.get("LUMI_GGUF"))
    p.add_argument("--servidor", default=os.environ.get("LUMI_LLAMA_SERVER"), help="caminho do llama-server")
    p.add_argument("--url", help="usa um llama-server já aberto")
    p.add_argument("--porta", type=int, default=8020)
    p.add_argument("--minimo", type=float, default=MINIMO, help="confiança mínima para agir sozinho")
    a = p.parse_args(argv)
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # fechar o terminal também fecha o modelo
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    modelo = Modelo(lambda: Decisor(a.modelo, a.servidor, a.url, a.minimo))
    app = criar_app(Atendimento(modelo.decidir, a.minimo), modelo, a.porta)
    print(f"Abra http://127.0.0.1:{a.porta}   (Ctrl+C fecha)", flush=True)
    try:
        app.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.server_close()
        modelo.fechar()


if __name__ == "__main__":
    main()
