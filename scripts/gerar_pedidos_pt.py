"""H26: pedidos diretos e indiretos em português, escritos e conferidos por um modelo professor.

Três etapas, cada uma num JSONL em `--out` (se cair no meio, o mesmo comando continua de onde parou):
1. catalogo.jsonl   um menu de 8 opções (ferramentas ou agentes) por assunto;
2. pedidos.jsonl    3 intenções por opção, cada uma dita de 2 jeitos diretos e 2 indiretos; e, por assunto, pedidos que
                    nenhuma opção resolve e conversas;
3. conferidos.jsonl o professor responde pela letra, sem ver o gabarito, com o menu nas 2 ordens. `ok` = acertou nas duas.
                    O mesmo pedido sem a certa no menu também é conferido (gabarito "nenhuma").

O treino usa só os `ok` (`data.pedidos_gerados_cases`). Os assuntos dos testes (configs/pedidos_pt.json e agentes_pt.json)
não estão nas listas abaixo, e o professor nunca vê os testes.

Uso: python scripts/gerar_pedidos_pt.py --out data/h26 [--assuntos 3 para a sanidade] [--parte 0/2]
"""

import argparse
import hashlib
import json
import random
import re
import time
import unicodedata
from pathlib import Path

MODELO, REVISAO = "Qwen/Qwen3.6-27B", "1cda14dd71a3f47115850eb790f416f165da1cb5"
SAL = "h26-v2"
NENHUMA = ("nenhuma", "Nenhuma: nenhuma das opções serve para este pedido.")

ASSUNTOS = """academia de ginástica; aplicativo de receitas; controle de dieta; aplicativo de corrida; cinema; teatro e shows; museu; estádio de futebol; clube esportivo; aluguel de bicicletas; aplicativo de táxi; ônibus urbano;
metrô; estacionamento; oficina mecânica; posto de gasolina; seguro de carro; multas e carteira de motorista; lava-jato;
pet shop; adoção de animais; aquário doméstico; jardinagem; horta comunitária; fazenda de gado leiteiro;
plantação de soja; apicultura; pesca esportiva; previsão de safra; máquinas agrícolas; restaurante; delivery de comida;
padaria; cafeteria; adega de vinhos; supermercado; feira livre; açougue; farmácia; vacinação; doação de sangue; academia de dança; escola infantil;
escola de idiomas; cursinho pré-vestibular; aulas de música; autoescola; condomínio residencial; portaria de prédio;
imobiliária; reforma de casa; mudança residencial; conta de luz; conta de água; coleta de lixo e reciclagem; prefeitura;
cartório; imposto de renda; previdência e aposentadoria; seguro-desemprego; vagas de emprego; currículo profissional;
freelancer autônomo; costureira; lavanderia; salão de beleza; barbearia; estúdio de tatuagem; spa;
casamento; festa infantil; igreja; ONG de voluntários; vaquinha solidária; condução de obras; loja de material de construção;
serralheria; gráfica rápida; transportadora; depósito e estoque de fábrica; linha de produção; manutenção de
elevadores; energia solar; astronomia amadora; trilhas e montanhismo; camping; surfe; xadrez online;
videogame; RPG de mesa; coleção de discos; leitor de livros digitais; diário pessoal; controle de hábitos; meditação;
controle do sono; finanças de casal; lista de compras; genealogia da família; álbum de fotos da família; leilão de antiguidades; investimento em ações; criptomoedas; corpo de bombeiros; defesa civil;
delegacia online; achados e perdidos; rádio comunitária; jornal de bairro; podcast de história; fotografia de natureza""".replace("\n", " ")

AGENTES = """agentes de um restaurante grande; agentes de um hospital; agentes de uma fazenda; agentes de uma fábrica de móveis;
agentes de uma construtora; agentes de um hotel fazenda; agentes de um escritório de contabilidade; agentes de um time de
futebol; agentes de uma prefeitura; agentes de um supermercado; agentes de uma redação de jornal; agentes de uma escola de
ensino médio; agentes de uma transportadora; agentes de uma ONG ambiental; agentes de uma editora de livros; agentes de uma
produtora de jogos; agentes de um laboratório químico; agentes de uma seguradora; agentes de um museu; agentes de uma loja de
móveis; agentes de um zoológico; agentes de uma rádio; agentes de uma escola de samba; agentes de uma cooperativa agrícola;
agentes de uma empresa de eventos; agentes de um aeroporto; agentes de um clube de leitura; agentes de uma imobiliária;
agentes de uma startup de energia; agentes de um canil; modelos de IA de um hospital, cada um especialista numa tarefa;
modelos de IA de uma fazenda, cada um especialista numa tarefa; modelos de IA de uma fábrica, cada um especialista numa tarefa;
modelos de IA de uma seguradora, cada um especialista numa tarefa; modelos de IA de um tribunal, cada um especialista numa
tarefa; modelos de IA de uma rede de lojas, cada um especialista numa tarefa""".replace("\n", " ")

JEITOS = [("conta o que aconteceu", "A cadela comeu o meu sapato e agora tá vomitando"),
          ("reclama de um problema", "Faz três dias que ninguém passa pra tirar o lixo daqui"),
          ("faz uma pergunta que só dá pra responder depois da ação", "Será que ainda tem lugar pra quatro no sábado?"),
          ("diz uma vontade ou uma preocupação", "Tô com medo de o bolo não chegar a tempo da festa"),
          ("comenta um plano", "Domingo vou levar as crianças e elas nunca viram um dinossauro"),
          ("escreve pouco, com pressa", "pneu furado, tô parado na BR"),
          ("conta o que outra pessoa disse", "Minha vó falou que o cano da pia tá pingando de novo")]

SISTEMA = "Você escreve dados em português do Brasil. Responda só com JSON válido, sem comentários."

P_CATALOGO = """Assunto: {assunto}.
Crie 8 {tipo} que um assistente deste assunto poderia usar. Cada uma faz uma coisa claramente diferente das outras: nenhum
pedido pode servir para duas. O nome é curto, em snake_case. A descrição é uma frase simples de 6 a 14 palavras, em português
correto, com acentos e cedilha.
{extra}
Exemplo de opção de outro assunto: {exemplo}
JSON: {{"opcoes": [{{"nome": "...", "descricao": "..."}}, ...]}}"""

P_PEDIDOS = """Um assistente tem este menu ({assunto}):
{menu}

Escreva mensagens de usuários que só a opção "{nome}" resolve. São 3 intenções diferentes entre si, com detalhes concretos e
variados (nomes, dias, lugares, valores). Para cada intenção:
- "direto": 2 jeitos de pedir a ação. Não copie o nome da opção: fale como gente.
- "indireto": 4 jeitos em que a pessoa NÃO pede nada. Ela só conta a situação ou pergunta outra coisa, e quem lê deduz o que ela
  precisa. Um de cada tipo:
{jeitos}
Regras do indireto:
- de 5 a 16 palavras, português falado do Brasil, como numa mensagem de celular;
- proibido pedir: nada de "preciso que", "quero que", "pode", "consegue", "me manda", "traz", "faz", "verifica";
- proibido dizer a ação ou usar as palavras do nome e da descrição da opção;
- tem que ficar claro o que resolve, e nenhuma outra opção do menu pode servir.
Exemplo (opção fazer_reserva de uma pousada):
 direto: "Reserva um quarto pra sexta"
 indireto bom: "Chego sexta à noite na cidade e ainda não tenho onde dormir"
 indireto ruim: "Preciso que você reserve um quarto pra mim na sexta" (isso é pedir)
JSON: {{"intencoes": [{{"direto": ["...", "..."], "indireto": ["...", "...", "...", "..."]}}, ...]}}"""

P_NENHUMA = """Um assistente tem este menu ({assunto}):
{menu}

Escreva mensagens que NENHUMA opção do menu resolve:
- "perto": 8 pedidos do mesmo assunto, ou bem próximo, de coisas que o menu não faz. São 8 ações DIFERENTES entre si, sem repetir
  o tema. Os 4 primeiros pedem a ação; nos 4 últimos a pessoa só conta a situação, sem pedir nada. Confira opção por opção: se
  alguma ajudar, troque o pedido.
- "conversa": 3 mensagens sem ação nenhuma: agradecimento, comentário ou pergunta de conhecimento geral.
Cada uma com 3 a 16 palavras, português falado do Brasil, como numa mensagem de celular.
JSON: {{"perto": ["...", ...], "conversa": ["...", ...]}}"""

P_CONFERIR = """Mensagem do usuário: {pedido}

Qual opção o assistente deve usar para atender a pessoa? A mensagem pode ser indireta: pense no que ela precisa.
Se nenhuma opção resolver, escolha "Nenhuma".

{opcoes}

Responda só com a letra."""


P_INDIRETO = """Mensagem de um usuário para um assistente: {pedido}

A) A pessoa pede uma ação ou uma informação ao assistente, com todas as letras.
B) A pessoa só conta uma situação, reclama, comenta ou pergunta outra coisa; o que ela precisa fica implícito.

Responda só com a letra."""

P_PRECISA = """Mensagem de um cliente para um assistente: {pedido}

O assistente pensou em usar esta função: {desc}

{a}
{b}

Responda só com a letra."""
PRECISA = ("A pessoa tem um problema ou uma necessidade agora, e usar essa função é o que resolve.",
           "A pessoa só fez um comentário, ou não dá para saber se ela quer isso.")

# Pedido disfarçado de situação, e texto que não é português
PEDE = re.compile(r"\b(preciso (que|de um|de uma|ver|saber|confirmar|fazer|marcar)|quero (que|ver|saber|fazer|um|uma)|queria (que|ver|saber|um|uma)|"
                  r"gostaria|pode(ria)?|consegue|dá pra|me (manda|mostra|ajuda|diz|passa|dá|avisa)|por favor|verifi(ca|que)|"
                  r"traga|traz|mande|faça)\b", re.I)
OUTRA_LINGUA = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def palavras(t):
    """Começo (5 letras) das palavras com 4 letras ou mais, sem acento: "consultar_agenda" e "consulta a agenda" batem."""
    return {w[:5] for w in re.findall(r"[a-z]{4,}", sem_acento(t.lower()).replace("_", " "))}


def indireto_ok(pedido, nome):
    """Não pede, tem tamanho de mensagem e não repete mais de uma palavra do nome da opção."""
    return (not PEDE.search(pedido) and 3 <= len(pedido.split()) <= 22 and not OUTRA_LINGUA.search(pedido)
            and len(palavras(pedido) & palavras(nome)) <= 1)


def lista(texto):
    return [re.sub(r"\s+", " ", x).strip() for x in texto.split(";") if x.strip()]


def h(*x):
    return hashlib.sha256(":".join(map(str, (SAL, *x))).encode()).hexdigest()


def ler(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def desc(o):
    return f"{o['nome']}: {o['descricao']}"


def extrair_json(t):
    m = re.search(r"\{.*\}", t, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def textos_ok(v, n):
    return isinstance(v, list) and len(v) >= n and all(isinstance(x, str) and 3 <= len(x.strip()) <= 300 for x in v[:n])


def sem_acento(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def catalogo_ok(j, bruto="", tipo="ferramentas"):
    """As 8 opções limpas, ou None (e imprime o motivo)."""
    ops = (j or {}).get("opcoes")
    if not isinstance(ops, list) or len(ops) < 8 or not all(isinstance(o, dict) for o in ops[:8]):
        return print("  catálogo ruim: JSON |", bruto[-160:].replace("\n", " "), flush=True)
    ops = [{"nome": re.sub(r"[^a-z0-9]+", "_", sem_acento(str(o.get("nome", ""))).lower()).strip("_"),
            "descricao": re.sub(r"\s+", " ", str(o.get("descricao", ""))).strip()} for o in ops[:8]]
    motivo = ("nomes repetidos" if len({o["nome"] for o in ops}) < 8 else
              "nome" if not all(re.fullmatch(r"[a-z][a-z0-9_]{2,50}", o["nome"]) and o["nome"] != "nenhuma" for o in ops) else
              "descrição" if not all(15 <= len(o["descricao"]) <= 200 for o in ops) else
              "outra língua" if any(OUTRA_LINGUA.search(o["descricao"]) for o in ops) else
              "agente com nome de ação" if tipo == "agentes" and sum(
                  bool(re.match(r"[a-z]+[aei]r(_|$)", o["nome"])) for o in ops) > 0 else
              "sem acentos" if sum(not o["descricao"].isascii() for o in ops) < 2 else None)
    return print(f"  catálogo ruim: {motivo} |", ops[:3], flush=True) if motivo else ops


class Professor:
    def __init__(self, lote):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.lote = torch, lote
        self.tok = AutoTokenizer.from_pretrained(MODELO, revision=REVISAO)
        self.tok.padding_side = "left"
        self.m = AutoModelForCausalLM.from_pretrained(MODELO, revision=REVISAO, dtype=torch.bfloat16,
                                                      device_map="cuda").eval()

    def _entrada(self, prompts, sistema):
        ms = [([{"role": "system", "content": sistema}] if sistema else []) + [{"role": "user", "content": p}]
              for p in prompts]
        ts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in ms]
        return self.tok(ts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

    def escrever(self, prompts, maximo, semente):
        self.torch.manual_seed(semente)
        e = self._entrada(prompts, SISTEMA)
        with self.torch.inference_mode():
            o = self.m.generate(**e, max_new_tokens=maximo, do_sample=True, temperature=0.8, top_p=0.95,
                                pad_token_id=self.tok.pad_token_id)
        return self.tok.batch_decode(o[:, e["input_ids"].shape[1]:], skip_special_tokens=True)

    def letras(self, prompts, ns, lote=64):
        return [x for i in range(0, len(prompts), lote) for x in self._letras(prompts[i:i + lote], ns[i:i + lote])]

    def _letras(self, prompts, ns):
        """Índice da letra mais provável entre as `n` primeiras, a probabilidade dela e a massa nas letras."""
        ids = [self.tok.encode(c, add_special_tokens=False) for c in "ABCDEFGHI"]
        assert all(len(i) == 1 for i in ids)
        ids = [i[0] for i in ids]
        e = self._entrada(prompts, None)
        with self.torch.inference_mode():
            lp = self.m(**e, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)[:, ids].exp().tolist()
        out = []
        for v, n in zip(lp, ns, strict=True):
            i = max(range(n), key=v.__getitem__)
            out.append((i, v[i] / max(sum(v[:n]), 1e-9), sum(v[:n])))
        return out


def etapa(nome, tarefas, saida, lote, fazer, tentativas=3):
    """Roda `fazer(tarefas, tentativa)` -> [registro ou None] em lotes; grava os bons e repete os ruins."""
    feitos, t0 = {r["id"] for r in ler(saida)}, time.time()
    falta = [t for t in tarefas if t["id"] not in feitos]
    with saida.open("a", encoding="utf-8") as f:
        for k in range(tentativas):
            ruins = []
            for i in range(0, len(falta), lote):
                parte = falta[i:i + lote]
                for t, r in zip(parte, fazer(parte, k), strict=True):
                    if r is None:
                        ruins.append(t)
                    else:
                        f.write(json.dumps({"id": t["id"], **r}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{nome}] tentativa {k + 1}: {min(i + lote, len(falta))}/{len(falta)}, {len(ruins)} ruins, "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
            falta = ruins
            if not falta:
                break
    print(f"[{nome}] {len(falta)} sem resposta válida depois de {tentativas} tentativas", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/h26")
    p.add_argument("--assuntos", type=int, default=0, help="só os N primeiros assuntos (sanidade); 0 = todos")
    p.add_argument("--parte", default="0/1", help="i/n: só os assuntos da parte i (para dividir entre GPUs)")
    p.add_argument("--lote", type=int, default=32)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    temas = [("ferramentas", x) for x in lista(ASSUNTOS)] + [("agentes", x) for x in lista(AGENTES)]
    assert len({x for _, x in temas}) == len(temas)
    temas.sort(key=lambda x: h("tema", x[1]))
    temas = temas[:a.assuntos] if a.assuntos else temas
    i, n = map(int, a.parte.split("/"))
    temas = temas[i::n]
    prof = Professor(a.lote)
    print(f"{len(temas)} assuntos; professor {MODELO}@{REVISAO[:8]}", flush=True)

    def catalogo(ts, k):
        ps = [P_CATALOGO.format(
            assunto=t["assunto"], tipo="agentes ou modelos especializados" if t["tipo"] == "agentes" else "ferramentas",
            extra=("Cada opção é um agente ou um modelo de IA para quem se passa a tarefa inteira. O nome diz quem ele é, não a ação: "
                   "começa com agente_, modelo_ ou uma profissão, nunca com verbo." if t["tipo"] == "agentes" else
                   "Misture ferramentas que consultam e que fazem alguma coisa."),
            exemplo=('{"nome": "agente_reservas", "descricao": "Cuida das reservas de quartos da pousada, das datas e das mudanças."}'
                     if t["tipo"] == "agentes" else
                     '{"nome": "reservar_quarto", "descricao": "Reserva um quarto da pousada, com café da manhã incluído."}')) for t in ts]
        return [{"assunto": t["assunto"], "tipo": t["tipo"], "opcoes": o} if (o := catalogo_ok(extrair_json(r), r, t["tipo"])) else None
                for t, r in zip(ts, prof.escrever(ps, 700, 10 + k), strict=True)]

    etapa("catalogo", [{"id": f"c{h(x)[:10]}", "assunto": x, "tipo": t} for t, x in temas], out / "catalogo.jsonl",
          a.lote, catalogo, tentativas=6)
    cat = {c["id"]: c for c in ler(out / "catalogo.jsonl")}

    def pedidos(ts, k):
        ps = []
        for t in ts:
            c = cat[t["cat"]]
            menu = "\n".join("- " + desc(o) for o in c["opcoes"])
            if t["opcao"] is None:
                ps.append(P_NENHUMA.format(assunto=c["assunto"], menu=menu))
            else:
                js = random.Random(h(t["id"])).sample(JEITOS, 4)
                ps.append(P_PEDIDOS.format(assunto=c["assunto"], menu=menu, nome=t["opcao"], jeitos="\n".join(
                    f'  {i}. a pessoa {j} (ex. de outro assunto: "{ex}")' for i, (j, ex) in enumerate(js, 1))))
        rs = []
        for t, r in zip(ts, prof.escrever(ps, 1000, 100 + k), strict=True):
            j = extrair_json(r) or {}
            base = {"cat": t["cat"], "opcao": t["opcao"]}
            if t["opcao"] is None:
                bom = textos_ok(j.get("perto"), 8) and textos_ok(j.get("conversa"), 3)
                rs.append({**base, "perto": j["perto"][:8], "conversa": j["conversa"][:3]} if bom else None)
            else:
                v = j.get("intencoes")
                bom = isinstance(v, list) and len(v) >= 3 and all(
                    isinstance(i, dict) and textos_ok(i.get("direto"), 2) and textos_ok(i.get("indireto"), 4) for i in v[:3])
                rs.append({**base, "intencoes": [{"direto": i["direto"][:2], "indireto": i["indireto"][:4]} for i in v[:3]]} if bom else None)
        return rs

    tarefas = [{"id": f"{c}:{o}", "cat": c, "opcao": o} for c in cat for o in [*(x["nome"] for x in cat[c]["opcoes"])]]
    tarefas += [{"id": f"{c}:nenhuma", "cat": c, "opcao": None} for c in cat]
    etapa("pedidos", tarefas, out / "pedidos.jsonl", a.lote, pedidos)

    conf = []
    for r in ler(out / "pedidos.jsonl"):
        if r["opcao"] is None:
            for fam in ("perto", "conversa"):
                conf += [{"id": f"{r['id']}:{fam}:{i}", "cat": r["cat"], "opcao": None, "fam": fam, "intencao": f"{r['id']}:{fam}:{i}",
                          "pedido": x.strip(), "certa": "nenhuma", "sem": None} for i, x in enumerate(r[fam])]
            continue
        for i, it in enumerate(r["intencoes"]):
            for fam in ("direto", "indireto"):
                for k, x in enumerate(it[fam]):
                    b = {"cat": r["cat"], "opcao": r["opcao"], "intencao": f"{r['id']}:{i}", "pedido": x.strip()}
                    conf.append({"id": f"{r['id']}:{i}:{fam}:{k}", "fam": fam, "certa": r["opcao"], "sem": None, **b})
                    if k == 0 and int(h("sem", r["id"], i)[:8], 16) / 16**8 < 0.3:  # o mesmo pedido sem a certa no menu
                        conf.append({"id": f"{r['id']}:{i}:sem_{fam}:{k}", "fam": f"sem_{fam}", "certa": "nenhuma",
                                     "sem": r["opcao"], **b})

    def conferir(ts, k):
        ps, ns, menus = [], [], []
        for t in ts:
            ops = sorted((o for o in cat[t["cat"]]["opcoes"] if o["nome"] != t["sem"]), key=lambda o: h(t["id"], o["nome"]))
            m = [(o["nome"], desc(o)) for o in ops] + [NENHUMA]
            for menu in (m, m[::-1]):
                menus.append([n for n, _ in menu])
                ns.append(len(menu))
                ps.append(P_CONFERIR.format(pedido=t["pedido"], opcoes="\n".join(
                    f"{'ABCDEFGHI'[i]}. {d}" for i, (_, d) in enumerate(menu))))
        v = prof.letras(ps, ns)
        # Nos indiretos (e nos 4 últimos "perto"), o professor também diz se a pessoa está pedindo a ação ou só contando.
        ind = [("indireto" in t["fam"]) or (t["fam"] == "perto" and int(t["id"].rsplit(":", 1)[1]) >= 4) for t in ts]
        q = iter(prof.letras([P_INDIRETO.format(pedido=t["pedido"]) for t, e in zip(ts, ind, strict=True) if e],
                             [2] * sum(ind)) if any(ind) else [])
        implicito = [(next(q)[0] == 1 and indireto_ok(t["pedido"], t["opcao"] or "")) if e else None
                     for t, e in zip(ts, ind, strict=True)]
        rs = []
        for j, t in enumerate(ts):
            r = [(menus[2 * j + q][v[2 * j + q][0]], round(v[2 * j + q][1], 4), round(v[2 * j + q][2], 4)) for q in (0, 1)]
            rs.append({**{c: t[c] for c in ("cat", "opcao", "fam", "intencao", "pedido", "certa", "sem")},
                       "respostas": r, "implicito": implicito[j],
                       "ok": all(x[0] == t["certa"] for x in r) and implicito[j] is not False
                       and not OUTRA_LINGUA.search(t["pedido"])})
        return rs

    etapa("conferir", conf, out / "conferidos.jsonl", 2 * a.lote, conferir, tentativas=1)
    # Nos indiretos que passaram: a pessoa precisa mesmo disso? Média da probabilidade do "sim" nas 2 ordens das respostas.
    funcoes = {(c["id"], o["nome"]): desc(o) for c in cat.values() for o in c["opcoes"]}

    def precisa(ts, k):
        ps = [P_PRECISA.format(pedido=t["pedido"], desc=funcoes[t["cat"], t["certa"]], a="A) " + PRECISA[q], b="B) " + PRECISA[1 - q])
              for t in ts for q in (0, 1)]
        v = [x[1] if x[0] == j % 2 else 1 - x[1] for j, x in enumerate(prof.letras(ps, [2] * len(ps)))]
        return [{"precisa": round((v[2 * j] + v[2 * j + 1]) / 2, 4)} for j in range(len(ts))]

    etapa("precisa", [r for r in ler(out / "conferidos.jsonl") if r["fam"] == "indireto" and r["ok"]],
          out / "precisa.jsonl", 4 * a.lote, precisa, tentativas=1)
    # 2ª tentativa (23/12): o indireto que vai para o treino, conferido de novo sem a certa no menu. Só fica se "nenhuma" vence.
    prec, primeiro = {r["id"]: r["precisa"] for r in ler(out / "precisa.jsonl")}, {}
    for r in ler(out / "conferidos.jsonl"):
        if r["fam"] == "indireto" and r["ok"] and min(prec.get(r["id"], 0), *(x[1] for x in r["respostas"])) >= 0.5:
            if r["id"] < primeiro.get(r["intencao"], {"id": "~"})["id"]:
                primeiro[r["intencao"]] = r
    etapa("sem_extra", [{**r, "id": r["id"].replace(":indireto:", ":sem_indireto:"), "fam": "sem_indireto", "certa": "nenhuma",
                         "sem": r["opcao"]} for r in primeiro.values()], out / "sem_extra.jsonl", 2 * a.lote, conferir, tentativas=1)
    v = ler(out / "sem_extra.jsonl")
    print(f"sem_extra: {len(v)} pedidos, ficam {sum(r['ok'] for r in v)}", flush=True)
    total = {}
    for r in ler(out / "conferidos.jsonl"):
        total.setdefault(r["fam"], []).append(r)
    for f, v in sorted(total.items()):
        print(f"{f:14s} {len(v):6d} pedidos, ficam {100 * sum(r['ok'] for r in v) / len(v):5.1f}%, "
              f"certa nas 2 ordens {100 * sum(all(x[0] == r['certa'] for x in r['respostas']) for r in v) / len(v):5.1f}%, "
              f"massa nas letras mín {min(x[2] for r in v for x in r['respostas']):.2f}")
    (out / "meta.json").write_text(json.dumps({"modelo": MODELO, "revisao": REVISAO, "sal": SAL, "assuntos": len(cat),
                                               "ok": {f: sum(r["ok"] for r in v) for f, v in total.items()},
                                               "total": {f: len(v) for f, v in total.items()}}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
