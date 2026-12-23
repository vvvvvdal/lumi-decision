"""H26: os pedidos gerados viram casos de treino sem vazar os testes e com os dois braços comparáveis."""
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from lumi_decision import data
from lumi_decision.harness import NENHUMA, PERGUNTA_BFCL, agentes_pt_cases, pedidos_pt_cases

RAIZ = Path(__file__).resolve().parents[1]


def gerar(base, n_cat=12):
    cat, conf = [], []
    for c in range(n_cat):
        ops = [f"op_{c}_{i}" for i in range(8)]
        if c == 0:
            ops[0] = "criar_evento"  # nome de um teste: não pode entrar em menu nenhum
        cat.append({"id": f"c{c}", "assunto": f"a{c}", "tipo": "ferramentas",
                    "opcoes": [{"nome": o, "descricao": f"Faz a coisa número {i} do assunto {c}."} for i, o in enumerate(ops)]})

        def r(i, fam, opcao, intencao, certa, ok=True, sem=None, pedido=None):
            conf.append({"id": i, "cat": f"c{c}", "opcao": opcao, "fam": fam, "intencao": intencao, "certa": certa,
                         "sem": sem, "ok": ok, "pedido": pedido or f"pedido {i}", "respostas": [[certa, 0.9, 1.0]] * 2})
        for o in ops:
            for j in range(3):
                it = f"c{c}:{o}:{j}"
                for fam in ("direto", "indireto"):
                    for k in (0, 1):
                        r(f"{it}:{fam}:{k}", fam, o, it, o, ok=not (j == 2 and fam == "indireto") and not (j == 1 and fam == "indireto" and k == 0))
                    r(f"{it}:sem_{fam}:0", f"sem_{fam}", o, it, "nenhuma", sem=o)
        for fam, n in (("perto", 8), ("conversa", 3)):
            for i in range(n):
                x = f"c{c}:nenhuma:{fam}:{i}"
                r(x, fam, None, x, "nenhuma")
    conf[0]["pedido"] = "Mostra meus compromissos de segunda"  # pedido de um teste
    # em c1 o 1º indireto da intenção 0 é só comentário: entra o 2º
    prec = [{"id": x["id"], "precisa": 0.1 if x["id"].startswith("c1:") and x["id"].endswith(":0:indireto:0") else 0.9}
            for x in conf if x["fam"] == "indireto" and x["ok"]]
    extra = [{**x, "id": x["id"].replace(":indireto:", ":sem_indireto:"), "fam": "sem_indireto", "certa": "nenhuma", "sem": x["opcao"]}
             for x in conf if x["fam"] == "indireto" and x["ok"]]
    for nome, v in (("catalogo", cat), ("conferidos", conf), ("precisa", prec), ("sem_extra", extra)):
        (base / f"{nome}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in v), encoding="utf-8")


@pytest.fixture
def bracos(tmp_path):
    gerar(tmp_path)
    testes = [*pedidos_pt_cases(), *agentes_pt_cases()]
    prot = [c.state for c in testes] + [d for c in testes for n, d in c.options if n != "nenhuma"]
    nomes = {data._chave_funcao(n) for c in testes for n, _ in c.options if n != "nenhuma"}
    return {b: data.pedidos_gerados_cases({}, b, base=tmp_path, protegidos=(prot, nomes)) for b in ("ind", "dir", "ind2")}


def test_bracos_do_mesmo_tamanho_e_com_as_mesmas_intencoes(bracos):
    ind, dir_ = bracos["ind"], bracos["dir"]
    assert len(ind) == len(dir_) > 0
    assert Counter(c.family for c in ind)["pt_indireto"] == Counter(c.family for c in dir_)["pt_direto2"]
    direto = lambda cs: {(c.id, c.state, tuple(c.options), c.gold) for c in cs if c.family == "pt_direto"}
    assert direto(ind) == direto(dir_)
    assert not any("indireto" in c.meta["tipo"] for c in dir_) and any(c.meta["tipo"] == "sem_indireto" for c in ind)


def test_comentario_sem_necessidade_fica_de_fora(bracos):
    ids = {c.id for c in bracos["ind"] if c.family == "pt_indireto" and c.id.startswith("h26:c1:")}
    assert any(i.endswith(":0:indireto:1") for i in ids) and not any(i.endswith(":0:indireto:0") for i in ids)


def test_formato_menu_e_pares(bracos):
    for b, cs in bracos.items():
        assert len({c.id for c in cs}) == len(cs) and data.training_cases(cs) == cs
        pares = defaultdict(list)
        for c in cs:
            ids = [i for i, _ in c.options]
            assert c.question == PERGUNTA_BFCL and c.options[-1] == NENHUMA and c.gold in ids and 5 <= len(ids) <= 8
            assert (c.gold == "nenhuma") == (c.family == "pt_nenhuma")
            if c.family != "pt_nenhuma":
                pares[c.group_id].append(c)
        assert all(len(v) == 2 and set(v[0].options) == set(v[1].options) and v[0].gold == v[1].gold for v in pares.values())
        assert abs(sum(c.gold == "nenhuma" for c in cs) / len(cs) - (data.H26_NENHUMA2 if b == "ind2" else data.H26_NENHUMA)) < 0.02


def test_ind2_tem_o_mesmo_pedido_com_e_sem_a_certa(bracos):
    util = lambda b: {(c.id, tuple(c.options)) for c in bracos[b] if c.family != "pt_nenhuma"}
    assert util("ind") == util("ind2")
    com = {c.group_id: c for c in bracos["ind2"] if c.family == "pt_indireto"}
    sem = [c for c in bracos["ind2"] if c.meta["tipo"] == "sem_indireto"]
    assert len(sem) > 5
    for c in sem:
        assert c.state == com[c.group_id].state and com[c.group_id].gold not in [i for i, _ in c.options]


def test_nada_dos_testes_entra(bracos):
    for cs in bracos.values():
        assert not any("Mostra meus compromissos" in c.state for c in cs)
        assert not any(i == "criar_evento" for c in cs for i, _ in c.options)


def test_assuntos_do_gerador_fora_dos_testes():
    spec = importlib.util.spec_from_file_location("gerar", RAIZ / "scripts" / "gerar_pedidos_pt.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    temas = g.lista(g.ASSUNTOS) + g.lista(g.AGENTES)
    assert len(set(temas)) == len(temas) > 100
    proibidos = ("agenda", "casa inteligente", "loja online", "banco", "programação", "software", "clínica", "faculdade",
                 "viagem", "escritório de advocacia", "atendimento", "vídeo", "artigos")
    assert not [t for t in temas if any(p in t for p in proibidos)]
