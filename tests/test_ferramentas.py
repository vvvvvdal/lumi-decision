"""H18: escolha de função de fora do BFCL (`data.ferramentas_cases`), com arquivos pequenos no formato do ToolACE e do
glaive-function-calling-v2 e um BFCL de mentira para a descontaminação."""

import json
from pathlib import Path

import pytest

from lumi_decision import data, lora
from lumi_decision.schema import Case

BFCL_PERGUNTA = "Can you book a flight for me from New York to London next friday please?"
BFCL_LONGA = ("I would like you to compute the orbital period of the satellite that sits exactly four hundred "
              "kilometers above the surface of the earth and report it in minutes")
BFCL_FUNCAO = {"name": "orbital_calc", "description": "Compute the orbital period of a satellite at a given altitude",
               "parameters": {}}


def _escrever(p: Path, linhas):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(x) + "\n" for x in linhas), encoding="utf-8")


def _f(nome, desc):
    return {"name": nome, "description": desc, "parameters": {"type": "object", "properties": {}}}


# Vocabulário inventado: cada função tem palavras só dela, para o TF-IDF não achar nenhuma parecida com outra.
GLAIVE_F = [_f(f"tool_g{i}x", f"Operate the glv{i}q item with zep{i}r mode") for i in range(30)]
TOOLACE_F = [_f(f"Tool T{i}", f"Retrieve the tlc{i}w record from the kor{i}m service") for i in range(60)]
GEMEA = _f("fetch_zorblat", "Fetch the zorblat quux frobnicator")
GEMEA_V2 = _f("fetch_zorblat_v2", "Fetch the zorblat quux frobnicator quickly")
SUJA = _f("orbital_period", BFCL_FUNCAO["description"])  # repete a descrição de uma função do BFCL


def _glaive(funcs, pedido, chamada=None, meio=None):
    sistema = ("SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -\n"
               + "\n\n".join(json.dumps(f, indent=4) for f in funcs) if funcs else
               "SYSTEM: You are a helpful assistant, with no access to external functions.")
    chat = f"USER: {pedido}\n\n\n"
    if meio:
        chat += f"ASSISTANT: {meio} <|endoftext|>\n\n\nUSER: yes, go ahead\n\n\n"
    if chamada:
        chat += (f"ASSISTANT: <functioncall> {{\"name\": \"{chamada}\", \"arguments\": '{{\"a\": 1}}'}} <|endoftext|>"
                 "\n\n\nFUNCTION RESPONSE: {\"ok\": true}\n\n\nASSISTANT: Done. <|endoftext|>\n\n\n")
    else:
        chat += "ASSISTANT: I'm sorry, I can't do that. <|endoftext|>\n\n\n"
    return {"system": sistema, "chat": chat}


def _toolace(funcs, pedido, chamada, meio=None):
    sistema = ("You are an expert in composing functions. You are given a question and a set of possible functions.\n"
               "Here is a list of functions in JSON format that you can invoke:\n" + json.dumps(funcs)
               + ". \nShould you decide to return the function call(s). \nPut it in the format of "
               "[func1(params_name=params_value, params_name2=params_value2...), func2(params)]\n\nNO other text MUST "
               "be included. \n")
    conv = [{"from": "user", "value": pedido}]
    if meio:
        conv += [{"from": "assistant", "value": meio}, {"from": "user", "value": "It is the first one."}]
    conv += [{"from": "assistant", "value": chamada}, {"from": "tool", "value": "[]"},
             {"from": "assistant", "value": "Here it is."}]
    return {"system": sistema, "conversations": conv}


@pytest.fixture(scope="module")
def bases(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("h18")
    glaive = [_glaive([GLAIVE_F[i % 30], GLAIVE_F[(i + 7) % 30]], f"Please handle request gq{i}n with care",
                      GLAIVE_F[i % 30]["name"]) for i in range(80)]
    glaive += [
        _glaive([], "Tell me a joke about cats"),                                     # 80: sem funções
        _glaive([GLAIVE_F[0]], "Book me a table for two", None),                      # 81: sem chamada
        _glaive([GLAIVE_F[1]], "Please handle request gq1n with care", GLAIVE_F[1]["name"]),  # 82: texto repetido
        _glaive([GLAIVE_F[2]], BFCL_PERGUNTA, GLAIVE_F[2]["name"]),                   # 83: pedido igual ao do BFCL
        _glaive([GLAIVE_F[3]], "Hello there. " + BFCL_LONGA + ", thanks a lot", GLAIVE_F[3]["name"]),  # 84: 13-grama
        _glaive([SUJA, GLAIVE_F[4]], "What is the period at 400 km for my cubesat?", "orbital_period"),  # 85: função suja
        _glaive([GLAIVE_F[5]], "Please run the glv5q thing", GLAIVE_F[5]["name"],
                meio="Sure, which mode do you want?"),                                # 86: esclarece antes de chamar
    ]
    glaive += [_glaive([GEMEA, GEMEA_V2], f"Fetch the zorblat now, attempt zb{i}k", "fetch_zorblat")
               for i in range(20)]                                                    # 87-106: gêmea no menu
    glaive += [_glaive([GLAIVE_F[i % 30]], f"Tell me something about topic nc{i}w please")
               for i in range(30)]                                                    # 107-136: sem chamada
    glaive += [_glaive([GLAIVE_F[(i + 11) % 30], GLAIVE_F[(i + 13) % 30]], f"I want to process item cl{i}v",
                       GLAIVE_F[(i + 11) % 30]["name"], meio="Which mode?") for i in range(10)]  # 137-146: esclarece
    glaive += [
        _glaive([GLAIVE_F[6]], BFCL_PERGUNTA),                                        # 147: sem chamada, texto do BFCL
        _glaive([GLAIVE_F[7]], "Please handle request gq5n with care"),               # 148: igual a um caso com chamada
        {"system": _glaive([GLAIVE_F[8]], "x")["system"],
         "chat": "USER: do the thing\n\n\nASSISTANT: <functioncall> quebrada <|endoftext|>\n\n\n"},  # 149: ilegível
        {"system": _glaive([GLAIVE_F[9]], "x")["system"],
         "chat": "USER: compute it for me please\n\n\nASSISTANT: Sure.\nAI to=tool_g9x: {\"a\": 1} Done.\n\n\n"},  # 150
        {"system": _glaive([GLAIVE_F[10]], "x")["system"],
         "chat": "USER: can you handle wp7k for me\n\n\nASSISTANT: calling tool_g10x(a=1) now\n\n\n"},  # 151
    ]
    toolace = [_toolace(TOOLACE_F[(3 * i) % 60: (3 * i) % 60 + 4] or TOOLACE_F[:4],
                        f"Could you get the tlc record number tq{i}z for me?",
                        f'[{TOOLACE_F[(3 * i) % 60]["name"]}(id="a, b", n=[1, 2])]') for i in range(19)]
    toolace += [
        _toolace(TOOLACE_F[:4], "Get both records tq99z", f'[{TOOLACE_F[0]["name"]}(a=1), {TOOLACE_F[1]["name"]}(b=2)]'),
        _toolace(TOOLACE_F[4:8], "Need the tlc4w record", f'[{TOOLACE_F[4]["name"]}(a=1)]', meio="Which one?"),
        _toolace(TOOLACE_F[8:12], "Call something else", '[Unknown API(a=1)]'),
        _toolace(TOOLACE_F[12:15] + [_f("tool_t12", "dup")], "dup names", f'[{TOOLACE_F[12]["name"]}()]'),
    ]
    toolace += [{"system": _toolace(TOOLACE_F[20 + i: 24 + i], "x", "[]")["system"],  # 23-32: sem chamada
                 "conversations": [{"from": "user", "value": f"Is the record tn{i}c important to keep?"},
                                   {"from": "assistant", "value": "None of the functions can answer that."}]}
                for i in range(10)]
    base = tmp / "ferramentas"
    (base / "glaive").mkdir(parents=True)
    (base / "glaive" / "glaive-function-calling-v2.json").write_text(json.dumps(glaive), encoding="utf-8")
    _escrever(base / "toolace" / "data.json", toolace)  # JSONL também é aceito
    bfcl = tmp / "bfcl"
    q = lambda t: [[{"role": "user", "content": t}]]  # noqa: E731
    _escrever(bfcl / "BFCL_v3_multiple.json", [{"id": "multiple_0", "question": q(BFCL_LONGA),
                                                 "function": [BFCL_FUNCAO, _f("other_fn", "Does other things")]}])
    _escrever(bfcl / "possible_answer/BFCL_v3_multiple.json", [{"id": "multiple_0", "ground_truth": [{"orbital_calc": {}}]}])
    _escrever(bfcl / "BFCL_v3_live_multiple.json", [])
    _escrever(bfcl / "possible_answer/BFCL_v3_live_multiple.json", [])
    _escrever(bfcl / "BFCL_v3_irrelevance.json", [{"id": "irrelevance_0", "question": q(BFCL_PERGUNTA),
                                                    "function": [_f("get_rate", "Get the exchange rate")]}])
    _escrever(bfcl / "BFCL_v3_live_irrelevance.json", [])
    return base, bfcl


def carregar(bases, **kw):
    base, bfcl = bases
    return {c.id: c for c in data.ferramentas_cases(data.load_config(), base=base, bfcl_base=bfcl, conferir=False, **kw)}


def ativos(cs):
    return [c for c in cs.values() if c.split != data.DISCARDED]


def test_vira_decisao_tipada_no_formato_do_bfcl(bases):
    from lumi_decision.harness import NENHUMA, PERGUNTA_BFCL

    cs = carregar(bases, nenhuma=0.0)
    g = cs["ferramentas:glaive:3"]
    assert g.source == "ferramentas" and g.family == "glaive" and not g.held_out and g.split in ("train", "dev")
    assert g.state == "Usuário: Please handle request gq3n with care" and g.question == PERGUNTA_BFCL
    assert g.gold == "tool_g3x" and g.options[-1] == NENHUMA and 5 <= len(g.options) <= 9
    assert ("tool_g3x", "tool_g3x: Operate the glv3q item with zep3r mode") in g.options
    assert "tool_g10x" in [o[0] for o in g.options]  # a outra função do próprio menu entra primeiro
    esc = cs["ferramentas:glaive:86"]  # pedido de esclarecimento antes da chamada fica no estado
    assert esc.state == "Usuário: Please run the glv5q thing\nAssistente: Sure, which mode do you want?\nUsuário: yes, go ahead"
    t = cs["ferramentas:toolace:0"]  # chamada no formato do ToolACE, com vírgula dentro do argumento
    assert t.gold == "Tool T0" and t.family == "toolace"
    assert cs["ferramentas:toolace:20"].state.startswith("Usuário: Need the tlc4w record\nAssistente: Which one?")
    data.check_integrity(list(cs.values()))


def test_descartes_com_motivo(bases):
    cs = carregar(bases)
    motivo = lambda i: cs[i].meta.get("descarte")  # noqa: E731
    assert motivo("ferramentas:glaive:80") == "sem funções no menu"
    assert motivo("ferramentas:glaive:81") == data.FORA_DA_FRACAO  # "nenhuma" natural, fora do braço padrão
    for i in (149, 150, 151):  # chamada que o leitor não entendeu (<functioncall> quebrada, `AI to=`, `f(`): não vira
        assert motivo(f"ferramentas:glaive:{i}") == "sem chamada"  # um "nenhuma" natural
    assert motivo("ferramentas:glaive:82") == "texto repetido"
    assert motivo("ferramentas:toolace:19") == "várias funções na mesma chamada"
    assert motivo("ferramentas:toolace:21") == "chamada fora do menu"
    assert motivo("ferramentas:toolace:22") == "nomes de função repetidos"
    assert all(cs[i].split == data.DISCARDED for i in cs if motivo(i))


def test_nenhuma_fabricado_tira_a_certa_e_mantem_o_numero_de_opcoes(bases):
    sem = carregar(bases, nenhuma=0.0)
    com = carregar(bases, nenhuma=0.999)
    assert not any(c.gold == "nenhuma" for c in ativos(sem))
    for c in ativos(com):
        s = sem[c.id]
        assert c.gold == "nenhuma" and c.meta["nenhuma_fabricada"]
        nomes = [o[0] for o in c.options]
        assert s.gold not in nomes and len(c.options) == len(s.options)  # entrou mais um distrator no lugar da certa
        dist_sem = {o[0] for o in s.options} - {s.gold}
        assert dist_sem <= set(nomes)  # os mesmos distratores, mais um
        assert c.split == s.split and c.group_id == s.group_id  # o braço não mexe no split


def test_fracao_de_nenhuma_e_aninhada(bases):
    f10 = {c.id for c in ativos(carregar(bases, nenhuma=0.10)) if c.gold == "nenhuma"}
    f20 = {c.id for c in ativos(carregar(bases, nenhuma=0.20)) if c.gold == "nenhuma"}
    n = len(ativos(carregar(bases, nenhuma=0.0)))
    assert f10 <= f20 and 0 < len(f10) < len(f20) < n * 0.4


def test_distratores_sem_repetir_a_certa_nem_parecidas(bases):
    cs = carregar(bases, nenhuma=0.0)
    for c in ativos(cs):
        nomes = [o[0] for o in c.options[:-1]]
        chaves = [data._chave_funcao(n) for n in nomes]
        assert len(set(chaves)) == len(chaves) and chaves.count(data._chave_funcao(c.gold)) == 1
        assert 3 <= len(nomes) - 1 <= 7
        if c.family == "glaive":  # pool por fonte: nada do ToolACE num caso do glaive
            assert all(n.startswith(("tool_g", "fetch_zorblat")) for n in nomes)
        if c.gold == "fetch_zorblat":
            assert "fetch_zorblat_v2" not in nomes  # a gêmea (descrição quase igual) nunca é distrator
    gemeos = [c for c in ativos(cs) if c.gold == "fetch_zorblat"]
    assert len(gemeos) >= 15


def test_descontaminacao_contra_o_bfcl(bases):
    cs = carregar(bases)
    assert cs["ferramentas:glaive:83"].meta["descarte"] == "pedido no BFCL"  # igual depois de normalizar
    assert cs["ferramentas:glaive:84"].meta["descarte"] == "pedido no BFCL"  # 13 palavras seguidas
    assert cs["ferramentas:glaive:85"].meta["descarte"] == "função no BFCL"
    assert not any("orbital_period" in [o[0] for o in c.options] for c in ativos(cs))  # nem como distrator
    prot = data.TextosProtegidos(data.textos_bfcl(base=bases[1], conferir=False))
    assert data.purge_ngrams(ativos(cs), prot, "x") == 0  # nada do que sobrou repete texto do BFCL


def test_purge_ngrams_por_estado_e_por_opcao():
    prot = data.TextosProtegidos(["one two three four five six seven eight nine ten eleven twelve thirteen", "curto"])
    mk = lambda i, st, desc, split="train": Case(id=f"c{i}", group_id=f"g{i}", source="s", family="f", split=split,  # noqa: E731
                                                 held_out=False, qtype="choice", state=st, question="q",
                                                 options=[("a", desc), ("b", "B")], gold="a")
    cs = [mk(0, "zero one two three four five six seven eight nine ten eleven twelve thirteen", "A"),  # 13 palavras
          mk(1, "nada a ver", "a: CURTO "),  # a descrição sem o nome é igual a um texto protegido
          mk(2, "one two three four five six seven eight nine ten eleven twelve", "A"),  # só 12 palavras: fica
          mk(3, "curto", "A", split=data.DISCARDED)]  # já descartado: não conta
    assert data.purge_ngrams(cs, prot, "no bfcl") == 2
    assert [c.split for c in cs] == [data.DISCARDED, data.DISCARDED, "train", data.DISCARDED]
    assert cs[1].meta["descarte"] == "no bfcl"
    cs[2].options = [("a", "curto"), ("b", "B")]
    assert data.purge_ngrams(cs, prot, "no bfcl") == 1 and cs[2].split == data.DISCARDED


def test_split_por_grupo_com_sal_proprio(bases):
    cfg = data.load_config()
    conf = cfg["ferramentas"]
    assert conf["salt"] not in (cfg["salt"], cfg["f3"]["salt"], cfg["res2"]["salt"])
    cs = carregar(bases)
    at = ativos(cs)
    for c in at:
        assert c.split == ("dev" if data.bucket(c.group_id, conf["salt"]) < conf["dev_frac"] else "train")
        assert c.group_id == data.text_group("ferramentas", c.state) and not c.held_out
    assert {c.split for c in at} <= {"train", "dev"}
    assert len({c.group_id for c in at}) == len(at)  # texto repetido fica só na primeira ocorrência
    assert [c.id for c in at] == [c.id for c in ativos(carregar(bases))]  # determinístico


def test_mascara_troca_os_nomes_do_menu_inteiro(bases):
    sem = carregar(bases, nenhuma=0.0)
    com = carregar(bases, nenhuma=0.0, mascara=1.0)
    for c in ativos(com):
        s = sem[c.id]
        assert c.meta["mascara"] and c.meta["funcao_certa"] == s.gold
        assert not {o[0] for o in c.options[:-1]} & {o[0] for o in s.options[:-1]}  # nenhum nome original
        certa = dict(c.options)[c.gold]
        assert certa.endswith(dict(s.options)[s.gold][len(s.gold):])  # mesma descrição, nome trocado
        assert c.options[-1][0] == "nenhuma"
    parcial = carregar(bases, nenhuma=0.0, mascara=0.33)
    n = sum(bool(c.meta.get("mascara")) for c in ativos(parcial))
    assert 0 < n < len(ativos(parcial))


def _nat(c):
    return bool(c.meta.get("falta_info") or c.meta.get("sem_chamada"))


def test_falta_info_corta_no_primeiro_turno_com_a_certa_no_menu(bases):
    cs = carregar(bases, nenhuma=0.0, esclarecer=0.9)
    f = cs["ferramentas:glaive:86:falta_info"]
    pai = cs["ferramentas:glaive:86"]
    assert f.split != data.DISCARDED and f.meta["falta_info"] and not f.meta["nenhuma_fabricada"]
    assert f.state == "Usuário: Please run the glv5q thing" and f.gold == "nenhuma"
    assert "tool_g5x" in [o[0] for o in f.options] and f.meta["funcao_certa"] == "tool_g5x"
    assert {o[0] for o in f.options} == {o[0] for o in pai.options}  # o mesmo menu do caso com chamada
    assert f.group_id == pai.group_id and f.split == pai.split  # mesmo grupo: nunca um no treino e o outro no dev
    t = cs["ferramentas:toolace:20:falta_info"]
    assert t.state == "Usuário: Need the tlc4w record" and "Tool T4" in [o[0] for o in t.options]
    assert "ferramentas:glaive:3:falta_info" not in cs  # chamou de primeira: não há o que cortar
    data.check_integrity(list(cs.values()))


def test_sem_chamada_vira_nenhuma_com_as_funcoes_da_conversa(bases):
    cs = carregar(bases, esclarecer=0.9)
    s = cs["ferramentas:glaive:81"]
    assert s.split != data.DISCARDED and s.meta["sem_chamada"] and s.gold == "nenhuma"
    assert s.state == "Usuário: Book me a table for two" and "tool_g0x" in [o[0] for o in s.options]
    assert 5 <= len(s.options) <= 9 and s.options[-1][0] == "nenhuma"
    assert all(n.startswith("tool_g") for n, _ in s.options[:-1])  # pool da mesma fonte
    assert cs["ferramentas:toolace:23"].meta["sem_chamada"] and cs["ferramentas:toolace:23"].gold == "nenhuma"
    assert cs["ferramentas:glaive:148"].meta["descarte"] == "texto repetido"  # o texto com chamada vence


def test_naturais_descontaminados(bases):
    cs = carregar(bases, esclarecer=0.9)
    assert cs["ferramentas:glaive:147"].meta["descarte"] == "pedido no BFCL"
    assert "ferramentas:glaive:84:falta_info" not in cs  # caso com chamada contaminado não gera o natural
    prot = data.TextosProtegidos(data.textos_bfcl(base=bases[1], conferir=False))
    assert data.purge_ngrams(ativos(cs), prot, "x") == 0


def test_fracao_de_esclarecer(bases):
    por_e = {e: carregar(bases, esclarecer=e) for e in (0.0, 0.1, 0.2)}
    for e, cs in por_e.items():
        for origem in ("glaive", "toolace"):
            at = [c for c in ativos(cs) if c.family == origem]
            nat = [c for c in at if _nat(c)]
            disp = [c for c in cs.values() if c.family == origem and _nat(c)
                    and (c.split != data.DISCARDED or c.meta["descarte"] == data.FORA_DA_FRACAO)]
            assert len(nat) == min(len(disp), round(e * (len(at) - len(nat)) / (1 - e)))
            assert abs(len(nat) / len(at) - e) < 0.03 and all(c.gold == "nenhuma" for c in nat)
    ids = {e: {c.id for c in ativos(cs) if _nat(c)} for e, cs in por_e.items()}
    assert not ids[0.0] and ids[0.1] < ids[0.2]  # aninhado, como o "nenhuma" fabricado
    com = lambda e: [(c.id, c.gold, c.options, c.split) for c in ativos(por_e[e]) if not _nat(c)]  # noqa: E731
    assert com(0.0) == com(0.2)  # os casos com chamada não mudam com o braço


def test_confere_o_sha256(bases):
    with pytest.raises(ValueError, match="revisão fixada"):
        data.ferramentas_cases(data.load_config(), base=bases[0], bfcl_base=bases[1])


def test_registrado_so_como_treino():
    assert "ferramentas" in data.TRAIN_ONLY
    assert "ferramentas" not in data.LOADERS and "ferramentas" not in data.EVAL_ONLY


def _caso(i, fonte, fam):
    return Case(id=f"{fonte}:{fam}:{i}", group_id=f"{fonte}:g{i}", source=fonte, family=fam, split="train",
                held_out=False, qtype="choice", state="x", question="q", options=[("a", "A"), ("b", "B")], gold="a")


def test_training_set_for_novas_fontes_com_replay(monkeypatch):
    chamadas = []
    novos = [_caso(i, "ferramentas", "glaive") for i in range(10)]
    vistos = [_caso(i, "felhen", f"fam{i % 2}") for i in range(40)]

    def falso(sources, cap, seed, source_caps=None, splits=None):
        chamadas.append((list(sources), cap, splits))
        return novos if "ferramentas" in sources else vistos

    monkeypatch.setattr(lora, "build_training_set", falso)
    cfg = lora.TrainConfig(novas_fontes=["ferramentas"], novas_cap=10, novas_replay=0.5, ferramentas_nenhuma=0.2,
                           ferramentas_mascara=0.33, ferramentas_esclarecer=0.1)
    out = lora.training_set_for(cfg)
    assert out[:10] == novos and len(out) == 15 and all(c.source == "felhen" for c in out[10:])
    assert chamadas[0][:2] == (["ferramentas"], 10)
    assert chamadas[0][2]["ferramentas"]["nenhuma"] == 0.2 and chamadas[0][2]["ferramentas"]["mascara"] == 0.33
    assert chamadas[0][2]["ferramentas"]["esclarecer"] == 0.1
    assert chamadas[1][0] == ["felhen", "telepatia", "traces"] and chamadas[1][1] == 4000  # as vistas do h4_log
    with pytest.raises(ValueError):
        lora.training_set_for(lora.TrainConfig(novas_fontes=["ferramentas"], adapt_familias=["s:x"], adapt_k=5))


def test_tipos_naturais(bases):
    """H24: só o tipo escolhido entra na fração de "nenhuma" natural; o padrão é o de antes."""
    padrao = carregar(bases, esclarecer=0.2)
    assert {k: (c.split, c.gold) for k, c in padrao.items()} == \
           {k: (c.split, c.gold) for k, c in carregar(bases, esclarecer=0.2, tipos_naturais="falta_info,sem_chamada").items()}
    so_sem = carregar(bases, esclarecer=0.2, tipos_naturais="sem_chamada")
    nat = [c for c in ativos(so_sem) if _nat(c)]
    assert nat and all(c.meta.get("sem_chamada") and not c.meta.get("falta_info") for c in nat)
    assert any(c.meta.get("descarte") == "tipo de natural fora do braço" for c in so_sem.values())
    com = lambda cs: [(c.id, c.gold, c.options) for c in ativos(cs) if not _nat(c)]  # noqa: E731
    assert com(so_sem) == com(padrao)  # os casos com chamada não mudam
    with pytest.raises(ValueError):
        carregar(bases, tipos_naturais="outro")


def test_pares_near_miss(bases, monkeypatch):
    """H25: o par tem o mesmo pedido e grupo, distratores do mesmo assunto, a certa só no "com"; fora da fração nada muda."""
    padrao = carregar(bases)
    assert {k: (c.options, c.gold) for k, c in padrao.items()} == \
           {k: (c.options, c.gold) for k, c in carregar(bases, pares=0.0).items()}
    # o vocabulário do teste não tem funções do mesmo assunto: sem elas, o caso fica como era
    assert not any(c.meta.get("par") for c in carregar(bases, nenhuma=0.0, pares=1.0).values())
    monkeypatch.setattr(data, "FERRAMENTAS_PROXIMOS_MIN", 0.0)  # aqui qualquer função abaixo do teto serve
    cs = carregar(bases, nenhuma=0.0, pares=1.0)
    sem = {k: c for k, c in cs.items() if c.meta.get("par") == "sem"}
    assert sem
    for k, c in sem.items():
        com = cs[k.removesuffix(":par_sem")]
        assert com.meta["par"] == "com" and com.gold == com.meta["funcao_certa"] and c.gold == "nenhuma"
        assert c.state == com.state and c.group_id == com.group_id and c.split == com.split
        assert len(c.options) == len(com.options) and c.options[-1][0] == "nenhuma"
        assert com.meta["funcao_certa"] not in {o[0] for o in c.options}
        assert "fetch_zorblat_v2" not in {o[0] for o in c.options}  # a gêmea nunca entra
    parcial = carregar(bases, nenhuma=0.0, pares=0.3)
    n = sum(c.meta.get("par") == "sem" for c in parcial.values())
    assert 0 < n < len(sem)
