from collections import Counter

from lumi_decision.data import EVAL_ONLY, LOADERS
from lumi_decision.harness import NENHUMA, agentes_pt_cases, pedidos_pt_cases


def test_familias_gabaritos_e_metades():
    casos = pedidos_pt_cases()
    assert Counter(c.family for c in casos) == {"direto": 96, "indireto": 96, "sem_certa_direto": 96,
                                                "sem_certa_indireto": 96, "perto": 32, "longe": 32}
    assert len({c.id for c in casos}) == len(casos)
    for c in casos:
        ids = [o[0] for o in c.options]
        assert ids[-1] == NENHUMA[0] and c.gold in ids and len(set(ids)) == len(ids)
        assert (c.gold != NENHUMA[0]) == (c.family in ("direto", "indireto"))
        assert len(ids) == (6 if c.family.startswith("sem_certa") else 7)
    a, b = pedidos_pt_cases(metade="a"), pedidos_pt_cases(metade="b")
    assert len(a) == len(b) == len(casos) / 2
    assert not {c.meta["conjunto"] for c in a} & {c.meta["conjunto"] for c in b}
    assert {"pedidos_pt_a", "pedidos_pt_b"} <= set(EVAL_ONLY) and not {"pedidos_pt_a", "pedidos_pt_b"} & set(LOADERS)


def test_sem_certa_tira_so_a_certa():
    por = {c.id: c for c in pedidos_pt_cases()}
    d = por["pedidos_pt:pessoal:direto:criar_evento-0"]
    s = por["pedidos_pt:pessoal:sem_certa_direto:criar_evento-0"]
    assert d.state == s.state and set(d.options) - set(s.options) == {o for o in d.options if o[0] == "criar_evento"}


def test_agentes_pt():
    casos = agentes_pt_cases()
    assert Counter(c.family for c in casos) == {"direto": 72, "indireto": 72, "sem_certa_direto": 60,
                                                "sem_certa_indireto": 60, "perto": 18, "longe": 10}
    assert len({c.id for c in casos}) == len(casos) and {c.source for c in casos} == {"agentes_pt"}
    for c in casos:
        ids = [o[0] for o in c.options]
        assert ids[-1] == NENHUMA[0] and c.gold in ids and len(set(ids)) == len(ids)
        assert (c.gold != NENHUMA[0]) == (c.family in ("direto", "indireto"))
        assert not (c.meta["conjunto"] == "modelos" and c.family.startswith("sem_certa"))
    a, b = agentes_pt_cases(metade="a"), agentes_pt_cases(metade="b")
    assert len(a) + len(b) == len(casos) and not {c.meta["conjunto"] for c in a} & {c.meta["conjunto"] for c in b}
    assert {"agentes_pt_a", "agentes_pt_b"} <= set(EVAL_ONLY) and not {"agentes_pt_a", "agentes_pt_b"} & set(LOADERS)
