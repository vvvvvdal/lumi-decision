"""MetaTool como fonte só de avaliação: menu lido do prompt, gabarito por tarefa e ordem sorteada."""

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from lumi_decision.harness import METATOOL_ARQUIVOS, NENHUMA, metatool_cases, metatool_ferramentas  # noqa: E402


def prompt(ferramentas):
    linhas = "\n".join(f"{i}. tool name: {n}, tool description: {d}" for i, (n, d) in enumerate(ferramentas, 1))
    return ("Escolha a ferramenta.\n[List of Tools with Names and Descriptions Start]\n" + linhas +
            "\n[List of Tools with Names and Descriptions End]\nAnswer:")


def gravar(tmp_path):
    menu = [(f"tool{i}", f"['descrição {i}']") for i in range(10)]
    sem_certa = [(f"outra{i}", f"descrição {i}") for i in range(10)]
    linhas = {
        "similares": [{"action_prompt": prompt(menu), "tool": "tool0", "query": f"pedido {k}", "index": k}
                      for k in range(20)],
        "confiabilidade": [{"action_prompt": prompt(sem_certa), "tool": "tool0", "query": f"pedido {k}", "index": k}
                           for k in range(20)],
    }
    for fam, arq in METATOOL_ARQUIVOS.items():
        (tmp_path / arq).write_text(json.dumps(linhas[fam]), encoding="utf-8")


def test_menu_lido_do_prompt_e_lista_desembrulhada():
    f = metatool_ferramentas(prompt([("A", "['texto um']"), ("B", "texto dois")]))
    assert f == [("A", "texto um"), ("B", "texto dois")]


def test_gabarito_por_tarefa_ordem_sorteada_e_pares(tmp_path):
    gravar(tmp_path)
    casos = metatool_cases(base=tmp_path, conferir=False)
    sim = [c for c in casos if c.family == "similares"]
    conf = [c for c in casos if c.family == "confiabilidade"]
    assert all(c.split == "dev" for c in casos)
    assert all(c.gold == "tool0" for c in sim) and all(c.gold == NENHUMA[0] for c in conf)
    assert all(c.options[-1] == NENHUMA and len(c.options) == 11 for c in casos)
    assert len({[o[0] for o in c.options].index("tool0") for c in sim}) > 3  # a certa não fica sempre em 1º
    assert {c.group_id for c in sim} == {c.group_id for c in conf}  # mesma pergunta, mesmo grupo
    assert metatool_cases(base=tmp_path, conferir=False)[0].options == casos[0].options  # determinístico


def test_metades_separam_por_grupo(tmp_path):
    gravar(tmp_path)
    todos = metatool_cases(base=tmp_path, conferir=False)
    a = metatool_cases(base=tmp_path, conferir=False, metade="a")
    b = metatool_cases(base=tmp_path, conferir=False, metade="b")
    assert len(a) + len(b) == len(todos) and a and b
    assert not {c.group_id for c in a} & {c.group_id for c in b}
    for parte in (a, b):  # as duas tarefas da mesma pergunta ficam na mesma metade
        fams = {}
        for c in parte:
            fams.setdefault(c.group_id, set()).add(c.family)
        assert all(f == {"similares", "confiabilidade"} for f in fams.values())
