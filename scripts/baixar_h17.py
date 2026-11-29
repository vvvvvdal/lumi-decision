"""H17: baixa os modelos de `configs/modelos_h17.toml` (revisões fixadas), exporta os chat templates e baixa o
LLMRouterBench (1,3 GB), listando o conteúdo em `analises/llmrouterbench_conteudo.txt` para eu conferir o formato.

Uso (no cluster, com internet): python scripts/baixar_h17.py
"""

from __future__ import annotations

import importlib.util
import tarfile
import tomllib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ROUTER = {"repo": "NPULH/LLMRouterBench", "revision": "b95870f9e60c589e82f7972c91ffa8de9ca89f85",
          "arquivo": "bench-release.tar.gz"}


def modelos():
    from huggingface_hub import snapshot_download

    cfg = tomllib.loads((RAIZ / "configs" / "modelos_h17.toml").read_text(encoding="utf-8"))
    falhas = []
    for nome, m in cfg.items():
        if m["id"].startswith("ceia-br/"):
            continue
        try:
            print(f">> {nome}: {snapshot_download(m['id'], revision=m['revisao'])}", flush=True)
        except Exception as e:  # segue para os outros; o resumo diz quem falhou
            print(f">> FALHOU: {nome}: {type(e).__name__}: {e}", flush=True)
            falhas.append(nome)
    return falhas


def templates():
    spec = importlib.util.spec_from_file_location("exportar_template", RAIZ / "scripts" / "exportar_template.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def router():
    from huggingface_hub import hf_hub_download

    dest = RAIZ / "data" / "llmrouterbench"
    tgz = Path(hf_hub_download(ROUTER["repo"], ROUTER["arquivo"], repo_type="dataset", revision=ROUTER["revision"],
                               local_dir=dest))
    with tarfile.open(tgz) as t:
        nomes = t.getnames()
        t.extractall(dest, filter="data")
    linhas = [f"{len(nomes)} arquivos em {tgz.name}", ""] + nomes[:120]
    jsons = [n for n in nomes if n.endswith((".json", ".jsonl"))]
    if jsons:
        p = dest / jsons[0]
        linhas += ["", f"== {jsons[0]}", p.read_text(encoding="utf-8", errors="replace")[:3000]]
    (RAIZ / "analises" / "llmrouterbench_conteudo.txt").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f">> LLMRouterBench: {len(nomes)} arquivos", flush=True)


if __name__ == "__main__":
    falhas = modelos()
    try:
        templates()
    except Exception as e:
        print(f">> FALHOU: templates: {type(e).__name__}: {e}", flush=True)
    try:
        router()
    except Exception as e:
        print(f">> FALHOU: LLMRouterBench: {type(e).__name__}: {e}", flush=True)
    print(">> modelos com falha:", falhas or "nenhum")
