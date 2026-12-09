"""H18: baixa ToolACE e glaive-function-calling-v2 nas revisões fixadas (`data.FERRAMENTAS`) para data/ferramentas/,
confere o sha256 de cada arquivo e registra em data/manifesto.json. Depois grava a auditoria do loader `ferramentas`
(descartes, descontaminação contra o BFCL, nº de opções) em analises/h18_ferramentas_auditoria.json; para isso o
BFCL precisa estar em data/bfcl (`lumi-dados baixar bfcl`).

As duas fontes são Apache-2.0 (cartão e API do Hugging Face, conferidos em 08/12/2026).

Uso (no cluster, com internet): python scripts/baixar_ferramentas.py [--sem-auditoria]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lumi_decision.data import DATA_DIR, FERRAMENTAS, REPO_ROOT, ferramentas_audit, sha256_file


def baixar() -> list[dict]:
    from huggingface_hub import hf_hub_download

    registros = []
    for origem, spec in FERRAMENTAS.items():
        dest = DATA_DIR / "ferramentas" / origem
        p = Path(hf_hub_download(spec["repo"], spec["arquivo"], repo_type="dataset", revision=spec["revision"],
                                 local_dir=dest))
        sha = sha256_file(p)
        if sha != spec["sha256"]:
            raise SystemExit(f">> {p}: sha256 {sha} não é o da revisão fixada ({spec['sha256']})")
        registros.append({"source": f"ferramentas_{origem}", "repo": spec["repo"], "revision": spec["revision"],
                          "file": spec["arquivo"], "bytes": p.stat().st_size, "sha256": sha,
                          "licenca": spec["licenca"]})
        print(f">> {origem}: {p} ({p.stat().st_size / 1e6:.0f} MB, sha256 ok)", flush=True)
    manifesto = DATA_DIR / "manifesto.json"
    antigo = json.loads(manifesto.read_text(encoding="utf-8")) if manifesto.exists() else []
    novos = {(r["source"], r["file"]) for r in registros}
    manifesto.write_text(json.dumps([r for r in antigo if (r["source"], r["file"]) not in novos] + registros,
                                    indent=2, ensure_ascii=False), encoding="utf-8")
    return registros


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sem-auditoria", action="store_true")
    a = p.parse_args(argv)
    baixar()
    if a.sem_auditoria:
        return
    aud = ferramentas_audit()
    out = REPO_ROOT / "analises" / "h18_ferramentas_auditoria.json"
    out.write_text(json.dumps(aud, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(aud, indent=2, ensure_ascii=False))
    print(f">> auditoria em {out}")


if __name__ == "__main__":
    main()
