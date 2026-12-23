"""H26: página HTML com 40 casos do treino para uma pessoa ler e marcar (certo, errado ou forçado).

Sorteio fixo do braço `ind`: 24 indiretos, 6 diretos e 10 "nenhuma". Roda onde estão `data/h26` e os testes (cluster):
    python scripts/amostra_h26.py --out runs/h26_amostra.html
As marcas ficam no navegador; o botão no fim copia o resumo.
"""

import argparse
import hashlib
import html
from collections import Counter
from pathlib import Path

from lumi_decision.data import load_config, pedidos_gerados_cases

COTAS = {"pt_indireto": 24, "pt_direto": 6, "pt_nenhuma": 10}
PAGINA = """<!doctype html><html lang="pt-br"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>40 exemplos da H26</title><style>
:root{{color-scheme:light dark}}body{{font:17px/1.5 system-ui,sans-serif;max-width:720px;margin:0 auto;padding:24px 16px 96px}}
section{{border-top:1px solid #8886;padding:20px 0}}.p{{font-size:21px;margin:4px 0 12px}}ul{{margin:0;padding-left:20px}}
li{{margin:3px 0}}.c{{font-weight:700;background:#3a92;outline:2px solid #3a98;border-radius:4px;padding:2px 6px}}
button{{font:inherit;padding:8px 14px;margin:12px 8px 0 0;border:1px solid #888;border-radius:6px;background:none;color:inherit;cursor:pointer}}
button[aria-pressed=true]{{background:#246;color:#fff}}footer{{position:fixed;inset:auto 0 0;padding:4px 16px 12px;background:Canvas;border-top:1px solid #8886}}
</style><h1>40 exemplos para conferir</h1>
<p>Leia a mensagem e veja se a opção marcada é a que você escolheria. <b>Forçado</b> = ninguém escreveria assim.</p>
{casos}<footer><span id="n"></span> <button id="copiar">Copiar resultado</button></footer>
<script>const K='h26-amostra2',M=JSON.parse(localStorage.getItem(K)||'{{}}');
function ver(){{document.querySelectorAll('section button').forEach(b=>b.setAttribute('aria-pressed',M[b.dataset.i]===b.textContent));
document.getElementById('n').textContent=Object.keys(M).length+' de {n}'}}
document.querySelectorAll('section button').forEach(b=>b.onclick=()=>{{M[b.dataset.i]=b.textContent;localStorage.setItem(K,JSON.stringify(M));ver()}});
document.getElementById('copiar').onclick=e=>{{const r=Object.entries(M).filter(x=>x[1]!=='Certo').map(x=>x[0]+' '+x[1]);
navigator.clipboard.writeText('Li '+Object.keys(M).length+' de {n}. Problemas: '+(r.join(', ')||'nenhum')).then(()=>e.target.textContent='Copiado')}};ver()</script></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/h26_amostra.html")
    p.add_argument("--braco", default="ind")
    a = p.parse_args()
    casos = pedidos_gerados_cases(load_config(), a.braco)
    print(len(casos), Counter((c.family, c.meta["tipo"]) for c in casos))
    h = lambda c: hashlib.sha256(f"h26-amostra2:{c.id}".encode()).hexdigest()
    esc = [c for f, n in COTAS.items() for c in sorted((c for c in casos if c.family == f), key=h)[:n]]
    esc.sort(key=h)
    blocos = []
    for i, c in enumerate(esc, 1):
        ops = "".join(f"<li{' class=c' if n == c.gold else ''}>{html.escape(d)}</li>" for n, d in c.options)
        bts = "".join(f'<button data-i="{i}">{t}</button>' for t in ("Certo", "Errado", "Forçado"))
        blocos.append(f"<section>{i}<p class=p>{html.escape(c.state.removeprefix('Usuário: '))}</p><ul>{ops}</ul>{bts}</section>")
    Path(a.out).write_text(PAGINA.format(casos="\n".join(blocos), n=len(esc)), encoding="utf-8")
    Path(a.out).with_suffix(".txt").write_text("\n".join(f"{i}\t{c.id}\t{c.family}\t{c.gold}\t{c.state}" for i, c in enumerate(esc, 1)),
                                               encoding="utf-8")
    print(a.out)


if __name__ == "__main__":
    main()
