"""Limite do "nenhuma" igual para todos: escolhido na metade A do BFCL, medido na B, com IC pareado contra o decider-4b.
Uso: python3 scripts/analise_limite_pareado.py   (na pasta com runs/h17_*)"""
import hashlib, json, os, random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
def A(g): return int(hashlib.sha256(f"nenhuma-limite-v1:{g}".encode()).hexdigest()[:12], 16) / 16**12 < .5
T = [i / 20 for i in range(1, 20)]
def um(x):
    m, f = x; p = f"runs/h17_{m}_{f}/predicoes.jsonl"
    if not os.path.exists(p): return m, f, None
    d = {True: defaultdict(list), False: defaultdict(list)}
    for l in open(p):
        r = json.loads(l); q = r["probs"]; fs = {k: v for k, v in q.items() if k != "nenhuma"}
        d[A(r["group_id"])][r["case_id"]].append((r["gold"], r["pred"], q.get("nenhuma", 0) / sum(q.values()), max(fs, key=fs.get), r["group_id"]))
    def caso(v, t): return sum((pr if t is None else ("nenhuma" if pn >= t else k)) == g for g, pr, pn, k, _ in v) / len(v)
    ac = lambda D, t: 100 * sum(caso(v, t) for v in D.values()) / len(D)
    t = max(T, key=lambda t: ac(d[True], t))
    return m, f, (t, ac(d[False], None), ac(d[False], t), {c: (v[0][4], caso(v, t)) for c, v in d[False].items()})
def ic(a, b):
    g = defaultdict(list)
    for c in a: g[a[c][0]].append(100 * (a[c][1] - b[c][1]))
    G = list(g.values()); rng = random.Random(0); n = sum(map(len, G)); S = [(sum(x), len(x)) for x in G]
    bs = sorted((lambda s: sum(x for x, _ in s) / sum(k for _, k in s))(rng.choices(S, k=len(S))) for _ in range(1000))
    return sum(x for x, _ in S) / n, bs[25], bs[974]
if __name__ == "__main__":
    M = ["decider_4b", "lumi_h22_prova", "lumi_h22_prova_s1", "lumi_h22_prova_s2", "lumi_h24c_s0", "lumi_h24c_s1", "lumi_h24c_s2", "lumi_h24_n10"]
    with ProcessPoolExecutor(6) as ex: R = {(m, f): r for m, f, r in ex.map(um, [(m, f) for f in ("bfcl", "bfcl_pt") for m in M])}
    for (m, f), r in R.items():
        if r is None: print(f, m, "sem arquivo"); continue
        x = "" if m == "decider_4b" else " | contra decider, os dois ajustados: %+.1f [%+.1f; %+.1f]" % ic(r[3], R["decider_4b", f][3])
        print(f"{f} {m:18s} t={r[0]:.2f} B hoje {r[1]:.1f} ajustado {r[2]:.1f}{x}")
