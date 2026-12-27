"""Tables of memdiag_eval.py, fixed before the runs.  python memdiag_eval_report.py model-20dB|nominal"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sub = sys.argv[1]
CL = ("G", "II300", "a145", "a120", "machinegun", "factory1", "destroyerengine", "volvo", "valve", "jackhammer")
SC = ("stat", "RS-near", "RS-far"); SEEDS = range(221, 241); RULES = ("P5-early-cap", "nors-cap")
R = {}
for f in sorted((HERE / "out" / "memdiag" / sub).glob("*.json")):
    d = json.loads(f.read_text()); _, c, s, sd = d["case"]
    for x in d["rows"]:
        R[c, s, sd, x["rule"], x["beta"]] = dict(x, cb=d["change_block"])
CL = [c for c in CL if any(k[0] == c for k in R)]
n = len({k[:3] for k in R}); div = lambda r, b, c=None, s=None: sum(x["div"] for k, x in R.items() if k[3:] == (r, b) and c in (None, k[0]) and s in (None, k[1]))
L = [f"# beta 0.05 と 0.35 の比較：{sub}（自動生成）", "", f"完了 {n} 実行。", "", "## 発散", "", "| 規則 | β | 合計 | " + " | ".join(SC) + " | " + " | ".join(CL) + " |", "|---|---:|" + "---:|" * (1 + len(SC) + len(CL))]
for r in RULES:
    for b in (0.05, 0.35):
        L.append(f"| {r} | {b} | {div(r, b)}/{n} | " + " | ".join(str(div(r, b, None, s)) for s in SC) + " | " + " | ".join(str(div(r, b, c)) for c in CL) + " |")
a, b = div(RULES[0], 0.05), div(RULES[0], 0.35)
ka = {k[:3] for k, x in R.items() if k[3:] == (RULES[0], 0.05) and x["div"]}; kb = {k[:3] for k, x in R.items() if k[3:] == (RULES[0], 0.35) and x["div"]}
L += ["", f"P5-early-cap：{a} → {b} 件（{b / a if a else float('nan'):.2f} 倍）。両方で発散 {len(ka & kb)}、0.05 だけ {len(ka - kb)}、0.35 だけ {len(kb - ka)}。", ""]
pairs = {}
for k in ka | kb:
    e = pairs.setdefault(k[2] % 8 + 1, [0, 0]); e[0] += k in ka; e[1] += k in kb
L += ["経路の組ごと（0.05 / 0.35）：" + "、".join(f"{p}: {v[0]}/{v[1]}" for p, v in sorted(pairs.items())), ""]
rng = np.random.default_rng(1)


def cell(r, c, key):
    D = []; m = {0.05: [], 0.35: []}
    for sd in SEEDS:
        q = []
        for s in SC:
            x, y = R.get((c, s, sd, r, 0.35)), R.get((c, s, sd, r, 0.05))
            if not x or not y or x["div"] or y["div"]:
                continue
            v = [z["J"].get(key[1:]) if key[0] == "J" and "J" in z else z.get(key) for z in (x, y)] if (key[0] != "J" or s != "stat") and (key != "post1s" or s != "stat") else [None] * 2
            if None not in v:
                q.append(v[0] - v[1]); m[0.35].append(v[0]); m[0.05].append(v[1])
        if q:
            D.append(np.mean(q))
    if not D:
        return "—"
    D = np.array(D); lo, hi = np.percentile(D[rng.integers(0, len(D), (4000, len(D)))].mean(1), [2.5, 97.5])
    return f"{np.median(m[0.05]):.2f} → {np.median(m[0.35]):.2f}、{D.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


for r in RULES:
    L += [f"## {r}：β=0.05 → 0.35（中央値、対応差の平均と 95% 区間。両方が完走した対）", "", "| 騒音 | J16 | J64 | post1s | last | 全体 |", "|---|---|---|---|---|---|"]
    L += [f"| {c} | " + " | ".join(cell(r, c, k) for k in ("J16", "J64", "post1s", "last", "whole")) + " |" for c in CL] + [""]


def moves(b):
    t = f = 0
    for k, x in R.items():
        if k[3:] == (RULES[0], b):
            for blk, dec, st in x["trials"]:
                if st == "confirmed":
                    ok = k[1] != "stat" and x["cb"] <= blk < x["cb"] + 125; t += ok; f += not ok
    return t, f


L += ["## 移行（P5-early-cap）", "", "| β | 変化後 1 s 以内 | それ以外 |", "|---:|---:|---:|"] + [f"| {b} | {moves(b)[0]} | {moves(b)[1]} |" for b in (0.05, 0.35)]
out = HERE / f"RESULTS_memdiag_{sub}.md"; out.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
