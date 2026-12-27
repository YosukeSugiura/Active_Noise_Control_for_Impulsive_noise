"""Analysis of memdiag.py, fixed before the runs.  python memdiag_report.py -> RESULTS_memdiag.md"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "memdiag"
CONF = ("b05", "b35", "b05f25", "b05f10")
KS = (16, 64)
SCEN = ("RS-near", "RS-far")
SEEDS = range(221, 241)
R = {}
files = sorted((OUT / "runs").glob("M*.json"))
for f in files:
    d = json.loads(f.read_text()); M, c, s, sd = d["case"]
    for x in d["rows"]:
        R[M, c, s, sd, x["name"]] = x
PRED = json.loads((OUT / "PREDICTION.json").read_text())["table"]


def vals(M, c, n, k):
    """seed x scenario matrix of J_k; diverged runs are nan"""
    g = lambda x: np.nan if x is None or x["div"] or x["J"][str(k)] is None else x["J"][str(k)]
    return np.array([[g(R.get((M, c, s, sd, n))) for s in SCEN] for sd in SEEDS], float)


def seedmean(M, c, n, k):
    return np.nanmean(vals(M, c, n, k) - vals(M, c, "b05", k), axis=1)


def ci(d):
    rng = np.random.default_rng(1); d = d[np.isfinite(d)]
    b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return d.mean(), *np.percentile(b, [2.5, 97.5])


L = ["# 記憶と下限の切り分け（自動生成）", "", f"完了 {len(files)}/240 条件。seed 221–240、経路 2 条件、P5-early-cap。値は消音量 J [dB]、負が良い。", ""]
L += ["## 中央値と、β=0.05・下限 0.55 との対応差（平均 [95% 区間]、seed 中央値）", "", "| 騒音 | M | 条件 | 発散 | 変化なしの誤移行 | 見逃し | J16 中央値 | J16 の差 | J64 中央値 | J64 の差 | last |", "|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|"]
for c in ("II300", "a120", "G"):
    for M in (512, 1024):
        for n in CONF:
            xs = [R[M, c, s, sd, n] for s in SCEN for sd in SEEDS if (M, c, s, sd, n) in R]
            cell = []
            for k in KS:
                d = seedmean(M, c, n, k); m, lo, hi = ci(d)
                cell += [f"{np.nanmedian(vals(M, c, n, k)):.2f}", "—" if n == "b05" else f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]、{np.nanmedian(d):+.2f}"]
            L.append(f"| {c} | {M} | {n} | {sum(x['div'] for x in xs)}/{len(xs)} | {sum(x.get('false_confirm') or 0 for x in xs)} | {sum(x.get('missed') or 0 for x in xs)} | "
                     + " | ".join(cell) + f" | {np.median([x['last'] for x in xs if not x['div']]):.2f} |")
L += ["", "## 基準 1：下限だけで β=0.35 の改善の何割が出るか", "", "| 範囲 | b05f25 | b05f10 | β=0.35 の改善（平均、dB） |", "|---|---:|---:|---:|"]
ratio = {}
for name, cl in (("II300 の 4 セル", ("II300",)), ("II300 と a120 の 8 セル", ("II300", "a120"))):
    tot = {n: np.mean([np.nanmean(seedmean(M, c, n, k)) for c in cl for M in (512, 1024) for k in KS]) for n in CONF[1:]}
    ratio[name] = {n: tot[n] / tot["b35"] for n in CONF[2:]}
    L.append(f"| {name} | {ratio[name]['b05f25']:.0%} | {ratio[name]['b05f10']:.0%} | {tot['b35']:.2f} |")
ok1 = [n for n in CONF[2:] if all(r[n] >= 0.5 for r in ratio.values())]
L += ["", f"両方の範囲で 50% 以上の下限：{ok1 or 'なし'} → {'合格' if ok1 else '不合格'}", ""]


def table(title, cells):
    """hits of the prediction, and of a prediction without memory (the G row) as the trivial reference"""
    out = [f"## {title}", "", "| M | 条件 | 指標 | 予測 | 実測の中央値 | 差 | 3 dB 以内 | 記憶なしの予測 | 3 dB 以内 |", "|---:|---|---|---:|---:|---:|---|---:|---|"]; h = h0 = 0
    for M, n, k in cells:
        p = PRED[f"II300|{M}|{n}"]["median"][str(k)]; q = PRED[f"G|{M}|{n}"]["median"][str(k)]; v = vals(M, "II300", n, k) if k in KS else None
        if v is None:
            v = np.array([[R[M, "II300", s, sd, n]["J"][str(k)] for s in SCEN] for sd in SEEDS], float)
        o = float(np.nanmedian(v)); a, b = abs(p - o) <= 3, abs(q - o) <= 3; h += a; h0 += b
        out.append(f"| {M} | {n} | J{k} | {p:.2f} | {o:.2f} | {p - o:+.2f} | {'○' if a else '×'} | {q:.2f} | {'○' if b else '×'} |")
    return out + ["", f"的中 {h}/{len(cells)}（記憶なしの予測は {h0}/{len(cells)}）", ""], h


t, h = table("基準 2：式の予測（II300、β 2 通り × M 2 通り × J16・J64）", [(M, n, k) for M in (512, 1024) for n in CONF[:2] for k in KS]); L += t
L += [f"→ {'合格' if h >= 6 else '不合格'}（6/8 以上で合格）", ""]
L += table("参考：下限を変えた版（この設定の実測は、予測の時点で存在しない）", [(M, n, k) for M in (512, 1024) for n in CONF[2:] for k in KS])[0]
L += table("参考：J32", [(M, n, 32) for M in (512, 1024) for n in CONF])[0]
pr = {(c[0], c[1], c[3], c[4]): v for c, v in ((r["case"], r["J"]) for r in json.loads((OUT / "PREDICTION.json").read_text())["runs"]) if c[2] == 300.0}
L += ["## 参考：実行ごとの予測（II300、40 実行）", "", "| M | 条件 | 指標 | 順位相関 | 3 dB 以内の割合 |", "|---:|---|---|---:|---:|"]
from scipy.stats import spearmanr
for M in (512, 1024):
    for n in CONF:
        for k in (16, 32, 64):
            a = np.array([pr[M, n, s, sd][str(k)] for sd in SEEDS for s in SCEN]); b = np.array([R[M, "II300", s, sd, n]["J"][str(k)] for sd in SEEDS for s in SCEN], float)
            g = np.isfinite(b); L.append(f"| {M} | {n} | J{k} | {spearmanr(a[g], b[g])[0]:.2f} | {np.mean(abs(a[g] - b[g]) <= 3):.0%} |")
(HERE / "RESULTS_memdiag.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
