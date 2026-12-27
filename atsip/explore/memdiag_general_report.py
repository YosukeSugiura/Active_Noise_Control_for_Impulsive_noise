"""Tables and the three fixed tests of memdiag_general.py, written before the runs.  python memdiag_general_report.py"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CL = ("G", "II300", "a145", "a120", "machinegun", "factory1", "destroyerengine", "volvo", "valve", "jackhammer")
SC = ("RS-near", "RS-far"); SEEDS = range(221, 241); KEYS = ("J16", "J64", "J128", "post1s", "last", "whole")
R = {}
for f in sorted((HERE / "out" / "memdiag" / "general_run").glob("*.json")):
    d = json.loads(f.read_text()); c, s, sd = d["case"]
    for x in d["rows"]:
        R[c, s, sd, x["variant"], x["step"]] = x
tune = json.loads((HERE / "TUNE_memdiag.json").read_text())
CONF = list(dict.fromkeys(k[3:] for k in R)); n = len({k[:3] for k in R}); rng = np.random.default_rng(1)


def val(x, key):
    if not x or x["div"]:
        return None
    return x["J"].get(key[1:]) if key[0] == "J" else x.get(key)


def diff(new, old, classes, keys):
    """Mean over classes, scenarios and keys of new - old for each seed; runs where both finished."""
    D = []
    for sd in SEEDS:
        q = [(val(R.get((c, s, sd) + new), k), val(R.get((c, s, sd) + old), k)) for c in classes for s in SC for k in keys]
        q = [a - b for a, b in q if a is not None and b is not None]
        if q:
            D.append(np.mean(q))
    D = np.array(D)
    if not len(D):
        return None
    lo, hi = np.percentile(D[rng.integers(0, len(D), (4000, len(D)))].mean(1), [2.5, 97.5])
    return float(D.mean()), float(lo), float(hi)


fmt = lambda t: "—" if t is None else f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
L = ["# パワーの記憶：ほかのブロック手法（自動生成）", "", f"完了 {n} 実行。", "", "## 選んだステップ", "", "| 版 | 設定 | ステップ | 発散（90 実行） | 全体 [dB] |", "|---|---|---:|---:|---:|"]
L += [f"| {v} | {t['key']} | {t['mu']:.5g} | {t['div']} | {t['L1_whole']:.2f} |" for v, t in tune.items()]
L += ["", "## 発散と中央値", "", "| 版 / ステップ | 発散 | " + " | ".join(f"{c} J16 / J64" for c in CL) + " |", "|---|---:|" + "---|" * len(CL)]
for cf in CONF:
    cells = []
    for c in CL:
        a = [[v for s in SC for sd in SEEDS if (v := val(R.get((c, s, sd) + cf), k)) is not None] for k in ("J16", "J64")]
        cells.append(" / ".join(f"{np.median(x):.2f}" if x else "—" for x in a))
    L.append(f"| {cf[0]} / {cf[1]} | {sum(x['div'] for k, x in R.items() if k[3:] == cf)}/{n} | " + " | ".join(cells) + " |")
PAIRS = [(("coh35", "own"), ("coh05", "own")), (("coh35", "same"), ("coh05", "own")), (("ffx05", "own"), ("ffx", "own")),
         (("ffx35", "own"), ("ffx", "own")), (("ffx35", "own"), ("ffx05", "own")), (("ffx35", "same"), ("ffx05", "own"))]
for a, b in PAIRS:
    L += ["", f"## {a[0]} / {a[1]} − {b[0]} / {b[1]}（対応差の平均と 95% 区間、負なら改善）", "", "| 騒音 | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    L += [f"| {c} | " + " | ".join(fmt(diff(a, b, (c,), (k,))) for k in KEYS) + " |" for c in CL]
IMP = ("II300", "a120"); J = ("J16", "J64"); own = lambda v: (v, "own")
t1, g1 = diff(own("coh35"), own("coh05"), IMP, J), diff(own("coh35"), own("coh05"), ("G",), J)
t2 = diff(own("ffx05"), own("ffx"), IMP, J); t3 = diff(own("ffx35"), own("ffx05"), IMP, J)
ok1 = bool(t1 and g1 and t1[2] < 0 and t1[0] <= -1 and t1[0] < g1[0] - 1)
ok2 = bool(t2 and t2[1] > 0 and t2[0] >= 1); ok3 = bool(t2 and t3 and t2[0] > 0 and -t3[0] >= 0.5 * t2[0])
L += ["", "## 判定（II300 と a120、J16 と J64 の平均。各版が自分で選んだステップ）", "",
      f"1. coh35 − coh05：{fmt(t1)}、G では {fmt(g1)} → {'合格' if ok1 else '不合格'}",
      f"2. ffx05 − ffx：{fmt(t2)} → {'合格' if ok2 else '不合格'}", f"3. ffx35 − ffx05：{fmt(t3)} → {'合格' if ok3 else '不合格'}"]
(HERE / "RESULTS_memdiag_general.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
