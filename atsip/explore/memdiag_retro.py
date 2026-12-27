"""After the runs: the unchanged predictor applied to the earlier seeds 201-220 (weight sweep), II300.
Only the impulse positions and the assignment of paths differ from the new seeds.  Writes RESULTS_memdiag_retro.md."""
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import memdiag_predict as P

HERE = Path(__file__).resolve().parent
BETAS = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0)


def job(a):
    M, b, sc, sd, tab = a
    return P.predict_case(M, sc, sd, b if b < 1 else 1 - 1e-9, 0.55, tab)["J"]


if __name__ == "__main__":
    raw = json.loads((P.OUT / "kernel.json").read_text()); tabs = {int(M): {float(t): v for t, v in k.items()} for M, k in raw.items()}
    key = [(M, b, sc, sd) for M in (512, 1024) for b in BETAS for sc in P.SCEN for sd in range(201, 221)]
    with Pool(8) as pool:
        res = dict(zip(key, pool.map(job, [k + (tabs[k[0]],) for k in key], chunksize=8)))
    L = ["# 旧 seed 201–220 への適用（予測器は無変更、II300、下限 0.55）", "", "| M | β | 指標 | 予測の中央値 | 実測の中央値 | 差 | 実行ごとの順位相関 |", "|---:|---:|---|---:|---:|---:|---:|"]; hit = n = 0
    for M in (512, 1024):
        for b in BETAS:
            for k in (16, 32, 64):
                p, o = [], []
                for sc in P.SCEN:
                    for sd in range(201, 221):
                        f = json.loads((HERE / "out" / "betasweep" / f"M{M}_II300_{sc}_s{sd}_rt0.26.json").read_text())
                        x = next(x for x in f["rows"] if x["rule"] == "P5-early-cap" and x["mode"] == "all" and x["beta"] == b)
                        p.append(res[M, b, sc, sd][k]); o.append(x["J"][str(k)])
                a, c = float(np.median(p)), float(np.median(o)); n += 1; hit += abs(a - c) <= 3
                L.append(f"| {M} | {b:g} | J{k} | {a:.2f} | {c:.2f} | {a - c:+.2f} | {spearmanr(p, o)[0]:.2f} |")
    L += ["", f"3 dB 以内：{hit}/{n}"]
    (HERE / "RESULTS_memdiag_retro.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
