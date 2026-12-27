"""Checks of the predictor made before the runs.  Impulse-free adaptation results and reference statistics only; the
II300 levels that the criterion uses are neither loaded nor printed."""
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import memdiag_predict as P

HERE = Path(__file__).resolve().parent


def gauss(M):
    tab = {float(t): v for t, v in json.loads((P.OUT / "kernel.json").read_text())[str(M)].items()}
    pr, ob = {k: [] for k in P.KS}, {k: [] for k in P.KS}
    for sd in range(201, 221):
        for sc in P.SCEN:
            r = P.predict_case(M, sc, sd, 0.05, 0.55, tab, 0.0)
            f = json.loads((HERE / "out" / "betasweep" / f"M{M}_G_{sc}_s{sd}_rt0.26.json").read_text())
            o = next(x for x in f["rows"] if x["rule"] == "P5-early-cap" and x["mode"] == "all" and x["beta"] == 0.05)
            for k in P.KS:
                pr[k].append(r["J"][k]); ob[k].append(o["J"][str(k)])
    return M, {k: (round(float(np.median(pr[k])), 2), round(float(np.median(ob[k])), 2)) for k in P.KS}


def gain(M):
    import betasweep as S
    F, _ = S.load(M); sd = 200
    out = []
    tab = {float(t): v for t, v in json.loads((P.OUT / "kernel.json").read_text())[str(M)].items()}
    _, R, st = F.build("II300", "RS-far", sd, 512, "td")
    off = int(np.random.default_rng(7).permutation(20)[(sd - 200) % 20] * 62.5 / 20); c = 1875 + off
    for b in (0.05, 0.35):
        g = S.restat(F, st, R, "all", b).g[c:c + 65]; p = np.array(P.predict_case(M, "RS-far", sd, b, 0.55, tab)["g_after"])[:65]
        d = 10 * np.log10(p / g); out.append((b, "median error dB", round(float(np.median(d)), 2), "95% abs", round(float(np.percentile(abs(d), 95)), 2)))
    return M, out


if __name__ == "__main__":
    with Pool(4) as pool:
        a = [pool.apply_async(gauss, (M,)) for M in (512, 1024)]; b = [pool.apply_async(gain, (M,)) for M in (512, 1024)]
        for x in a:
            print("G, (predicted, observed) median J:", x.get())
        for x in b:
            print("g after the change, analytic against measured:", x.get())
