"""beta = 0.05 against 0.35 on all ten noises, with or without an error in the secondary-path model.

  python memdiag_eval.py check
  python memdiag_eval.py run --level -20 [--procs 8]      ten noises x stat, RS-near, RS-far x seeds 221-240
  python memdiag_eval.py run --level none                 recorded noises x RS-near, RS-far, stat
Model error: white Gaussian taps at the given level relative to the model, seed + 50000 (same definition as before:
the plant keeps the true path; filtered reference, statistics and rebuilt frames use the wrong model).
M = 512, linear reference spectrum, S-hat 512 taps, change time spread over 0.5 s.  Resumable, one JSON per case.
"""
import argparse, json, time
from pathlib import Path
from unittest.mock import patch
import betasweep as S

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "memdiag"
CLASSES = ("G", "II300", "a145", "a120", "machinegun", "factory1", "destroyerengine", "volvo", "valve", "jackhammer")
REAL = CLASSES[4:]
SCEN = ("stat", "RS-near", "RS-far")
SEEDS = tuple(range(221, 241))
RULES = ("P5-early-cap", "nors-cap")            # with and without the background trial
BETAS = (0.05, 0.35)
KS = (16, 64)
VERSION = 1


def cases(level):
    return [(level, c, s, sd) for sd in SEEDS for c in (REAL if level is None else CLASSES) for s in SCEN]


def folder(level):
    return OUT / ("nominal" if level is None else f"model{level:g}dB")


def path(c):
    return folder(c[0]) / f"{c[1]}_{c[2]}_s{c[3]}.json"


def build(F, cls, scen, seed, level):
    if level is None:
        return F.build(cls, scen, seed, 512, "td")
    white = F.np.random.default_rng(seed + 50000).standard_normal(512); orig = F.paths_of

    def with_error(sc, pair):
        a, b = orig(sc, pair); m = a[2][:512]
        wrong = m + F.np.linalg.norm(m) * 10 ** (level / 20) / F.np.linalg.norm(white) * white
        assert b is None or (b[1] is a[1] and b[2] is a[2]), sc
        return (a[0], a[1], wrong), None if b is None else (b[0], b[1], wrong)
    with patch.object(F, "paths_of", with_error):
        return F.build(cls, scen, seed, 512, "td")


def run_case(c):
    level, cls, scen, seed = c
    F, C = S.load(512); np = F.np; t0 = time.time()
    off = int(np.random.default_rng(7).permutation(20)[(seed - 200) % 20] * 62.5 / 20)
    F.CB = C.CB = CB = 15 * F.BPS + off
    dd, R, st = build(F, cls, scen, seed, level); X4 = F.p.parse(["c5", "--preset", "final"]).X4; rows = []
    for beta in BETAS:
        s = S.restat(F, st, R, "all", beta)
        for label in RULES:
            ws = {}

            def hook(i, ctx, eb, mu):
                if i - CB in KS:
                    ws[i - CB] = ctx.w.copy()
            rule, sim = F.run_rule(label, dd, R, s, X4, hook=hook)
            row = dict(rule=label, beta=beta, div=int(sim["div"]), div_block=int(sim["n_done"]) if sim["div"] else None)
            tr = [(int(t["block"]), None if t["decide"] is None else int(t["decide"]), t["status"]) for t in getattr(rule, "trials", [])]
            row["trials"] = tr
            if scen != "stat":
                row["J"] = {str(k): v for k, v in C.frozen_anr(dd, {k: ws.get(k) for k in KS}).items()}
            if not sim["div"]:
                e, d = sim["e"], dd["d"]; n0 = CB * F.B
                db = lambda a, b: float(10 * np.log10((e[a:b] @ e[a:b]) / (d[a:b] @ d[a:b])))
                row.update(whole=db(0, len(e)), post1s=db(n0, n0 + F.FS), last=db(len(e) - 5 * F.FS, len(e)))
            rows.append(row)
    return dict(version=VERSION, case=list(c), change_block=CB, rows=rows, seconds=round(time.time() - t0, 1))


def worker(c):
    f = path(c); r = run_case(c)
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(r)); tmp.replace(f)
    return f.name, r["seconds"], [x["div"] for x in r["rows"]]


def run(procs, level):
    from multiprocessing import get_context
    folder(level).mkdir(parents=True, exist_ok=True); js = [c for c in cases(level) if not path(c).exists()]
    total = len(cases(level)); done = total - len(js); t0 = time.time(); div = [0] * 4
    with get_context("spawn").Pool(procs) as pool:
        for n, (name, sec, d) in enumerate(pool.imap_unordered(worker, js), 1):
            div = [a + b for a, b in zip(div, d)]
            msg = f"{folder(level).name}: {done + n}/{total}  {name}  {sec:.0f} s  about {(len(js) - n) * (time.time() - t0) / n / 60:.0f} min left"
            print(msg, div, flush=True); (OUT / "PROGRESS.txt").write_text(msg + "\n")
    print("finished", flush=True)


def check():
    F, C = S.load(512); np = F.np; F.CB = C.CB = 1884
    a, Ra, _ = F.build("G", "RS-far", 200, 512, "td"); b, Rb, _ = build(F, "G", "RS-far", 200, -20)
    m, w = a["hSm_seq"][0][1], b["hSm_seq"][0][1]
    lv = 20 * np.log10(np.linalg.norm(w - m) / np.linalg.norm(m)); assert abs(lv + 20) < 1e-9, lv
    assert np.array_equal(a["hS"], b["hS"]) and np.array_equal(a["d"], b["d"]) and not np.array_equal(a["r"], b["r"])
    assert len(b["hSm_seq"]) == 1 and len(b["hS_seq"]) == 1
    for c in REAL:
        assert np.isfinite(F.excitation(c, 221)).all()
    r = run_case((-20.0, "a145", "RS-far", 200)); print("check ok", round(lv, 6), r["seconds"], "s", [(x["rule"], x["beta"], x["div"], x["J"]) for x in r["rows"]])


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=("check", "run")); a.add_argument("--level", default="none")
    a.add_argument("--procs", type=int, default=8); o = a.parse_args()
    if o.cmd == "check":
        check()
    else:
        run(o.procs, None if o.level == "none" else float(o.level))
