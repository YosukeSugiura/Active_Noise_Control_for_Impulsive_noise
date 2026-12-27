"""Does the memory of the power average stall reconvergence after an impulse?  (diagnosis, design seeds only)

Put this file in atsip/explore/ and run it there.  No repository file is modified.
  python betasweep.py check                          short self-test
  python betasweep.py run  [--procs 8] [--stage 1|2]  resumable, one JSON per case in out/betasweep/
  python betasweep.py report                         RESULTS_betasweep.md (works on partial results)

Fixed for every run: linear reference spectrum (rmode "td"), S-hat 512 taps, change time spread over the 0.5 s
impulse period, seeds 201-220.  Varied: weight beta of the newest frame in the reference power average, either in the
whole spectrum ("all") or only in its level, the spectral shape keeping beta = 0.05 ("level").
Stage 1: M = 512, 1024; G, a145, a120, II300; RS-near, RS-far.   Stage 2: II300 with RT scaled and II100, M = 512.
"""
import argparse, json, os, sys, time, types
from pathlib import Path
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "betasweep"
VERSION = 1
BETAS = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0)
CONFIGS = [("all", 0.05)] + [(m, b) for m in ("all", "level") for b in BETAS[1:]]
RULES = ("P5-early-cap", "TP-always-cap")
KS = (8, 16, 32, 64, 128)                       # blocks of 8 ms after the change
SEEDS = tuple(range(201, 221))         # 200 was used to test this script
SCEN = ("RS-near", "RS-far")
RT0 = 0.26                                      # reverberation time of the measured paths [s]


def cases(stage):
    if stage == 1:
        return [(M, c, s, sd, RT0) for sd in SEEDS for M in (512, 1024) for c in ("G", "a145", "a120", "II300") for s in SCEN]
    return ([(512, "II300", s, sd, rt) for sd in SEEDS for rt in (0.13, 0.39) for s in SCEN]
            + [(512, "II100", s, sd, RT0) for sd in SEEDS for s in SCEN])


def path(c):
    M, cls, scen, seed, rt = c
    return OUT / f"M{M}_{cls}_{scen}_s{seed}_rt{rt:g}.json"


def load(M):
    """Import the simulator with M control taps (N = 2M).  One process = one M."""
    if "oracle" not in sys.modules:
        base = HERE / "theory" / "closedform"
        for d in (HERE, base, HERE.parent / "oracle"):
            sys.path.insert(0, str(d))
        # The filter length is a constant of the simulator and the default path is padded to it: replace both.
        for name, f, old, new in (
                ("oracle", HERE.parent / "oracle" / "oracle.py", "FS, M, N, B = 16000, 512, 1024, 128", f"FS, M, N, B = 16000, {M}, {2 * M}, 128"),
                ("base", base / "base.py", 'primary_ir.dat",ndmin=1),512)', f'primary_ir.dat",ndmin=1),{M})')):
            src = f.read_text(); assert src.count(old) == 1, f
            mod = types.ModuleType(name); mod.__file__ = str(f); sys.modules[name] = mod
            exec(compile(src.replace(old, new), str(f), "exec"), mod.__dict__)
    import final2, final as F, coef as C
    final2.configure()
    assert (F.M, F.N, C.F.M) == (M, 2 * M, M), (F.M, F.N)
    return F, C


def restat(F, st, Rall, mode, beta):
    """Copy of the reference statistics with another weight of the newest frame."""
    import copy
    np = F.np; A = np.abs(Rall) ** 2
    s = copy.copy(st)
    if (mode, beta) != ("all", 0.05):
        if mode == "all":
            Srr = np.empty_like(A); Srr[0] = A[0]
            for i in range(1, len(A)):
                Srr[i] = (1 - beta) * Srr[i - 1] + beta * A[i]
            s.Srr = Srr; s.Pbar = Srr.mean(1)
        else:
            a = A.mean(1); P = np.empty(len(a)); P[0] = a[0]
            for i in range(1, len(a)):
                P[i] = (1 - beta) * P[i - 1] + beta * a[i]
            s.Srr = st.Srr * np.divide(P, st.Pbar, out=np.ones_like(P), where=st.Pbar > 0)[:, None]; s.Pbar = P
        a = A.mean(1); s.g_zero = (a == 0) & (s.Pbar == 0)
        s.g = np.divide(a, s.Pbar, out=np.ones_like(a), where=~s.g_zero)
    s.Fsf = np.array([F.sf_factor(s.Srr[i], s.Pbar[i], s.eps[i], F.SF_EPS) for i in range(len(A))])
    return s


def run_case(c, configs=CONFIGS, rules=RULES, seconds=None):
    M, cls, scen, seed, rt = c
    F, C = load(M); np = F.np; t0 = time.time()
    # Change time: the 20 seeds cover one 0.5 s impulse period (62.5 blocks) evenly, in shuffled order.
    off = int(np.random.default_rng(7).permutation(20)[(seed - 200) % 20] * 62.5 / 20)
    F.CB = C.CB = 15 * F.BPS + off
    lp = run_case.lp = getattr(run_case, "lp", None) or F.load_pair
    ex = run_case.ex = getattr(run_case, "ex", None) or F._excitation

    def pair(k):
        z = lp(k)
        if rt == RT0:
            return z
        n = lambda h: float(np.linalg.norm(h))
        g = {q: h * 10 ** (-3 * np.arange(len(h)) / F.FS * (1 / rt - 1 / RT0)) for q, h in z.items()}
        kp, ks = n(z["P"]) / n(g["P"]), n(z["S"]) / n(g["S"])
        return {q: h * (kp if q.startswith("P") else ks) for q, h in g.items()}
    F.load_pair = pair
    F._excitation = lambda k, s: F.T.impulses(s, 100.0) if k == "II100" else ex(k, s)
    dd, Rall, st = F.build(cls, scen, seed, 512, "td")
    X4 = F.p.parse(["c5", "--preset", "final"]).X4
    timing = {}
    if cls.startswith("II"):                    # distance to the neighbouring impulses, from the generator itself
        rng = np.random.default_rng(10_000 + seed); L = len(dd["d"])
        k = np.arange(1, int(L / F.FS / 0.5)); pos = np.round((0.5 * k + rng.uniform(-0.1, 0.1, len(k))) * F.FS)
        n0 = F.CB * F.B
        timing = dict(since=float((n0 - pos[pos <= n0].max()) / F.FS), until=float((pos[pos > n0].min() - n0) / F.FS))
    want = {F.CB + k: k for k in KS}; rows = []
    for mode, beta in configs:
        s = restat(F, st, Rall, mode, beta)
        for label in rules:
            ws = {}

            def hook(i, ctx, eb, mu):
                if i in want:
                    ws[want[i]] = ctx.w.copy()
            nb = None if seconds is None else int(seconds * F.BPS)
            rule, sim = F.run_rule(label, dd, Rall, s, X4, nb=nb, hook=hook)
            e, d = sim["e"], dd["d"]; n0 = F.CB * F.B; db = lambda a, b: float(10 * np.log10((e[a:b] @ e[a:b]) / (d[a:b] @ d[a:b])))
            J = C.frozen_anr(dd, {k: ws.get(k) for k in KS})
            row = dict(rule=label, mode=mode, beta=beta, div=int(sim["div"]), J={str(k): v for k, v in J.items()})
            if not sim["div"] and nb is None:
                row.update(pre=db(n0 - 5 * F.FS, n0), post64ms=db(n0, n0 + 1024), post1s=db(n0, n0 + F.FS),
                           last=db(len(e) - 5 * F.FS, len(e)))
                t = F.trial_stats(rule, dd); row.update({q: t[q] for q in ("n_trial", "n_confirm", "false_confirm", "missed")})
            rows.append(row)
    return dict(version=VERSION, case=list(c), change_block=F.CB, timing=timing, rows=rows, seconds=round(time.time() - t0, 1))


def worker(c):
    f = path(c); r = run_case(c)
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(r)); tmp.replace(f)
    return f.name, r["seconds"], sum(x["div"] for x in r["rows"])


def run(procs, stage):
    from multiprocessing import get_context
    OUT.mkdir(parents=True, exist_ok=True); todo = [c for c in cases(stage) if not path(c).exists()]
    total = len(cases(stage)); done = total - len(todo); t0 = time.time(); n = 0
    for M in (512, 1024):                       # fresh processes for each M: the size is fixed at import
        js = [c for c in todo if c[0] == M]
        if js:
            with get_context("spawn").Pool(procs) as pool:
                for name, sec, div in pool.imap_unordered(worker, js):
                    n += 1; left = (len(todo) - n) * (time.time() - t0) / n / 60
                    msg = f"stage {stage}: {done + n}/{total}  {name}  {sec:.0f} s  div={div}  about {left:.0f} min left"
                    print(msg, flush=True); (OUT / "PROGRESS.txt").write_text(msg + "\n")
    print("finished", flush=True)


def report():
    import numpy as np
    R = [json.loads(f.read_text()) for f in sorted(OUT.glob("M*.json"))]
    T = {}
    for r in R:
        M, cls, scen, seed, rt = r["case"]
        for x in r["rows"]:
            T[M, cls, rt, x["rule"], x["mode"], x["beta"], scen, seed] = dict(x, **r["timing"])
    rng = np.random.default_rng(1)

    def val(x, k):
        v = None if x["div"] else x["J"].get(k[1:]) if k[0] == "J" else x.get(k)
        return np.nan if v is None else v

    def cell(g, k):
        """Median; paired difference to beta = 0.05 (seed means over the two scenarios) with a 95% bootstrap interval."""
        M, cls, rt, rule, mode, beta = g; v = []; D = {}
        for scen in SCEN:
            for sd in SEEDS:
                a, b = T.get((*g, scen, sd)), T.get((M, cls, rt, rule, "all", 0.05, scen, sd))
                if a and b:
                    v.append(val(a, k)); D.setdefault(sd, []).append(val(a, k) - val(b, k))
        d = np.array([np.nanmean(q) for q in D.values() if np.isfinite(q).any()])
        if not len(d):
            return "—"
        out = f"{np.nanmedian(v):.2f}"
        if (mode, beta) == ("all", 0.05):
            return out
        lo, hi = np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])
        return out + f" ({d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}])"
    keys = ("J8", "J16", "J32", "J64", "post1s", "pre", "last")
    L = ["# 正規化の記憶と再収束（診断）", "", f"完了 {len(R)} 条件。設計用 seed 201–220。値は消音量 [dB]、負が良い。",
         "J8・J16・J32・J64 は変化の 0.06・0.13・0.26・0.51 s 後の係数を固定した値（中央値）。post1s は変化後1秒、pre は変化前5秒、last は最後の5秒の実測。",
         "括弧内は β=0.05 との対応差の平均と 95% 区間（負が改善、2 条件を seed ごとに平均）。発散した実行は値から除き、件数を別に示す。", ""]
    for g in sorted({k[:4] for k in T}):
        M, cls, rt, rule = g
        L += [f"## M={M}、{cls}、残響時間 {rt:g} s、{rule}", "", "| 平均 | β | 発散 | 変化なしの誤移行 | " + " | ".join(keys) + " |", "|---|---:|---:|---:|" + "---|" * len(keys)]
        for mode, beta in CONFIGS:
            xs = [v for k, v in T.items() if k[:6] == (*g, mode, beta)]
            if xs:
                L.append(f"| {mode} | {beta:g} | {sum(x['div'] for x in xs)}/{len(xs)} | {sum(x.get('false_confirm') or 0 for x in xs)} | "
                         + " | ".join(cell((*g, mode, beta), k) for k in keys) + " |")
        if cls.startswith("II"):
            L += ["", "変化の直後 0.13 s 以内に次の1発が来たか（J16 の中央値）", "", "| 平均 | β | 来た | 来ない |", "|---|---:|---|---|"]
            for mode, beta in CONFIGS:
                xs = [v for k, v in T.items() if k[:6] == (*g, mode, beta)]
                q = [[val(x, "J16") for x in xs if (x["until"] <= 0.128) == h] for h in (True, False)]
                L.append(f"| {mode} | {beta:g} | " + " | ".join(f"{np.nanmedian(z):.2f}（{len(z)}）" if np.isfinite(z).any() else "—" for z in q) + " |")
        L.append("")
    (HERE / "RESULTS_betasweep.md").write_text("\n".join(L) + "\n"); print("RESULTS_betasweep.md", len(R), "cases")


def check(M):
    F, C = load(M); np = F.np
    r = run_case((M, "II300", "RS-far", 200, RT0), configs=[("all", 0.05), ("level", 0.35), ("all", 1.0)])
    assert 0 <= r["timing"]["until"] <= 0.7 and 0 <= r["timing"]["since"] <= 0.7, r["timing"]
    dd, Rall, st = F.build("G", "RS-far", 200, 512, "td"); s = restat(F, st, Rall, "all", 0.05 + 1e-12)
    assert np.allclose(s.Srr, st.Srr, rtol=1e-6) and np.allclose(s.g, st.g, rtol=1e-6)     # own average = original
    lv = restat(F, st, Rall, "level", 0.05 + 1e-12); assert np.allclose(lv.Srr, st.Srr, rtol=1e-6)
    x = np.fft.irfft(Rall[500], F.N); e = 500 * F.B + F.B; assert np.allclose(x, dd["r"][e - F.N:e], atol=1e-9)  # linear r
    print(f"check M={M} ok", r["change_block"], r["timing"], r["seconds"], "s")
    for x in r["rows"]:
        print("  ", x["rule"], x["mode"], x["beta"], "div", x["div"], {k: None if v is None else round(v, 1) for k, v in x["J"].items()}, "last", round(x.get("last", float("nan")), 2))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=("check", "run", "report")); a.add_argument("--procs", type=int, default=8)
    a.add_argument("--stage", type=int, default=1, choices=(1, 2)); a.add_argument("--M", type=int, default=0); o = a.parse_args()
    if o.cmd == "check":
        if o.M:
            check(o.M)
        else:
            import subprocess
            for M in (512, 1024):
                subprocess.run([sys.executable, __file__, "check", "--M", str(M)], check=True)
    elif o.cmd == "run":
        run(o.procs, o.stage)
    else:
        report()
