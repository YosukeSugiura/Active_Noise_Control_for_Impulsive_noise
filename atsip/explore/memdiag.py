"""Cause of the stall after a path change: memory of the power average x floor of the relative frame power.

Put next to betasweep.py, whose loader and reference statistics are reused.  No existing file is modified.
  python memdiag.py check                     floor variant at 0.55 = original rule, sample by sample
  python memdiag.py run [--procs 8]           resumable, one JSON per case in out/memdiag/runs/
Fixed: rule P5-early-cap, linear reference spectrum, S-hat 512 taps, design seeds 221-240, change time spread over the
impulse period.  Varied: weight beta of the newest frame, and the floor of g used in the early steps (published 0.55).
The floor of the late step (0.25) is never changed.
"""
import argparse, json, sys, time
import betasweep as S
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "out" / "memdiag" / "runs"
CONF = {"b05": (0.05, 0.55), "b35": (0.35, 0.55), "b05f25": (0.05, 0.25), "b05f10": (0.05, 0.10)}
KS = (8, 16, 32, 64, 128)
SEEDS = tuple(range(221, 241))
VERSION = 1


def cases():
    return [(M, c, s, sd) for sd in SEEDS for M in (512, 1024) for c in ("II300", "a120", "G") for s in ("RS-near", "RS-far")]


def path(c):
    return RUNS / f"M{c[0]}_{c[1]}_{c[2]}_s{c[3]}.json"


def floor_rule(F, floor):
    """P5-early-cap with another floor in the steps on rebuilt frames; same statements as final._CapMixin."""
    np = F.np

    class FloorRule(F.q5.P5):
        def block(s, i, c):
            g0, gm = c.g, s.gmin
            early = s.in_early(i); bg = s.bg; capped = early or bg is not None
            if capped:
                c.g = max(g0, floor); s.gmin = min(gm, floor)
            try:
                mu, dv = super().block(i, c)
            finally:
                c.g, s.gmin = g0, gm
            if capped and not early and dv is not None and c.w_override is None:
                mu = s.late / max(g0, gm); s.tr["mu_app"][-1] = mu
            return mu, dv
    return FloorRule


def run_one(F, dd, Rall, st, X4, floor, hook=None):
    nb = min(len(dd["d"]) // F.B, len(Rall))
    rule = floor_rule(F, floor)(F.q5.config(early_ok=(4, 0.25)), dd, nb, X4)
    rule.frame = F.q4.Frame4(dd, rule)
    F._SF_CACHE[0] = st if hasattr(st, "Fsf") else None
    try:
        return rule, F.simulate(dd, Rall, st, rule, nb=nb, error_frame=rule.frame, hook=hook)
    finally:
        F._SF_CACHE[0] = None


def run_case(c):
    M, cls, scen, seed = c
    F, C = S.load(M); np = F.np; t0 = time.time()
    off = int(np.random.default_rng(7).permutation(20)[(seed - 200) % 20] * 62.5 / 20)
    F.CB = C.CB = CB = 15 * F.BPS + off
    dd, Rall, st = F.build(cls, scen, seed, 512, "td"); assert len(dd["hSm_seq"]) == 1
    X4 = F.p.parse(["c5", "--preset", "final"]).X4; rows = []
    for name, (beta, floor) in CONF.items():
        s = S.restat(F, st, Rall, "all", beta); ws = {}

        def hook(i, ctx, eb, mu):
            if i - CB in KS or i == CB:
                ws[i - CB] = ctx.w.copy()
        rule, sim = run_one(F, dd, Rall, s, X4, floor, hook)
        J = C.frozen_anr(dd, {k: ws.get(k) for k in (0,) + KS})
        row = dict(name=name, beta=beta, floor=floor, div=int(sim["div"]), J={str(k): v for k, v in J.items()},
                   trials=[(int(t["block"]) - CB, None if t["decide"] is None else int(t["decide"]) - CB, t["status"]) for t in rule.trials],
                   g=[round(float(v), 4) for v in s.g[CB:CB + 65]])
        if not sim["div"]:
            e, d = sim["e"], dd["d"]; n0 = CB * F.B
            db = lambda a, b: float(10 * np.log10((e[a:b] @ e[a:b]) / (d[a:b] @ d[a:b])))
            row.update(pre=db(n0 - 5 * F.FS, n0), post1s=db(n0, n0 + F.FS), last=db(len(e) - 5 * F.FS, len(e)))
            t = F.trial_stats(rule, dd); row.update({q: t[q] for q in ("n_trial", "n_confirm", "false_confirm", "missed")})
        rows.append(row)
    return dict(version=VERSION, case=list(c), change_block=CB, rows=rows, seconds=round(time.time() - t0, 1))


def worker(c):
    f = path(c); r = run_case(c)
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(r)); tmp.replace(f)
    return f.name, r["seconds"], sum(x["div"] for x in r["rows"])


def run(procs):
    from multiprocessing import get_context
    RUNS.mkdir(parents=True, exist_ok=True); total = len(cases()); todo = [c for c in cases() if not path(c).exists()]
    done = total - len(todo); t0 = time.time(); n = 0
    for M in (512, 1024):
        js = [c for c in todo if c[0] == M]
        if js:
            with get_context("spawn").Pool(procs) as pool:
                for name, sec, div in pool.imap_unordered(worker, js):
                    n += 1; left = (len(todo) - n) * (time.time() - t0) / n / 60
                    msg = f"{done + n}/{total}  {name}  {sec:.0f} s  div={div}  about {left:.0f} min left"
                    print(msg, flush=True); (RUNS.parent / "PROGRESS.txt").write_text(msg + "\n")
    print("finished", flush=True)


def check(M):
    F, C = S.load(M); np = F.np; F.CB = C.CB = 1884
    dd, Rall, st = F.build("II300", "RS-far", 200, 512, "td"); X4 = F.p.parse(["c5", "--preset", "final"]).X4
    a, sa = F.run_rule("P5-early-cap", dd, Rall, st, X4); b, sb = run_one(F, dd, Rall, st, X4, 0.55)
    assert np.array_equal(sa["e"], sb["e"]) and np.array_equal(sa["w"], sb["w"]) and a.trials == b.trials
    c, sc = run_one(F, dd, Rall, st, X4, 0.10); assert not np.array_equal(sa["w"], sc["w"])
    print(f"check M={M} ok: floor 0.55 equals the original rule; floor 0.10 differs; div {sc['div']}; trials {len(a.trials)}/{len(c.trials)}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=("check", "run")); a.add_argument("--procs", type=int, default=8)
    a.add_argument("--M", type=int, default=0); o = a.parse_args()
    if o.cmd == "run":
        run(o.procs)
    elif o.M:
        check(o.M)
    else:
        import subprocess
        ps = [subprocess.Popen([sys.executable, __file__, "check", "--M", str(M)]) for M in (512, 1024)]
        assert all(p.wait() == 0 for p in ps)
