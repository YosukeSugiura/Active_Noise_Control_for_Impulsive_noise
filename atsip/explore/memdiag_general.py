"""The same change of the power average in two block methods without a relative-power correction.

Variants
  coh05, coh35     Freq_FxNLMS_CohVSS; weight of the newest frame in the power that divides the update (0.05 = original).
                   The averages inside the coherence keep 0.05, so only the normalisation changes.
  ffx, ffx05, ffx35  FreqFxLMS; ffx = original (power of the current frame, no average), ffx05 / ffx35 = the scalar
                   power replaced by an average with weight 0.05 / 0.35.
Every variant gets its own step by the published procedure (grid of 7 steps, seeds 10-14, stat and RS-far, change at
15 s, nine noises; fewest divergences, then the best mean level).

  python memdiag_general.py check
  python memdiag_general.py tune [--procs 8]       out/memdiag/general_tune/, TUNE_memdiag.json
  python memdiag_general.py run  [--procs 8]       ten noises x RS-near, RS-far x seeds 221-240
"""
import argparse, json, time
from pathlib import Path
import betasweep as S

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "memdiag"
VARIANTS = {"coh05": ("Freq_FxNLMS_CohVSS", 0.05), "coh35": ("Freq_FxNLMS_CohVSS", 0.35),
            "ffx": ("FreqFxLMS", None), "ffx05": ("FreqFxLMS", 0.05), "ffx35": ("FreqFxLMS", 0.35)}
CLASSES = ("G", "II300", "a145", "a120", "machinegun", "factory1", "destroyerengine", "volvo", "valve", "jackhammer")
SEEDS = tuple(range(221, 241))
KS = (8, 16, 32, 64, 128)


def classes(F):
    from algorithms.algorithms import FreqFxLMS, Freq_FxNLMS_CohVSS, adv
    np = F.np

    def push(s, e, x):
        x = float(x[0]); N, M = s.N, s.M
        s.x2[s.x_head] = x; s.x2[s.x_head + N] = x; s.x_head = adv(s.x_head, N)
        s.e2[s.e_head] = float(e); s.e2[s.e_head + M] = float(e); s.e_head = adv(s.e_head, M)
        s.count += 1
        if s.count < s.BlockSize:
            return None
        s.count = 0
        R = s.Hc * np.fft.rfft(s.x2[s.x_head:s.x_head + N], n=N)
        s.e_pad[:M] = 0.0; s.e_pad[M:] = s.e2[s.e_head:s.e_head + M]
        return R, np.fft.rfft(s.e_pad, n=N)

    class Coh(Freq_FxNLMS_CohVSS):
        """Update of the original with a separate average (weight s.beta) for the normalisation."""
        __aliases__ = ()                              # keep the original method registered under its own name

        def update(s, w, e, r_buf, x_buf, mu):
            z = push(s, e, x_buf)
            if z is None:
                return w, None
            R, E = z; a = s.rg_alpha; A = np.abs(R) ** 2
            s.Sre_ema = (1.0 - a) * s.Sre_ema + a * (R * np.conj(E)); s.Srr_ema = (1.0 - a) * s.Srr_ema + a * A
            s.See_ema = (1.0 - a) * s.See_ema + a * np.abs(E) ** 2
            s.P = (1.0 - s.beta) * s.P + s.beta * A
            c = np.clip(np.abs(s.Sre_ema) ** 2 / (s.Srr_ema * s.See_ema + s.eps), 0.0, 1.0)
            pv = np.clip(s.coh_pivot, s.eps, 1.0 - s.eps)
            low = np.clip((pv - c) / pv, 0.0, 1.0); high = np.clip((c - pv) / (1.0 - pv), 0.0, 1.0)
            m = np.where(c <= pv, 1.0 + (s.mu_scale_max - 1.0) * np.power(low, s.boost_power),
                         1.0 - (1.0 - s.mu_scale_min) * (1.0 - np.exp(-s.coh_gain * np.power(high, s.suppress_power))))
            m = np.clip(m, s.mu_scale_min, s.mu_scale_max)
            nrm = (1.0 - s.grad_norm_mix) * (float(np.mean(s.P)) + s.eps) + s.grad_norm_mix * (s.P + s.eps)
            cw = np.clip(1.0 - s.coh_weight_mix * np.power(high, s.coh_weight_power), s.coh_weight_min, 1.0)
            g = np.fft.irfft((R.conj() * E / nrm) * cw * m, n=s.N); L = min(s.M, len(w))
            np.subtract(w, 2.0 * mu * (s.BlockSize / s.M) * g[:L], out=w[:L])
            return w, None

    class Ffx(FreqFxLMS):
        __aliases__ = ()

        def update(s, w, e, r_buf, x_buf, mu):
            z = push(s, e, x_buf)
            if z is None:
                return w, None
            R, E = z; p = float(np.vdot(R, R).real) / R.size
            s.P = p if s.P is None or s.beta is None else (1.0 - s.beta) * s.P + s.beta * p
            g = np.fft.irfft(R.conj() * E / (s.P + s.eps), n=s.N); L = min(s.M, len(w))
            g[:L] *= mu * s.BlockSize / s.M
            np.subtract(w[:L], g[:L], out=w[:L])
            return w, None
    return Coh, Ffx


def run_variant(F, v, mu, dd, want=None):
    """Published block simulator with the variant installed; want: {update count: label} -> copies of the coefficients."""
    np = F.np; name, beta = VARIANTS[v]; Coh, Ffx = classes(F); orig = F.make_algo; ws = {}; cnt = [0]

    def make(nm, par):
        algo = (Coh if name.endswith("CohVSS") else Ffx)(par); algo.beta = beta
        algo.P = np.zeros(algo.N // 2 + 1) if name.endswith("CohVSS") else None
        upd = algo.update

        class Wrap:                                   # counts block updates; attributes go to the algorithm itself
            def __getattr__(s, k):
                return getattr(algo, k)

            def __setattr__(s, k, val):
                setattr(algo, k, val)

            def update(s, w, e, r, x, m):
                out = upd(w, e, r, x, m); cnt[0] += 1
                if want and cnt[0] in want:
                    ws[want[cnt[0]]] = out[0].copy()
                return out
        return Wrap()
    F.make_algo = make
    try:
        return F.run_baseline_block(name, mu, dict(F.BASE[name][1]), dd), ws
    finally:
        F.make_algo = orig


def grid(F, v):
    mu0 = F.BASE[VARIANTS[v][0]][0]
    return [(f"x{k:g}", mu0 * k) for k in F.TUNE_FACTORS]


def tune_job(c):
    cls, scen, seed = c; f = OUT / "general_tune" / f"{cls}_{scen}_s{seed}.json"
    F, C = S.load(512); F.CB = C.CB = 15 * F.BPS; t0 = time.time(); dd, _, _ = F.build(cls, scen, seed, 512)
    rows = []
    for v in VARIANTS:
        for key, mu in grid(F, v):
            sim, _ = run_variant(F, v, mu, dd); m = F.measures(sim, dd)
            rows.append(dict(variant=v, key=key, mu=mu, cls=cls, div=m["div"], L1_whole=m.get("L1_whole")))
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(rows)); tmp.replace(f)
    return f.name, time.time() - t0, sum(r["div"] for r in rows)


def run_job(c):
    cls, scen, seed = c; f = OUT / "general_run" / f"{cls}_{scen}_s{seed}.json"
    F, C = S.load(512); np = F.np; t0 = time.time()
    off = int(np.random.default_rng(7).permutation(20)[(seed - 200) % 20] * 62.5 / 20); F.CB = C.CB = CB = 15 * F.BPS + off
    dd, _, _ = F.build(cls, scen, seed, 512, "td"); ch = json.loads((HERE / "TUNE_memdiag.json").read_text()); rows = []
    # own = step chosen for the variant; same = step of the variant with weight 0.05 (separates memory from step)
    for v in VARIANTS:
        steps = {"own": ch[v]["mu"]}
        if v in ("coh35", "ffx35"):
            steps["same"] = ch[v[:3] + "05"]["mu"]
        for tag, mu in steps.items():
            sim, ws = run_variant(F, v, mu, dd, {CB + k: k for k in KS})
            row = dict(variant=v, step=tag, mu=mu, div=int(sim["div"]), J={str(k): x for k, x in C.frozen_anr(dd, {k: ws.get(k) for k in KS}).items()})
            if not sim["div"]:
                e, d = sim["e"], dd["d"]; n0 = CB * F.B
                db = lambda a, b: float(10 * np.log10((e[a:b] @ e[a:b]) / (d[a:b] @ d[a:b])))
                row.update(whole=db(0, len(e)), post1s=db(n0, n0 + F.FS), last=db(len(e) - 5 * F.FS, len(e)))
            rows.append(row)
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(dict(case=list(c), change_block=CB, rows=rows))); tmp.replace(f)
    return f.name, time.time() - t0, sum(r["div"] for r in rows)


def choose():
    """Selection rule of final.tune: fewest divergences, then the mean over noises of the mean level."""
    rows = [r for f in sorted((OUT / "general_tune").glob("*.json")) for r in json.loads(f.read_text())]; ch = {}
    for v in VARIANTS:
        cand = []
        for key in dict.fromkeys(r["key"] for r in rows if r["variant"] == v):
            rk = [r for r in rows if r["variant"] == v and r["key"] == key]; per = {}
            for r in rk:
                if not r["div"]:
                    per.setdefault(r["cls"], []).append(r["L1_whole"])
            lv = sum(sum(x) / len(x) for x in per.values()) / len(per) if per else float("inf")
            cand.append((sum(r["div"] for r in rk), lv, key, rk[0]["mu"]))
        b = min(cand); ch[v] = dict(key=b[2], mu=b[3], div=b[0], L1_whole=b[1], grid=[c[:3] for c in cand])
        print(v, {k: ch[v][k] for k in ("key", "mu", "div", "L1_whole")}, "|", " ".join(f"{c[2]}:{c[0]}/{c[1]:.2f}" for c in cand))
    (HERE / "TUNE_memdiag.json").write_text(json.dumps(ch, indent=1))


def pool_run(job, js, sub, procs):
    from multiprocessing import get_context
    (OUT / sub).mkdir(parents=True, exist_ok=True); total = len(js); js = [c for c in js if not (OUT / sub / f"{c[0]}_{c[1]}_s{c[2]}.json").exists()]
    t0 = time.time(); done = total - len(js)
    if js:
        with get_context("spawn").Pool(procs) as pool:
            for n, (name, sec, div) in enumerate(pool.imap_unordered(job, js), 1):
                msg = f"{sub}: {done + n}/{total}  {name}  {sec:.0f} s  div={div}  about {(len(js) - n) * (time.time() - t0) / n / 60:.0f} min left"
                print(msg, flush=True); (OUT / "PROGRESS.txt").write_text(msg + "\n")
    print("finished", sub, flush=True)


def check():
    F, C = S.load(512); np = F.np; F.CB = C.CB = 1875; classes(F)
    from algorithms import algorithms as A          # importable only after load()
    dd, _, _ = F.build("II300", "RS-far", 200, 512, "td")
    for v in ("coh05", "ffx"):
        name = VARIANTS[v][0]; mu = F.BASE[name][0] / 8; t0 = time.time()
        assert A.REG[name.lower()].__module__ == A.__name__, "original method replaced in the registry"
        a = F.run_baseline_block(name, mu, dict(F.BASE[name][1]), dd); b, _ = run_variant(F, v, mu, dd)
        assert np.array_equal(a["e"], b["e"]) and np.array_equal(a["w"], b["w"]), v
        print(f"check {v} ok: equals the original method; {time.time() - t0:.1f} s for two runs")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=("check", "tune", "choose", "run")); a.add_argument("--procs", type=int, default=8); o = a.parse_args()
    if o.cmd == "check":
        check()
    elif o.cmd == "choose":
        choose()
    elif o.cmd == "tune":
        pc = ("G", "a145", "II300") + CLASSES[4:]
        pool_run(tune_job, [(c, s, sd) for sd in (10, 11, 12, 13, 14) for c in pc for s in ("stat", "RS-far")], "general_tune", o.procs); choose()
    else:
        pool_run(run_job, [(c, s, sd) for sd in SEEDS for c in CLASSES for s in ("RS-near", "RS-far")], "general_run", o.procs)
