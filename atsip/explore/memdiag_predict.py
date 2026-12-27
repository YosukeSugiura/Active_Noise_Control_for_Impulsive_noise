"""Prediction of reconvergence after a path change when the reference contains isolated impulses.  No fitted constant.

Inputs: path responses, impulse positions and size, weight beta of the newest frame, floor f of the relative frame
power g, and the published constants of the rule.  The adaptive filter is never run here.

Theory.  Unit = power of a frame of background noise (N = 2M samples).  An impulse of A standard deviations adds
I = A^2 / N while it is inside the frame.  The average P_n = (1 - beta) P_(n-1) + beta A_n keeps
I C (1 - beta)^k after k blocks, C = 1 - (1 - beta)^(N/B).  An ordinary frame then has g = 1 / (1 + I C (1 - beta)^k),
and the normalised step 1/P x 1/max(g, f) leaves the fraction  theta = g / max(g, f)  of the intended loop gain.
Closed-form stall (theta < 1), counted from the block where the impulse leaves the frame:
    T = (B / fs) ln( I C f / (1 - f) ) / ( -ln(1 - beta) ).
Recursion.  The deviation of the response from its optimum has a deterministic part (gain x_m per lag segment of B
samples) and random energy V.  Per block:
  ordinary frames  x <- sqrt(rho(theta)) x + a theta (share of the error window before the change)
                   V <- rho(theta) V + (1 - rho(theta)) c J_opt
  impulse frames   lags seen in the error window: x <- (1 - KD s theta_imp) x         (an impulse shows each lag directly)
rho and c are properties of the same loop with a stationary white reference (function kernel, computed once per M).
Detector, trial, transfer and guard follow the definition of the rule with expected energies.

  python memdiag_predict.py kernel      out/memdiag/kernel.json
  python memdiag_predict.py predict     out/memdiag/PREDICTION.json, PREDICTION_memdiag.md
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import linalg, signal

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "memdiag"
FS, B, LS = 16000, 128, 512
CB0, NBLK = 1875, 1875 + 129
KS = (8, 16, 32, 64, 128)
SEEDS = tuple(range(221, 241))
SCEN = ("RS-near", "RS-far")
CONF = {"b05": (0.05, 0.55), "b35": (0.35, 0.55), "b05f25": (0.05, 0.25), "b05f10": (0.05, 0.10)}
THETAS = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05)
MU_E, LATE_FLOOR, DELTA = 1.0, 0.25, 0.03


def kernel(M, runs=24, nb=33, seed=5):
    """rho(theta): mean energy contraction per block over the 32-block early phase, up to a -30 dB fall; c(theta): excess / J_opt."""
    N = 2 * M; KD = 2 * B / M; out = {}
    for th in THETAS:
        rng = np.random.default_rng(seed); U = np.zeros(nb); V = []
        for q in range(runs):
            r = rng.standard_normal(N + (nb + 64) * B + M); n = rng.standard_normal(len(r))
            v = rng.standard_normal(M); v /= np.linalg.norm(v); u = np.zeros(M)     # u: noise-only copy
            for i in range(nb + 48):
                s = N + (i + 1) * B; R = np.fft.rfft(r[s - N:s])
                if i < nb:
                    U[i] += v @ v / runs
                for name in ("v", "u"):
                    w = v if name == "v" else u
                    if name == "v" and i >= nb:
                        continue
                    e = np.fft.irfft(R * np.fft.rfft(w, N), N)[M:] + (n[s - M:s] if name == "u" else 0)
                    g = np.fft.irfft(np.conj(R) * np.fft.rfft(np.concatenate([np.zeros(M), e])), N)[:M] / N
                    w -= MU_E * th * KD * g
                if i >= nb + 16:
                    V.append(u @ u)
        k = next((j for j in range(1, nb) if U[j] < 1e-3), nb - 1)
        out[th] = (float((U[k] / U[0]) ** (1 / k)), float(np.mean(V)))
    return out


def interp(tab, th):
    """log-rate is close to proportional to theta: interpolate log(rho)/theta and c."""
    t = np.array(sorted(tab)); lr = np.array([np.log(tab[q][0]) / q for q in t]); c = np.array([tab[q][1] for q in t])
    th = min(max(th, 0.0), 1.0)
    return float(np.exp(th * np.interp(th, t, lr))), float(np.interp(th, t, c))


def paths(k, scen, M):
    z = np.load(HERE / "data" / "paths16" / f"pair_{k:02d}.npz")
    imp = np.zeros(4096); imp[0] = 1
    hp = signal.sosfilt(signal.butter(4, 100.0, "highpass", fs=FS, output="sos"), imp)
    f = lambda h: signal.fftconvolve(np.asarray(h, float), hp)[:4096]
    S, P0, P1 = np.asarray(z["S"], float), f(z["P"]), f(z["P_" + scen[3:]])
    # P and S are scaled by constants in the evaluation; ratios to the primary noise do not depend on them.
    s, sm = f(S), f(S[:LS])
    xc = lambda a, b: signal.correlate(b, a, "full", method="fft")[len(a) - 1:len(a) - 1 + M]      # sum_t a(t) b(t + l)
    row, col = xc(s, sm), xc(sm, s)
    r0 = col[0]
    solve = lambda p: linalg.solve_toeplitz((np.r_[col[0] + 1e-4 * r0, col[1:]], np.r_[col[0] + 1e-4 * r0, row[1:]]), -xc(sm, p))
    w0, w1 = solve(P0), solve(P1); c = lambda w: signal.fftconvolve(s, w)[:4096]
    return dict(h_old=P0 + c(w0), h_opt=P1 + c(w1), q=c(w0 - w1), p1=float(P1 @ P1), sm=sm)


def predict_case(M, scen, seed, beta, floor, tab, amp=300.0):
    N = 2 * M; KD = 2 * B / M; a = KD / 2; tau = M / B; S = M // B
    mu_l = 2 * DELTA / (a * (tau + 2 * DELTA * M / B))
    q_ = paths(seed % 8 + 1, scen, M)
    off = int(np.random.default_rng(7).permutation(20)[(seed - 200) % 20] * 62.5 / 20)
    CB = CB0 + off; n0 = CB * B
    rng = np.random.default_rng(10_000 + seed); k = np.arange(1, 60)                  # impulse positions of the generator
    pos = np.round((0.5 * k + rng.uniform(-0.1, 0.1, len(k))) * FS).astype(int) if amp else np.zeros(0, int)
    A2 = amp ** 2
    cum = lambda h: np.concatenate([[0.0], np.cumsum(h ** 2)])
    Lh = 4096; part = lambda C, lo, hi: C[np.clip(hi, 0, Lh)] - C[np.clip(lo, 0, Lh)]
    Cs = cum(q_["sm"]); es = Cs[-1]; Co = cum(q_["h_old"]); J_old = Co[-1]
    qv, ho = q_["q"], q_["h_opt"]; J_opt = float(ho @ ho); U0 = float(qv @ qv)
    seg = np.minimum(np.arange(Lh) // B, 4 * S)                                        # lag segments
    nseg = 4 * S + 1
    en = lambda st: float(np.sum((ho + st["x"][seg] * qv) ** 2) + st["V"])
    old_x = np.ones(nseg)
    fg = dict(x=old_x.copy(), V=DELTA * J_old); bg = None; cache = {}

    def resp(st):
        key = (st["x"].tobytes(), st["V"])
        if key not in cache:
            cache.clear(); cache[key] = cum(ho + st["x"][seg] * qv)
        return cache[key]

    def e_energy(lo, hi, st):
        """Expected error energy on [lo, hi) for the coefficients st (the old optimum before the change)."""
        t = 0.0
        for x0, x1, C, V in ((lo, min(hi, n0), Co, DELTA * J_old), (max(lo, n0), hi, resp(st), st["V"])):
            if x1 > x0:
                t += (x1 - x0) * (C[-1] + V)
                for p in pos[(pos < x1) & (pos > x0 - Lh)]:
                    t += A2 * (part(C, x0 - p, x1 - p) + V * max(0, min(x1 - p, M) - max(x0 - p, 0)) / M)
        return t

    def adapt(st, i, s, fl, th_b, th_i, early):
        """One update of the state st at block i with internal step s."""
        end = (i + 1) * B; phi = min(1.0, max(0.0, (end - n0) / M))
        if early:
            rho, c = interp(tab, s * th_b)
        else:
            rho, c = (1 - a * s * th_b) ** 2, DELTA
        st["x"] = np.sqrt(rho) * st["x"] + (1 - np.sqrt(rho)) * (1 - phi)
        st["V"] = rho * st["V"] + (1 - rho) * c * J_opt
        if th_i > 0:
            for p in pos[(pos < end) & (pos >= end - N)]:
                lo, hi = max(end - M - p, 0), end - p                                  # lags seen in the error window
                m = np.arange(nseg) * B
                cov = np.clip(np.minimum(hi, m + B) - np.maximum(lo, m), 0, B) / B
                cov[M // B + 1:] = 0
                tgt = np.where(p + m + B / 2 < n0, 1.0, 0.0)
                st["x"] = st["x"] - min(KD * s * th_i, 1.0) * cov * (st["x"] - tgt)
                st["V"] *= 1 - (1 - (1 - min(KD * s * th_i, 1.0)) ** 2) * float(cov[:S].mean())

    P = None; zbar = None; last = None; count = 0; until = 0; J = {}; log = []; gs = []; start = 200
    for i in range(start, CB + max(KS) + 1):
        if i - CB in KS:
            J[i - CB] = 10 * np.log10(en(fg) / q_["p1"])
        end = (i + 1) * B
        Ai = sum(A2 / N * part(Cs, max(end - N - p, 0), end - p) / es for p in pos[(pos < end) & (pos > end - N - Lh)])
        Ab = 1.0; A = Ab + Ai
        P = A if P is None else (1 - beta) * P + beta * A
        g = A / P; gs.append(g)
        early = i < until
        th = lambda fl: (Ab / P / max(g, fl), Ai / P / max(g, fl))
        busy = bg is not None; transfer = False
        if busy:
            kk = i - bg["block"]; dec = None
            if kk >= 2:
                r = e_energy(end - B, end, bg["st"]) / e_energy(end - B, end, fg)
                dec = "abort" if r > 4 else "confirmed" if kk >= 4 and r <= 0.25 else None
                if dec is None and kk >= 16:
                    dec = "confirmed" if r <= 0.5 else "rollback"
            if dec is None:
                adapt(bg["st"], i, MU_E, floor, *th(floor), True)
            else:
                log.append((bg["block"] - CB, i - CB, dec))
                if dec == "confirmed":
                    transfer = True; new = bg["st"]; until = i + 1 + max(0, 32 - kk)
                bg = None
        ze = e_energy(end - M, end, fg)
        zr = 2 * M * es + sum(A2 * part(Cs, max(end - N - p, 0), end - p) for p in pos[(pos < end) & (pos > end - N - Lh)])
        z = ze / zr; ref = zbar
        zbar_new = z if ref is None else 0.95 * ref + 0.05 * z
        guard = last is not None and i - last < 64
        trig = not guard and ref is not None and z > 4 * ref
        count = count + 1 if trig else 0
        fired = count >= 2
        if fired:
            count = 0; last = i
        zbar = ref if (fired or guard) and ref is not None else zbar_new
        if fired and not busy:
            bg = dict(block=i, st=dict(x=fg["x"].copy(), V=fg["V"]))
        if transfer:
            fg = new
        elif i >= CB:
            adapt(fg, i, MU_E if early else mu_l, floor, *th(floor if early else LATE_FLOOR), early)
    return dict(J=J, trials=log, g_after=gs[CB - start:CB - start + 65])


def stall(beta, f, M, amp=300.0):
    I = amp ** 2 / (2 * M); C = 1 - (1 - beta) ** (2 * M // B); q = I * C * f / (1 - f)
    return max(0.0, np.log(q) / -np.log(1 - beta)) if q > 0 else 0.0


def main_kernel():
    OUT.mkdir(parents=True, exist_ok=True)
    from multiprocessing import Pool
    with Pool(2) as pool:
        K = dict(zip((512, 1024), pool.map(kernel, (512, 1024))))
    (OUT / "kernel.json").write_text(json.dumps({str(M): {str(t): v for t, v in k.items()} for M, k in K.items()}, indent=1))
    for M, k in K.items():
        print(M, {t: (round(10 * np.log10(v[0]), 3), round(v[1], 3)) for t, v in k.items()}, "(dB per block, excess / J_opt)")


def job(a):
    M, name, amp, scen, seed, tab = a
    return a[:5], predict_case(M, scen, seed, *CONF[name], tab, amp)


def main_predict(seeds=SEEDS, write=True):
    from multiprocessing import Pool
    raw = json.loads((OUT / "kernel.json").read_text()); tabs = {int(M): {float(t): v for t, v in k.items()} for M, k in raw.items()}
    todo = [(M, n, amp, sc, sd, tabs[M]) for amp in (300.0, 0.0) for M in (512, 1024) for n in CONF for sc in SCEN for sd in seeds]
    with Pool(8) as pool:
        res = pool.map(job, todo, chunksize=8)
    L = ["# Prediction (written before the runs)", "", "Median over 20 seeds x 2 scenarios of the predicted J [dB]; no fitted constant.", "",
         "| input | M | condition | beta | floor | stall T [blocks] | stall T [s] | " + " | ".join(f"J{k}" for k in KS) + " | trials confirmed / other within 1 s |", "|---|---:|---|---:|---:|---:|---:|" + "---:|" * len(KS) + "---|"]
    table = {}
    for amp in (300.0, 0.0):
        for M in (512, 1024):
            for n, (b, f) in CONF.items():
                r = [v for k, v in res if k[0] == M and k[1] == n and k[2] == amp]
                med = {k: float(np.median([x["J"][k] for x in r])) for k in KS}
                T = stall(b, f, M, amp) if amp else 0.0
                ok = sum(any(t[0] >= 0 and t[2] == "confirmed" for t in x["trials"]) for x in r)
                bad = sum(sum(t[0] >= 0 and t[2] != "confirmed" for t in x["trials"]) for x in r)
                table[f"{'II300' if amp else 'G'}|{M}|{n}"] = dict(median=med, stall_blocks=T)
                L.append(f"| {'II300' if amp else 'G'} | {M} | {n} | {b:g} | {f:g} | {T:.1f} | {T * B / FS:.3f} | " + " | ".join(f"{med[k]:.2f}" for k in KS) + f" | {ok}/{len(r)}, {bad} |")
    print("\n".join(L))
    if write:
        (OUT / "PREDICTION.json").write_text(json.dumps(dict(table=table, runs=[dict(case=list(k), J=v["J"], trials=v["trials"]) for k, v in res]), default=int))
        (HERE / "PREDICTION_memdiag.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return table, res


if __name__ == "__main__":
    {"kernel": main_kernel, "predict": main_predict}[sys.argv[1]]()
