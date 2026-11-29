"""Folded bunch-phase peak and width, BNB MC vs Run 1 data, and the best fold period.

MC: ``flashTime_calib`` (usual BNB MC calibration). Data: the corrected opflash time put through the full calibration formula with the
corrected-time offsets (``odict_corropflash``), as in ``timing_calibration.ipynb``. Cosmic cuts: |x_vtx| > 5 cm, BCFM score > 0.05,
``crlongtrkdiry`` > -0.5; spill window 0 < calibrated time < 1550 ns.

For each sample and fold period P the script prints: circular mean, circular sigma (from the mean resultant length), the mode,
the FWHM of the folded histogram and a Gaussian fit around the mode. It also scans P and reports the period that maximises the mean
resultant length (the sharpest folded peak).

Usage: python phase_stats.py [--test] [OUT.txt]
"""
import sys
import warnings
warnings.filterwarnings("ignore")
sys.path[:0] = ["/exp/sbnd/app/users/sdas1/cafpyana", "/exp/sbnd/app/users/sdas1"]
import numpy as np
from scipy.optimize import curve_fit
import cafpybara.analyses.hnl_mupi as ana
import cafpybara.core.timing_calibration as tc
from cafpybara.core.preprocess import preprocess_data
from cafpybara.analyses.hnl_mupi import config

TEST = "--test" in sys.argv
OUT = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
P0 = 18.936
c = lambda *p: tuple(p) + ("",) * (6 - len(p))


def corrected_time_into_flashtime(df):
    df = preprocess_data(df)
    df[c("slc", "barycenterFM", "flashTime")] = df[c("slc", "correctedOpFlash", "OpFlashT0Corrected")].to_numpy()
    return df


def cut_times(df):
    sel = ((df[c("slc", "vertex", "x")].abs() > 5) & (df[c("slc", "barycenterFM", "score")] > 0.05)
           & (df[c("slc", "nuid", "crlongtrkdiry")] > -0.5)).to_numpy().ravel()
    t = df.loc[sel, c("slc", "barycenterFM", "flashTime_calib")].to_numpy(float).ravel()
    t = t[np.isfinite(t) & (t > 0) & (t < 1550)]
    return t


def circ(t, P):
    """Circular mean (in [0, P)), circular sigma and mean resultant length R of the phase of t at fold period P."""
    th = 2 * np.pi * t / P
    C, S = np.cos(th).mean(), np.sin(th).mean()
    R = np.hypot(C, S)
    return (np.arctan2(S, C) * P / (2 * np.pi)) % P, P / (2 * np.pi) * np.sqrt(-2 * np.log(R)), R


def hist_stats(t, P, bin_=0.25):
    ph = t % P
    e = np.arange(0, P + bin_ / 2, bin_)
    h = np.histogram(ph, e)[0].astype(float)
    ctr = 0.5 * (e[1:] + e[:-1])
    sm = np.convolve(np.r_[h[-1], h, h[0]], np.ones(3) / 3, "valid")
    i0 = int(np.argmax(sm)); mode = ctr[i0]; half = sm[i0] / 2
    n = len(h)
    def walk(step):
        i = i0
        for k in range(1, n):
            j = (i0 + step * k) % n
            if sm[j] < half:
                jp = (i0 + step * (k - 1)) % n
                return k - 1 + (sm[jp] - half) / (sm[jp] - sm[j])
        return np.nan
    fwhm = (walk(+1) + walk(-1)) * bin_
    # Gaussian fit within +-5 ns of the mode (phase unwrapped around the mode)
    d = (ph - mode + P / 2) % P - P / 2
    m = np.abs(d) < 5
    hh, ee = np.histogram(d[m], np.arange(-5, 5 + bin_ / 2, bin_))
    xx = 0.5 * (ee[1:] + ee[:-1])
    try:
        pop, cov = curve_fit(lambda x, a, mu, s: a * np.exp(-0.5 * ((x - mu) / s) ** 2), xx, hh, p0=[hh.max(), 0, 2.5], sigma=np.sqrt(np.maximum(hh, 1)))
        gmu, gmu_err, gs = mode + pop[1], np.sqrt(cov[1, 1]), abs(pop[2])
    except Exception:
        gmu = gmu_err = gs = np.nan
    return mode, fwhm, gmu, gmu_err, gs


def report(name, t, P, lines):
    mu, sig, R = circ(t, P)
    mode, fwhm, gmu, gmu_err, gs = hist_stats(t, P)
    err = sig / np.sqrt(len(t))
    lines.append(f"{name:34s} N={len(t):7d} P={P:.3f}  circ mean {mu:6.2f} +- {err:.2f}  circ sigma {sig:5.2f}  R {R:.3f} | mode {mode:6.2f}  FWHM {fwhm:5.2f}  gauss mu {gmu:6.2f} +- {gmu_err:.2f} sigma {gs:5.2f}")
    return mu, mode, gmu


def best_period(t, lo=18.920, hi=18.950, step=0.0005):
    Ps = np.arange(lo, hi + step / 2, step)
    R = np.array([circ(t, P)[2] for P in Ps])
    return Ps[int(np.argmax(R))], R.max(), Ps, R


def main():
    paths = config.sample_paths((300,), test=TEST)
    if TEST:
        url = lambda p: p
    else:
        ana.ensure_token(min_hours=0.5); url = ana.xrootd_url
    mc, _, _ = ana.load_mc(url(paths["bnb"]), preprocess_fn=ana.preprocess_mcbnb_pfp, pidfeat=False)
    t_mc = cut_times(ana.collapse_pfp(mc)); del mc
    dt, _, _ = ana.load_data(url(paths["data"]), onbeam=True, pidfeat=False,
                             preprocess_fn=lambda d: ana.preprocess_databnb_pfp(corrected_time_into_flashtime(d), frame_applied=True, odict=tc.odict_corropflash))
    t_dt = cut_times(ana.collapse_pfp(dt)); del dt

    lines = [f"TEST={TEST}   spill window 0-1550 ns after the cosmic cuts"]
    report("MC BNB, flashTime_calib", t_mc, P0, lines)
    mu_d, mode_d, g_d = report("data, full formula + corr. offset", t_dt, P0, lines)
    report("data, fold at its pdict 1ac period", t_dt, float(tc.pdict["1ac"]), lines)
    bp_d, bR_d, _, _ = best_period(t_dt); bp_m, bR_m, _, _ = best_period(t_mc)
    lines.append(f"best fold period (max resultant length): data {bp_d:.4f} (R {bR_d:.3f}), MC {bp_m:.4f} (R {bR_m:.3f})")
    report("data at its best period", t_dt, bp_d, lines)
    report("MC at its best period", t_mc, bp_m, lines)
    mu_m = circ(t_mc, P0)[0]
    lines.append(f"data - MC circular mean at {P0}: {((mu_d - mu_m + P0 / 2) % P0) - P0 / 2:+.2f} ns")
    txt = "\n".join(lines)
    print(txt)
    if OUT:
        open(OUT, "w").write(txt + "\n")


main()
