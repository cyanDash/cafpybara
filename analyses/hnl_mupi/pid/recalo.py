"""Hit dE/dx recalculated with the Gen2 calorimetry constants: an emulation of ``makedf.make_trkhitdf(updatecalo="cv")``.

Same steps as ``chi2pid.dedx(gain="SBND", calibrate="SBND", new_calo_params=CALO_VARIATIONS[...])``: dQ/dx = integral / pitch, lifetime and YZ corrections (maps of
the cvmfs ``sbnd_data``), the per-plane gain, then the modified-box inversion with the MC or data constants. Checked against ``chi2pid.dedx`` to 1e-15 on 20k hits per
plane (``examples/hnl_mupi_calo_vanilla_dedx.ipynb``). ``chi2pid`` is imported on first use (it reads the cvmfs calibration files).
"""
from __future__ import annotations

import numpy as np

__all__ = ['recalo_dedx']

WION = 23.6e-6            # makedf.calo.Wion
RHO = 1.38434             # makedf.calo.LAr_density_gmL_sbnd


def _yz_scale(chi2pid, h, is_mc):
    df = chi2pid.SBND_yz_cal_mc_df if is_mc else chi2pid.SBND_yz_cal_data_df
    zed = chi2pid.yz_zbin_sbnd_mc if is_mc else chi2pid.yz_zbin_sbnd_data
    yed = chi2pid.yz_ybin_sbnd_mc if is_mc else chi2pid.yz_ybin_sbnd_data
    import pandas as pd
    zb, yb = np.searchsorted(zed, h.z.to_numpy()) - 1, np.searchsorted(yed, h.y.to_numpy()) - 1
    key = df.set_index(["itpc", "plane", "zbin", "ybin"]).scale
    s = key.reindex(pd.MultiIndex.from_arrays([h.tpc.to_numpy(), h.plane.to_numpy(), zb, yb])).to_numpy()
    s = np.where(s < 1e-3, 1.0, s)          # chi2pid: scale < 1e-3 -> 1
    return np.where(np.isnan(s), 1.0, s)    # outside the map -> 1


def _etau(chi2pid, h, is_mc, par):
    if is_mc:
        return np.full(len(h), par["etau"][0], float)
    iov = np.asarray(chi2pid._etau_iov_sbnd(h.run), dtype=float)
    t = chi2pid.SBND_etau_cal_data_df.set_index("iov")
    e = np.where(h.tpc.to_numpy() == 0, t.etau_E.reindex(iov).to_numpy(), t.etau_W.reindex(iov).to_numpy())
    return np.where(np.isnan(e), np.inf, e)


def recalo_dedx(h, is_mc: bool, variation: str = "cv") -> np.ndarray:
    """dE/dx [MeV/cm] of the hits ``h`` (columns ``integral, pitch, t, y, z, tpc, plane, run, phi, efield``; ``rho`` is the SBND LAr density).

    ``is_mc``: MC or data constants and maps. ``variation``: key of ``chi2pid.CALO_VARIATIONS``.
    """
    from makedf import chi2pid
    par = chi2pid.CALO_VARIATIONS[variation]
    i = 0 if is_mc else 1
    plane = h.plane.to_numpy()
    dqdx = h.integral.to_numpy() / h.pitch.to_numpy()
    tdrift = h.t.to_numpy() / 2000.0 - 0.2
    dqdx = dqdx * np.exp(tdrift / _etau(chi2pid, h, is_mc, par)) * _yz_scale(chi2pid, h, is_mc)
    dqdx = dqdx / np.asarray(par["gains"][i])[plane] / np.asarray(par["c_cal_frac"])[plane]
    alpha, b90, R = par["alpha_emb"][i], par["beta_90"][i], par["R_emb"][i]
    phi = h.phi.to_numpy()
    rho = h.rho.to_numpy() if "rho" in h.columns else RHO
    beta = b90 / np.sqrt(np.sin(phi) ** 2 + np.cos(phi) ** 2 / R ** 2) / (rho * h.efield.to_numpy())
    return (np.exp(dqdx * WION * beta) - alpha) / beta
