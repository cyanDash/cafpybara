"""HNL mu-pi signal categories, truth categorisation and cut sequence.

Truth is used only to colour plots and tune thresholds; every cut in
:data:`DEFAULT_CUTS` uses reco columns only.
"""

import numpy as np
import pandas as pd

from ....core.classes import CutSpec

__all__ = [
    'signal_categories', 'signal_dict', 'background_categories', 'hnl_categories',
    'FLASH_TIME_WINDOW', 'DEFAULT_CUTS', 'TRACK_CUTS', 'ALL_CUTS', 'OPEN_ANGLE_MAX', 'track_cuts', 'in_fv', 'define_signal', 'define_signal_hnl', 'hnl_out_fv',
    'HNL_DISPLAY_SCALE', 'hnl_label', 'CUT_SHORT_LABELS', 'VERTEX_X_MIN', 'bdt_preselection',
]


# ---------------------------------------------------------------------------
# Signal/background category definitions
# ---------------------------------------------------------------------------

# Dict order is the stacking order, bottom to top. Colours are Okabe-Ito,
# the same as the selection notebook.
signal_categories = {
    "cosmic":    {"value": 8,  "label": r"Cosmic (no $\nu$ match)",     "color": "#8C8C8C"},
    "nonFV":     {"value": 7,  "label": "True vertex outside FV",          "color": "#F2E640"},
    "NC":        {"value": 6,  "label": "NC",                            "color": "#E69900"},
    "CCQE":      {"value": 1,  "label": "CC QE",                         "color": "#0073B3"},
    "CC2p2h":    {"value": 2,  "label": "CC 2p2h",                       "color": "#59B3E6"},
    "CCRES":     {"value": 3,  "label": "CC RES",                        "color": "#009980"},
    "CCDIS":     {"value": 4,  "label": "CC DIS",                        "color": "#CC4D00"},
    "CCCOH":     {"value": 11, "label": "CC COH",                        "color": "#B30059"},
    "CCother":   {"value": 5,  "label": "CC other",                      "color": "#CC99B3"},
    "offbeam":   {"value": 9,  "label": "Offbeam",                       "color": "#D0D2D4"},
    "hnl":       {"value": 0,  "label": "HNL",                           "color": "#000000"},
    "hnlcosmic": {"value": 10, "label": "HNL cosmic",                    "color": "#131E29"},
}
signal_dict = {k: v["value"] for k, v in signal_categories.items()}

background_categories = {k: v for k, v in signal_categories.items()
                         if k not in ("hnl", "hnlcosmic", "offbeam")}
hnl_categories = {"hnl": signal_categories["hnl"]}

# Factor the HNL rate is multiplied by on plots, per mass in MeV. The rate goes
# as |U_mu4|^4 (production and decay), so the legend's |U|^2 is the simulated
# value times sqrt(scale).
HNL_DISPLAY_SCALE = {300: 1, 365: 1}


def hnl_label(mass, simU, scale=1.0):
    """Legend label for an HNL line drawn at ``scale`` times the simulated rate."""
    from ....core.utils import sci_notation
    return (f"{mass} MeV HNL " + r"$\mu\pi$" + "\n"
            + r"|U$_{\mu 4}$|$^2$ = " + str(sci_notation(simU * np.sqrt(scale), 2, 2)))


# ---------------------------------------------------------------------------
# Truth categorisation
# ---------------------------------------------------------------------------

def in_fv(x, y, z):
    """Same box as makedf.util.InFV(det='SBND') used by the cafpyana preselection: 5 < |x| < 195 (the cathode strip is excluded),
    |y| < 190, 10 < z < 450 cm."""
    return (np.abs(x) > 5) & (np.abs(x) < 195) & (y > -190) & (y < 190) & (z > 10) & (z < 450)


def define_signal(indf: pd.DataFrame) -> pd.DataFrame:
    """BNB nu + cosmics: stamp ``signal`` from the truth-matched neutrino."""
    s = indf.slc
    matched = (s.tmatch.idx >= 0).to_numpy()
    pos = s.truth.position
    infv = in_fv(pos.x, pos.y, pos.z).to_numpy()
    iscc = (s.truth.iscc == 1).to_numpy()
    mode = s.truth.genie_mode.to_numpy()
    nu = matched & infv
    cc = nu & iscc

    signal = np.full(len(indf), signal_dict["cosmic"], dtype=np.int16)
    signal[matched & ~infv] = signal_dict["nonFV"]
    signal[nu & ~iscc] = signal_dict["NC"]
    signal[cc] = signal_dict["CCother"]
    signal[cc & (mode == 0)] = signal_dict["CCQE"]
    signal[cc & (mode == 10)] = signal_dict["CC2p2h"]
    signal[cc & (mode == 1)] = signal_dict["CCRES"]
    signal[cc & (mode == 2)] = signal_dict["CCDIS"]
    signal[cc & (mode == 3)] = signal_dict["CCCOH"]
    indf["signal"] = signal
    return indf


def define_signal_hnl(indf: pd.DataFrame) -> pd.DataFrame:
    """MeVPrtl HNL: ``hnl`` if the slice matches an HNL decay inside the FV, ``nonFV`` if the matched decay point
    (``slc.prtl.position``, the generator truth) is outside it (same category and box as BNB neutrinos), else ``hnlcosmic``."""
    matched = (indf.slc.tmatch.idx >= 0).to_numpy()
    pos = indf.slc.prtl.position
    if not np.isfinite(pos.x.to_numpy(float)[matched]).all():
        raise ValueError("matched HNL slice without a true decay position")
    infv = in_fv(pos.x, pos.y, pos.z).to_numpy()
    signal = np.where(infv, signal_dict["hnl"], signal_dict["nonFV"])
    indf["signal"] = np.where(matched, signal, signal_dict["hnlcosmic"]).astype(np.int16)
    return indf


def hnl_out_fv(hnl_df: pd.DataFrame, scale: float) -> pd.DataFrame:
    """The HNL-sample slices of the ``nonFV`` category, ``weights_mc`` times ``scale``, to be appended to a prediction stack
    or background frame. ``scale`` = (POT of that frame's ``weights_mc``) / (HNL generator POT), over any later stack scale."""
    out = hnl_df[hnl_df["signal"].to_numpy().ravel() == signal_dict["nonFV"]].copy()
    out["weights_mc"] = out["weights_mc"].to_numpy(float).ravel() * scale
    return out


# ---------------------------------------------------------------------------
# Cut sequence (applied after the cafpyana preselection)
# ---------------------------------------------------------------------------

# Beam window on the calibrated BCFM flash time [ns], the hnlpi0 window with the
# upper edge raised from 2250 to 3500 ns. HNLs from kaons decaying at rest are
# slow (m365: E = 0.37 GeV, beta ~ 0.17) and arrive up to ~3.6 us; 2250 ns would
# drop 2.1% (weighted) of the m365 signal, 3500 ns drops 0.003%.
FLASH_TIME_WINDOW = (-50.0, 3500.0)

DEFAULT_CUTS = [
    CutSpec("bcfm_score", variable=("slc", "barycenterFM", "score"), min=0.05,
            label="BCFM score > 0.05"),
    CutSpec("flash_time", variable=("slc", "barycenterFM", "flashTime_calib"),
            min=FLASH_TIME_WINDOW[0], max=FLASH_TIME_WINDOW[1],
            label=f"BCFM flash time in ({FLASH_TIME_WINDOW[0]:g}, {FLASH_TIME_WINDOW[1]:g}) ns"),
    CutSpec("crlongtrkdiry", variable=("slc", "nuid", "crlongtrkdiry"), min=-0.5,
            label="CR long-track dir y > -0.5"),
]


# Track cuts, in the analysis order, applied after DEFAULT_CUTS. They cut on the
# per-slice PFP counts of ``preprocess.pfp_counts`` (thresholds: ``preprocess.PFP_CUTS``,
# saved with the interval below in ``thresholds.txt``; see ``thresholds`` and ``tuning``).
# Not yet implemented: the muon/pion separation and the exactly-one-pion veto.
OPEN_ANGLE_MAX = 40.0    # [deg]


def track_cuts(open_angle_max: float = OPEN_ANGLE_MAX, containment_last: bool = False) -> list:
    """The track cuts, with the MIP-pair opening-angle interval ``(0, open_angle_max)``.

    ``containment_last=True`` moves the ``contained`` cut to the end of the sequence: there it
    is the separator of the contained / uncontained split, not a filter, so every other cut
    acts on both categories (see ``selection.split_table``).
    """
    cuts = [
        CutSpec("trk_quality", accessor=lambda df: df.n_good, min=1.5,
                label="n good tracks >= 2 (nu daughter, score, len, vtx dist)"),
        CutSpec("mip", accessor=lambda df: df.n_mip, min=1.5,
                label="n MIP tracks >= 2 (len, chi2 mu/p)"),
        CutSpec("no_shower", accessor=lambda df: df.n_shw, max=0.5,
                label="no primary shower"),
        CutSpec("open_angle", accessor=lambda df: df.mip_open_angle, max=open_angle_max,
                label=f"MIP-pair opening angle < {open_angle_max:g} deg"),
        CutSpec("contained", accessor=lambda df: df.n_uncontained, max=0.5,
                label="all good tracks contained, none in high y-z"),
        CutSpec("no_cathode", accessor=lambda df: df.n_cathode, max=0.5,
                label="no cathode-crossing track"),
        CutSpec("no_michel", accessor=lambda df: df.n_michel, max=0.5,
                label="no Michel-like PFP"),
    ]
    if containment_last:
        cuts = [c for c in cuts if c.name != "contained"] + [c for c in cuts if c.name == "contained"]
    return cuts


TRACK_CUTS = track_cuts()
ALL_CUTS = DEFAULT_CUTS + TRACK_CUTS

# Reco vertex outside the cathode strip (|x| <= 5 cm). The frames were made with the older cafpyana FV
# (-190 < x < 190 cm, cathode included); frames made after cafpyana 1ea219a2 (2026-11-20) already exclude it.
VERTEX_X_MIN = 5.0   # [cm]


def bdt_preselection() -> list:
    """The cuts before the HNL BDT, in order (the per-slice PFP counts come from the load-time thresholds).

    vertex_x -> bcfm_score -> flash_time -> crlongtrkdiry -> no_cathode (no valid neutrino-daughter track
    crossing x = 0: ``n_cathode_trk``, no quality cut) -> no_shower -> trk_quality -> mip -> no_michel.
    The mu/pi assignment (``pid.assign_mupi``) is not a cut: it runs on the survivors. The opening angle,
    |t|, p_T and containment are BDT inputs, not cuts.
    """
    tc = {c.name: c for c in track_cuts()}
    return [
        CutSpec("vertex_x", accessor=lambda df: df.slc.vertex.x.abs(), min=VERTEX_X_MIN,
                label=f"|reco vertex x| > {VERTEX_X_MIN:g} cm"),
        *DEFAULT_CUTS,
        CutSpec("no_cathode", accessor=lambda df: df.n_cathode_trk, max=0.5,
                label="no neutrino-daughter track crossing the cathode"),
        tc["no_shower"], tc["trk_quality"], tc["mip"], tc["no_michel"],
    ]


# Axis labels of the cut-flow plots: the quantity each stage cuts on, no threshold values
# (they differ per mass and change with tuning; they belong in the thresholds table).
CUT_SHORT_LABELS = {
    "preselection": "Preselection",
    "vertex_x": "|x_vtx|",
    "bcfm_score": "BCFM score",
    "flash_time": "Flash time",
    "crlongtrkdiry": "CR long-track dir. y",
    "trk_quality": "Good tracks",
    "mip": "MIP tracks",
    "proton_bdt": "Proton BDT",
    "no_shower": "Shower veto",
    "open_angle": "Opening angle",
    "no_cathode": "Cathode crossing",
    "no_michel": "Michel veto",
    "contained": "Contained",
    "uncontained": "Uncontained",
}
