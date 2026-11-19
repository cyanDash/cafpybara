# TLE (track-length extension) energy estimator, from Luis Pelegrina's cc1pi analysis

Sources copied unchanged from `luis/lpelegrina_cc1pi_gen2_cal_cte`, `analysis_village/cc1pi/TLExtensionMethod/`:
`Hypfit.cpp`, `Hypfit.h`, `PhysdEdx.h`, and `PhysdEdx.cpp` = his **`PhysdEdxRecalo.cpp`** (renamed, so `Hypfit.h` finds the class): the data and MC dE/dx
resolution (sigma) and peak-shift maps fitted on dE/dx recalculated with the Gen2 calibration constants (`chi2pid.CALO_VARIATIONS["cv"]`). The refit of these maps
reproduced the same numbers (e.g. MC sigma, plane 0, pion: 0.1997, 0.00295, 3.315), so they match the recalo hit dE/dx of `makedf.make_trkhitdf(updatecalo="cv")`.
The plain `PhysdEdx.cpp` of his branch holds the maps for the CAF-stored dE/dx and must not be used with recalo dE/dx.

`Hypfit::GetTLExtensionP(pdg, rr, dE/dx, pitch, best_plane, "all", maps)` returns the momentum [GeV/c] that maximises the normalised likelihood of the hit dE/dx values
against Landau-Vavilov x Gaussian PDFs (`get_conv_function_map(pdg, "shift", 500, use_data)`), scanning an extension of the residual range beyond the visible track end
(up to 250 cm for pions): it recovers the energy of tracks that stopped early, e.g. by a hadronic interaction.

`tle_worker.py` builds (`build`) and runs (`run`) it in a process that loads ROOT before numpy/pandas: ACLiC links a library against every library loaded at compile
time, and a build made inside a numpy process fails to load in a fresh one (libscipy_openblas, libzmq). The Python side is `cafpybara/analyses/hnl_mupi/tle_energy.py`.
