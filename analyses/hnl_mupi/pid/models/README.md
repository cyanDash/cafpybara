# PID BDT models (from Luis Pelegrina's cc1pi analysis)

Source: `luis/lpelegrina_cc1pi_gen2_cal_cte`, `analysis_village/cc1pi/BDTs/` (cafpyana fork), copied unchanged.
scikit-learn `Pipeline([GradientBoostingClassifier])`, loaded with sklearn 1.7.2.

| file | added (his history) | signal / background | inputs (in this order) |
|---|---|---|---|
| `bdtg_model_muon_pion_recalo.pkl` | 2026-10-28 | muon / pion | `chi2_muon`, `chi2_proton` (best plane, recalo), `chi2_exp_pol`, `scatter_angle_ratio`, `max_daughter_hits` |
| `bdtg_model_muon_pion_gen1_recalo.pkl` | 2026-10-29 | muon / pion | same |
| `bdtg_model_proton_recalo.pkl` | 2026-10-28 | muon or pion / proton | `chi2_muon`, `chi2_proton`, `chi2_exp_pol`, `frac50` |

Trained on CC1pi numu MC with MIP-like pre-cuts (muon/pion: `chi2_mu < 20`, `chi2_p > 80`, length > 10 cm), tracks > 3 cm with trackScore > 0.5, start < 10 cm from the
vertex, not exiting. Not trained on HNL kinematics: validate on truth before using as a cut (`examples/hnl_mupi_pid_bdt_validation.ipynb`).
The score is the raw `decision_function`; invalid inputs (NaN or negative) give -999 (as in his `add_bdt_score`).
