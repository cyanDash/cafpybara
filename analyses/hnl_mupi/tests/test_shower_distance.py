"""A shower counts as primary only if it starts within ``shw_max_dist_vtx`` of the reco vertex."""
import pandas as pd

from cafpybara.analyses.hnl_mupi.selection.preprocess import PFP_CUTS, pfp_flags


def test_primary_shower_needs_to_start_near_the_vertex():
    n = 2
    feat = pd.DataFrame(dict(nu_d=[True] * n, ts=[0.2] * n, valid=[True] * n, len=[20.0] * n, dist=[49.0, 51.0], chi2mu=[1.0] * n,
                             chi2p=[200.0] * n, shw_e=[0.2] * n, edge=[50.0] * n, cathode=[False] * n, highyz=[False] * n,
                             vis=[0.2] * n, nchild=[0] * n))
    assert PFP_CUTS["shw_max_dist_vtx"] == 50
    assert list(pfp_flags(feat).n_shw) == [True, False]
    assert list(pfp_flags(feat, shw_max_dist_vtx=1e9).n_shw) == [True, True]
