"""HNL truth categories: matched decays outside the FV share the BNB ``nonFV`` category."""
import pandas as pd

from cafpybara.analyses.hnl_mupi import define_signal_hnl, signal_dict


def test_define_signal_hnl_outside_fv():
    cols = pd.MultiIndex.from_tuples([("slc", "tmatch", "idx", ""), ("slc", "prtl", "position", "x"),
                                      ("slc", "prtl", "position", "y"), ("slc", "prtl", "position", "z")])
    df = pd.DataFrame([[0, 100.0, 0.0, 250.0],      # inside
                       [0, 201.0, 0.0, 250.0],      # outside the TPC
                       [0, 2.0, 0.0, 250.0],        # cathode strip
                       [-1, 100.0, 0.0, 250.0]],    # unmatched
                      columns=cols)
    out = define_signal_hnl(df)["signal"].to_numpy()
    assert list(out) == [signal_dict[k] for k in ("hnl", "nonFV", "nonFV", "hnlcosmic")]
