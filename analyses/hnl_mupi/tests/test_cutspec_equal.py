"""``CutSpec(equal=...)`` in the shared selection (``core.selection``)."""
import pandas as pd
import pytest

from cafpybara.core.classes import CutSpec
from cafpybara.core.selection import select


def test_equal_cut():
    df = pd.DataFrame({"n": [0, 1, 2, 3, 2, float("nan")]})
    for cut in (CutSpec("two", accessor=lambda d: d.n, equal=2), CutSpec("two", variable=("n",), equal=2)):
        assert list(select(df, cuts=[cut], check_preprocessed=False).index) == [2, 4]
    zero = CutSpec("none", accessor=lambda d: d.n, equal=0)     # 0 is a real value, not "unset"
    assert list(select(df, cuts=[zero], check_preprocessed=False).index) == [0]


@pytest.mark.parametrize("kw", [dict(min=1), dict(max=3), dict(fn=lambda d: d.n > 0)])
def test_equal_excludes_other_conditions(kw):
    with pytest.raises(ValueError):
        CutSpec("bad", accessor=lambda d: d.n, equal=2, **kw)
