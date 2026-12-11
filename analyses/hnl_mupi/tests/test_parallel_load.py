"""One download per load, and the event-parallel PFP collapse gives the serial result in the serial order."""
import numpy as np
import pandas as pd
import pytest

from cafpybara.core import io, parallel
from cafpybara.analyses.hnl_mupi.selection.preprocess import collapse_pfp
from frames import frame, neutrino_pfp


def events(n=40):
    """``n`` events with a varying number of slices and tracks (some slices have no track)."""
    rng = np.random.default_rng(1)
    parts = []
    for e in range(n):
        slices = {}
        for s in range(int(rng.integers(1, 4))):
            tracks = [{"pfp.trk.len": float(rng.uniform(5, 100))} for _ in range(int(rng.integers(0, 4)))]
            slices[s] = tracks + [neutrino_pfp(9)]
        f = frame(slices)
        f.index = pd.MultiIndex.from_arrays(
            [[e // 7] * len(f), [e % 7] * len(f), f.index.get_level_values(2), f.index.get_level_values(3)],
            names=f.index.names)
        parts.append(f)
    return pd.concat(parts)


@pytest.mark.parametrize("workers", [2, 3, 8, 100])
def test_parallel_collapse_equals_serial_in_the_same_order(workers):
    df = events()
    df = df.iloc[::-1]                       # an unsorted input order must be kept too
    serial = collapse_pfp(df.copy(), workers=1)
    pd.testing.assert_frame_equal(collapse_pfp(df.copy(), workers=workers), serial)


def test_event_blocks_never_split_an_event():
    df = events()
    blocks = parallel.event_blocks(df.index, 8)
    assert blocks[0][0] == 0 and blocks[-1][1] == len(df)
    assert all(a[1] == b[0] for a, b in zip(blocks, blocks[1:]))
    ev = df.index.droplevel([2, 3])
    assert all(ev[start] != ev[start - 1] for start, _ in blocks[1:])


def test_event_blocks_rejects_scattered_events():
    df = events()
    with pytest.raises(ValueError, match="not consecutive"):
        parallel.event_blocks(pd.concat([df.iloc[1:], df.iloc[:1]]).index, 4)


def test_default_workers(monkeypatch):
    monkeypatch.delenv("CAFPYBARA_WORKERS", raising=False)
    monkeypatch.delenv("JUPYTERHUB_USER", raising=False)
    assert parallel.default_workers() == 1
    monkeypatch.setenv("JUPYTERHUB_USER", "someone")
    assert 1 < parallel.default_workers() <= parallel.EAF_WORKERS
    monkeypatch.setenv("CAFPYBARA_WORKERS", "3")
    assert parallel.default_workers() == 3


def test_a_loader_opens_its_file_once(tmp_path, monkeypatch):
    f = str(tmp_path / "x.df")
    pd.DataFrame({"n_split": [1]}).to_hdf(f, key="split")
    pd.DataFrame({"a": [1, 2]}).to_hdf(f, key="t_0")
    opened = []
    real = io._new_store
    monkeypatch.setattr(io, "_new_store", lambda *a: opened.append(a) or real(*a))

    @io.single_open
    def loader(file):
        return io.get_n_split(file), io.load_dfs(file, ["t"])["t"]

    n, t = loader(f, workers=1)
    assert n == 1 and list(t.a) == [1, 2] and len(opened) == 1
    assert not io._OPEN
    loader(f)
    assert len(opened) == 2


def test_collapse_adds_the_mip_pair():
    f = frame({0: [{"pfp.trk.len": 90.0, "pfp.trk.chi2pid.I2.chi2_muon": 50.0}, {"pfp.trk.len": 60.0},
                   {"pfp.trk.len": 40.0}, neutrino_pfp(9)]})
    out = collapse_pfp(f, workers=1)
    length = lambda g: out[(g, "trk", "len", "", "", "")].iloc[0]
    assert (length("long1"), length("long1_mip"), length("long2_mip")) == (90.0, 60.0, 40.0)


def test_small_samples_use_two_workers_bnb_the_default(monkeypatch):
    from cafpybara.analyses.hnl_mupi.io import loaders
    monkeypatch.delenv("CAFPYBARA_WORKERS", raising=False)
    monkeypatch.setenv("JUPYTERHUB_USER", "someone")
    monkeypatch.setattr(parallel.os, "sched_getaffinity", lambda _: set(range(16)))
    seen = lambda file, **kw: parallel.current_workers()
    small, bnb = loaders._small_sample(io.single_open(seen)), io.single_open(seen)
    monkeypatch.setattr(io, "_new_store", lambda file, mode: __import__("unittest.mock").mock.MagicMock())
    assert (small("f"), bnb("f")) == (2, 8)
    assert small("f", workers=5) == 5
    monkeypatch.setenv("CAFPYBARA_WORKERS", "4")
    assert (small("f"), bnb("f")) == (4, 4)
