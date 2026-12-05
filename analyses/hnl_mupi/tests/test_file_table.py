import pandas as pd
import pytest

from cafpybara.analyses.hnl_mupi.io import survivors as sv


@pytest.fixture
def setup(tmp_path):
    lst = tmp_path / 'urls.txt'
    lst.write_text('a\nb\n')
    return lst, tmp_path / 't.csv'


def test_missing_table_raises_and_is_not_built(setup):
    with pytest.raises(FileNotFoundError, match='build_hnl_file_table'):
        sv.hnl_file_table(*map(str, setup))
    assert not setup[1].exists()


def test_load_partial_and_wrong_list(setup):
    lst, csv = setup
    csv.write_text('url,cluster,proc\na,1,0\nb,2,0\n')
    assert len(sv.hnl_file_table(str(lst), str(csv))) == 2
    lst.write_text('a\nb\nc\n')
    assert len(sv.hnl_file_table(str(lst), str(csv))) == 2
    lst.write_text('a\nc\n')
    with pytest.raises(ValueError):
        sv.hnl_file_table(str(lst), str(csv))


def test_attach_missing_or_repeated_key_raises():
    table = pd.DataFrame({'url': ['a', 'b', 'c'], 'cluster': [1, 2, 2], 'proc': [0, 0, 0]})
    ok = sv.attach_hnl_files(pd.DataFrame({'cluster': [1], 'proc': [0]}), table)
    assert list(ok.url) == ['a']
    with pytest.raises(FileNotFoundError, match='file not found'):
        sv.attach_hnl_files(pd.DataFrame({'cluster': [1, 9], 'proc': [0, 0]}), table)
    with pytest.raises(ValueError, match='not unique'):
        sv.attach_hnl_files(pd.DataFrame({'cluster': [2], 'proc': [0]}), table)
