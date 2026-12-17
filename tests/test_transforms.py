import pandas as pd
import pytest

from quantmgmt.signals.transforms import lag


def test_lag_desplaza_un_periodo():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    signal = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0]}, index=idx)

    out = lag(signal, 1)

    assert out.iloc[0].isna().all()
    assert out.loc[idx[1], "A"] == 1.0
    assert out.loc[idx[2], "B"] == 5.0


def test_lag_negativo_falla():
    signal = pd.DataFrame({"A": [1.0, 2.0]})
    with pytest.raises(ValueError):
        lag(signal, -1)