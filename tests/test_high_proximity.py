import numpy as np
import pandas as pd

from quantmgmt.signals.library import HighProximity


def _precios():
    idx = pd.period_range("2010-01", periods=24, freq="M")
    a = 100 * 1.01 ** np.arange(24)                       # siempre en máximos
    b = np.r_[np.linspace(100, 150, 12), np.linspace(150, 120, 12)]  # sube y cae
    prices = pd.DataFrame({"A": a, "B": b}, index=idx)
    return prices, prices.pct_change()


def test_en_maximos_vale_uno():
    prices, returns = _precios()
    out = HighProximity().compute(prices, returns)
    assert np.allclose(out["A"].dropna(), 1.0)


def test_nunca_mayor_que_uno_y_valor_exacto():
    prices, returns = _precios()
    out = HighProximity().compute(prices, returns)
    assert (out.dropna() <= 1 + 1e-12).all().all()
    assert np.isclose(out["B"].iloc[-1], 120 / 150)


def test_primeros_periodos_sin_datos():
    prices, returns = _precios()
    out = HighProximity(window=12).compute(prices, returns)
    assert out.iloc[:11].isna().all().all()


def test_sin_look_ahead():
    prices, returns = _precios()
    base = HighProximity().compute(prices, returns)
    p2 = prices.copy()
    p2.iloc[-1] *= 10
    mod = HighProximity().compute(p2, p2.pct_change())
    pd.testing.assert_frame_equal(base.iloc[:-1], mod.iloc[:-1])