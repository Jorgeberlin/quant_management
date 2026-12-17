import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.library import LowVolatility, Momentum12_1, ShortTermReversal, TrendMA


@pytest.fixture
def precios():
    idx = pd.period_range("2010-01", periods=24, freq="M")
    # A sube un 1% al mes, B baja un 1% al mes
    a = 100 * 1.01 ** np.arange(24)
    b = 100 * 0.99 ** np.arange(24)
    prices = pd.DataFrame({"A": a, "B": b}, index=idx)
    return prices, prices.pct_change()


@pytest.mark.parametrize("cls", [Momentum12_1, ShortTermReversal, LowVolatility, TrendMA])
def test_forma_y_columnas(cls, precios):
    prices, returns = precios
    out = cls().compute(prices, returns)
    assert out.shape == prices.shape
    assert list(out.columns) == list(prices.columns)


def test_momentum_valor_exacto(precios):
    prices, returns = precios
    out = Momentum12_1().compute(prices, returns)
    assert np.isclose(out["A"].iloc[12], 1.01**11 - 1)
    assert out.iloc[:12].isna().all().all()


def test_orientacion(precios):
    prices, returns = precios
    t = prices.index[-1]
    assert Momentum12_1().compute(prices, returns).loc[t, "A"] > 0
    assert ShortTermReversal().compute(prices, returns).loc[t, "A"] < 0
    assert TrendMA().compute(prices, returns).loc[t, "A"] > 0


def test_sin_look_ahead(precios):
    """Cambiar el último precio no puede alterar la señal en fechas anteriores."""
    prices, returns = precios
    for cls in [Momentum12_1, ShortTermReversal, LowVolatility, TrendMA]:
        base = cls().compute(prices, returns)
        p2 = prices.copy()
        p2.iloc[-1] *= 10
        mod = cls().compute(p2, p2.pct_change())
        pd.testing.assert_frame_equal(base.iloc[:-1], mod.iloc[:-1])