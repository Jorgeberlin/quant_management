import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.combine import (
    combine_equal_weight,
    combine_ic_weighted,
    ic_weights_expanding,
)


@pytest.fixture
def datos():
    rng = np.random.default_rng(0)
    idx = pd.period_range("2010-01", periods=60, freq="M")
    cols = [f"A{i}" for i in range(30)]
    buena = pd.DataFrame(rng.normal(size=(60, 30)), index=idx, columns=cols)
    ruido = pd.DataFrame(rng.normal(size=(60, 30)), index=idx, columns=cols)
    returns = 0.02 * buena + pd.DataFrame(rng.normal(0, 0.05, (60, 30)), index=idx, columns=cols)
    return {"buena": buena, "ruido": ruido}, returns


def test_equiponderada_estandarizada(datos):
    signals, _ = datos
    comb = combine_equal_weight(signals)
    assert np.allclose(comb.mean(axis=1), 0, atol=1e-12)
    assert np.allclose(comb.std(axis=1, ddof=0), 1)


def test_pesos_sin_look_ahead(datos):
    """El peso en t no puede cambiar si se altera el retorno de t."""
    signals, returns = datos
    w = ic_weights_expanding(signals, returns)
    r2 = returns.copy()
    t = w.index[5]
    r2.loc[t] = -r2.loc[t]
    w2 = ic_weights_expanding(signals, r2)
    pd.testing.assert_series_equal(w.loc[t], w2.loc[t])


def test_pesos_favorecen_la_senal_buena(datos):
    signals, returns = datos
    w = ic_weights_expanding(signals, returns)
    assert (w["buena"].iloc[-1]) > abs(w["ruido"].iloc[-1])
    assert np.allclose(w.abs().sum(axis=1), 1)


def test_combinada_ic_forma(datos):
    signals, returns = datos
    comb = combine_ic_weighted(signals, returns)
    assert list(comb.columns) == list(returns.columns)
    assert len(comb) > 0