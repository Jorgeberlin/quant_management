import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.evaluation import (
    ic_decay,
    ic_summary,
    quantile_returns,
    rank_ic,
    signal_autocorrelation,
)
from quantmgmt.signals.transforms import lag


@pytest.fixture
def datos_sinteticos():
    """Señal que predice el retorno del mes siguiente + ruido."""
    rng = np.random.default_rng(0)
    idx = pd.period_range("2010-01", periods=120, freq="M")
    cols = [f"A{i}" for i in range(30)]

    raw = pd.DataFrame(rng.normal(size=(120, 30)), index=idx, columns=cols)
    ruido = pd.DataFrame(rng.normal(0, 0.05, (120, 30)), index=idx, columns=cols)
    returns = 0.02 * raw.shift(1) + ruido

    return raw, returns


def test_ic_perfecto_es_uno():
    idx = pd.period_range("2020-01", periods=5, freq="M")
    x = pd.DataFrame(np.random.default_rng(1).normal(size=(5, 12)), index=idx)
    ic = rank_ic(x, 2 * x, min_assets=5)
    assert np.allclose(ic, 1.0)


def test_senal_retardada_tiene_ic_positivo(datos_sinteticos):
    raw, returns = datos_sinteticos
    resumen = ic_summary(rank_ic(lag(raw, 1), returns))
    assert resumen["ic_mean"] > 0.2
    assert resumen["t_stat"] > 2


def test_decaimiento_cae_tras_el_primer_retardo(datos_sinteticos):
    raw, returns = datos_sinteticos
    decay = ic_decay(raw, returns, max_lag=3)
    assert decay.loc[1] > 0.2
    assert abs(decay.loc[2]) < 0.1


def test_long_short_positivo_y_cuantiles_ordenados(datos_sinteticos):
    raw, returns = datos_sinteticos
    q = quantile_returns(lag(raw, 1), returns).mean()
    assert q["LS"] > 0
    assert q["Q5"] > q["Q3"] > q["Q1"]


def test_autocorrelacion_senal_constante_es_uno():
    idx = pd.period_range("2020-01", periods=4, freq="M")
    fila = np.arange(12, dtype=float)
    s = pd.DataFrame([fila] * 4, index=idx)
    assert np.allclose(signal_autocorrelation(s, min_assets=5), 1.0)


def test_empates_no_vacian_el_quintil_superior():
    """Muchos activos empatados en el valor máximo no pueden dejar Q5 vacío."""
    idx = pd.period_range("2020-01", periods=3, freq="M")
    cols = [f"A{i}" for i in range(20)]
    fila = np.r_[np.linspace(0.5, 0.9, 8), np.ones(12)]   # 12 de 20 activos empatados en 1
    signal = pd.DataFrame([fila] * 3, index=idx, columns=cols)
    returns = pd.DataFrame(0.01, index=idx, columns=cols)

    q = quantile_returns(signal, returns)
    assert q["Q5"].notna().all()
    assert q["LS"].notna().all()