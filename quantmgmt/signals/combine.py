"""
Combinación de señales.

Las señales de entrada deben estar ya transformadas a la misma escala
(p. ej. rangos a la normal) y RETARDADAS, igual que en evaluation.py.
"""

import pandas as pd

from quantmgmt.signals.evaluation import rank_ic
from quantmgmt.signals.transforms import zscore_cross_sectional


def combine_equal_weight(signals: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Media simple de las señales, re-estandarizada en cada fecha."""
    stacked = pd.concat(signals, axis=0, keys=signals.keys())
    combined = stacked.groupby(level=1).mean()
    return zscore_cross_sectional(combined)


def ic_weights_expanding(
    signals: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    min_periods: int = 12,
    min_assets: int = 10,
) -> pd.DataFrame:
    """
    Peso de cada señal en cada fecha = IC medio con ventana expansiva
    usando SOLO ICs hasta t-1 (el IC de t usa el retorno de t, que aún no
    se conoce cuando se forma la cartera de t).

    Los pesos se normalizan para que sumen 1 en valor absoluto: una señal
    con IC medio negativo entra con signo contrario.
    """
    ics = pd.DataFrame({name: rank_ic(s, returns, min_assets) for name, s in signals.items()})

    mean_ic = ics.expanding(min_periods=min_periods).mean().shift(1)
    weights = mean_ic.div(mean_ic.abs().sum(axis=1), axis=0)

    return weights.dropna(how="all")


def combine_ic_weighted(
    signals: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    min_periods: int = 12,
    min_assets: int = 10,
) -> pd.DataFrame:
    """Señal combinada ponderada por IC con ventana expansiva."""
    weights = ic_weights_expanding(signals, returns, min_periods, min_assets)

    combined = None
    for name, s in signals.items():
        w = weights[name].reindex(s.index)
        term = s.mul(w, axis=0)
        combined = term if combined is None else combined.add(term, fill_value=0)

    combined = combined.loc[weights.index.intersection(combined.index)]
    return zscore_cross_sectional(combined)