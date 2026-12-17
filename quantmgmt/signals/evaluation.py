"""
Evaluación de señales.

Convención de alineación (igual en todo el módulo):
    - `returns` en la fila t es el retorno del periodo que TERMINA en t.
    - `signal` que entra en estas funciones YA ESTÁ RETARDADA (lag(signal, 1)),
      es decir, la fila t solo usa información hasta t-1.
    Así, comparar fila a fila es comparar la señal con el retorno futuro.
    La excepción es `ic_decay`, que recibe la señal SIN retardar y aplica
    ella misma los retardos 1..max_lag.
"""

import numpy as np
import pandas as pd

from quantmgmt.signals.transforms import lag
from quantmgmt.utils.risk_summary import generate_risk_summary


def _cross_sectional_spearman(
    a: pd.DataFrame,
    b: pd.DataFrame,
    min_assets: int = 10,
) -> pd.Series:
    """Correlación de rangos entre a y b en cada fecha, con los activos comunes."""
    a, b = a.align(b, join="inner")
    mask = a.notna() & b.notna()

    ra = a.where(mask).rank(axis=1)
    rb = b.where(mask).rank(axis=1)

    ra = ra.sub(ra.mean(axis=1), axis=0)
    rb = rb.sub(rb.mean(axis=1), axis=0)

    num = (ra * rb).sum(axis=1)
    den = np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))
    corr = num / den.replace(0, np.nan)

    corr[mask.sum(axis=1) < min_assets] = np.nan
    return corr


# ---------------------------------------------------------------- IC

def rank_ic(
    signal: pd.DataFrame,
    returns: pd.DataFrame,
    min_assets: int = 10,
) -> pd.Series:
    """Serie de Rank IC: Spearman transversal entre señal (retardada) y retorno."""
    return _cross_sectional_spearman(signal, returns, min_assets).dropna().rename("ic")


def ic_summary(ic: pd.Series, periods_per_year: int = 12) -> pd.Series:
    """Media, desviación, ICIR anual, estadístico t y % de periodos con IC > 0."""
    ic = ic.dropna()
    n = len(ic)
    mean, std = ic.mean(), ic.std(ddof=1)

    return pd.Series({
        "ic_mean": mean,
        "ic_std": std,
        "icir_annual": mean / std * np.sqrt(periods_per_year),
        "t_stat": mean / std * np.sqrt(n),
        "pct_positive": (ic > 0).mean(),
        "n_periods": n,
    })


def ic_decay(
    raw_signal: pd.DataFrame,
    returns: pd.DataFrame,
    max_lag: int = 12,
    min_assets: int = 10,
) -> pd.Series:
    """IC medio para retardos 1..max_lag. Recibe la señal SIN retardar."""
    decay = {
        k: rank_ic(lag(raw_signal, k), returns, min_assets).mean()
        for k in range(1, max_lag + 1)
    }
    return pd.Series(decay, name="ic_mean").rename_axis("lag")


# ---------------------------------------------------------------- Cuantiles

def quantile_returns(
    signal: pd.DataFrame,
    returns: pd.DataFrame,
    n_quantiles: int = 5,
) -> pd.DataFrame:
    """
    Retorno equiponderado de cada cuantil (Q1 = señal más baja) y de la
    cartera long-short (Q_n - Q1). Rebalanceo cada periodo.
    """
    signal, returns = signal.align(returns, join="inner")
    signal = signal.where(returns.notna())

      # Empates: con method="average" un grupo grande de empatados en la parte alta
    # (p. ej. varios activos en su máximo, señal = 1) recibe un percentil medio
    # y puede dejar vacío el quintil superior. Con method="max" todo el grupo
    # empatado va al cuantil que le corresponde por su rango más alto.
    pct = signal.rank(axis=1, pct=True, method="max")
    bucket = np.ceil(pct * n_quantiles).clip(1, n_quantiles)

    out = pd.DataFrame({
        f"Q{q}": returns.where(bucket == q).mean(axis=1)
        for q in range(1, n_quantiles + 1)
    })
    out["LS"] = out[f"Q{n_quantiles}"] - out["Q1"]

    return out.dropna(how="all")


def quantile_summary(
    q_returns: pd.DataFrame,
    periods_per_year: int = 12,
) -> pd.DataFrame:
    """Métricas de la Práctica 1 sobre cada cuantil, a partir de su NAV."""
    nav = (1 + q_returns.fillna(0)).cumprod()
    # Punto inicial NAV = 1 un periodo antes del primer retorno
    start = nav.index[0] - (nav.index[1] - nav.index[0])
    nav = pd.concat([pd.DataFrame(1.0, index=[start], columns=nav.columns), nav])
    return generate_risk_summary(nav, periods_per_year=periods_per_year)


# ---------------------------------------------------------------- Rotación

def signal_autocorrelation(signal: pd.DataFrame, min_assets: int = 10) -> pd.Series:
    """Autocorrelación de los rangos de la señal entre fechas consecutivas.
    Cerca de 1 = poca rotación; cerca de 0 = la cartera cambia entera cada periodo."""
    return _cross_sectional_spearman(signal, signal.shift(1), min_assets).dropna().rename("rank_autocorr")


# ---------------------------------------------------------------- Correlación entre señales

def signal_correlation(signals: dict[str, pd.DataFrame], min_assets: int = 10) -> pd.DataFrame:
    """Correlación media de rangos transversal entre los VALORES de cada par de señales."""
    names = list(signals)
    out = pd.DataFrame(np.eye(len(names)), index=names, columns=names)

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            c = _cross_sectional_spearman(signals[a], signals[b], min_assets).mean()
            out.loc[a, b] = out.loc[b, a] = c

    return out


def ic_correlation(ics: dict[str, pd.Series]) -> pd.DataFrame:
    """Correlación entre las SERIES de IC de cada señal."""
    return pd.DataFrame(ics).corr()


# ---------------------------------------------------------------- Tabla resumen

def summary_table(
    signals: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    periods_per_year: int = 12,
    min_assets: int = 10,
) -> pd.DataFrame:
    """Tabla (a) del enunciado. `signals` ya retardadas."""
    rows = {}
    for name, s in signals.items():
        row = ic_summary(rank_ic(s, returns, min_assets), periods_per_year)
        row["rank_autocorr"] = signal_autocorrelation(s, min_assets).mean()
        rows[name] = row
    return pd.DataFrame(rows).T