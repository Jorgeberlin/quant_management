
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


def winsorize_cross_sectional(
    data: pd.DataFrame,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.DataFrame:
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("Invalid quantile boundaries.")

    lower = data.quantile(lower_quantile, axis=1)
    upper = data.quantile(upper_quantile, axis=1)

    return data.clip(
        lower=lower,
        upper=upper,
        axis=0,
    )


def zscore_cross_sectional(
    data: pd.DataFrame,
) -> pd.DataFrame:
    row_mean = data.mean(axis=1)
    row_std = data.std(axis=1, ddof=0)
    row_std = row_std.replace(0, float("nan"))

    return data.sub(row_mean, axis=0).div(row_std, axis=0)




def rank_to_normal_cross_sectional(
    data: pd.DataFrame,
) -> pd.DataFrame:
    
    def transform_row(row: pd.Series) -> pd.Series:
        valid = row.notna()

        # Esto solamente es para imponer que haya al menos 2 obvservaciones
        if valid.sum() < 2:
            return pd.Series(np.nan, index=row.index)

        # Esto solamente transforma de rangos a valores de la normal.
        ranks = rankdata(row[valid], method="average")
        n = len(ranks)
        probabilities = (ranks - 0.5) / n
        scores = norm.ppf(probabilities)

        result = pd.Series(np.nan, index=row.index)
        result.loc[valid] = scores

        return result

    return data.apply(transform_row, axis=1)



def neutralize_cross_sectional(signal: pd.DataFrame, factors: pd.DataFrame | dict[str, pd.DataFrame]) -> pd.DataFrame:

    if isinstance(factors, pd.DataFrame):
        factors = {"factor": factors}

    result = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)

    for date in signal.index:
        y = signal.loc[date]

        X = pd.DataFrame({
            name: factor.loc[date]
            for name, factor in factors.items()
        })

        valid = y.notna() & X.notna().all(axis=1)

        if valid.sum() <= X.shape[1] + 1:
            continue

        X_valid = X.loc[valid].to_numpy()
        y_valid = y.loc[valid].to_numpy()

        # Add intercept
        X_valid = np.column_stack([
            np.ones(len(X_valid)),
            X_valid,
        ])

        coefficients, *_ = np.linalg.lstsq(
            X_valid,
            y_valid,
            rcond=None,
        )

        residuals = y_valid - X_valid @ coefficients

        result.loc[date, valid] = residuals

    return result

def lag(signal: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    """
    Retrasa la señal `periods` periodos en el tiempo.

    Es la única transformación temporal del pipeline: la señal calculada
    con información hasta t solo puede usarse para el retorno de t+1.
    Se aplica siempre antes de evaluar la señal contra los retornos.
    """
    if periods < 0:
        raise ValueError("periods no puede ser negativo (sería look-ahead).")

    return signal.shift(periods)