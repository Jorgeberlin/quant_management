import numpy as np
import pandas as pd

from quantmgmt.signals.base import Signal


class LowVolatility(Signal):
    """
    Baja volatilidad: menos la volatilidad anualizada de los retornos
    mensuales de los últimos `window` meses.

    Signo negativo: menor volatilidad = puntuación mayor.
    """

    name = "low_volatility"

    def __init__(self, window: int = 12, periods_per_year: int = 12):
        self.window = window
        self.periods_per_year = periods_per_year

    def compute(self, prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
        vol = returns.rolling(self.window, min_periods=self.window).std()
        return -vol * np.sqrt(self.periods_per_year)