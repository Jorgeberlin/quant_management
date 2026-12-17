import pandas as pd

from quantmgmt.signals.base import Signal


class TrendMA(Signal):
    """
    Tendencia (serie temporal): distancia del precio a su media móvil de
    `window` meses, precio / MA - 1.

    Es una señal de serie temporal: cada activo se compara consigo mismo.
    Positivo = por encima de su media = tendencia alcista (largo);
    negativo = bajista (corto). Se evalúa también con IC transversal para
    poder compararla con el resto.
    """

    name = "trend_ma10"

    def __init__(self, window: int = 10):
        self.window = window

    def compute(self, prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
        ma = prices.rolling(self.window, min_periods=self.window).mean()
        return prices / ma - 1