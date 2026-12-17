import pandas as pd

from quantmgmt.signals.base import Signal


class Momentum12_1(Signal):
    """
    Momentum transversal 12-1: retorno acumulado de t-12 a t-1.

    Se salta el último mes para no mezclar el efecto con la reversión a 1 mes.
    `prices` son precios AJUSTADOS de fin de mes: la señal es un cociente de
    precios, así que el factor de ajuste se cancela y no introduce look-ahead.
    """

    name = "momentum_12_1"

    def __init__(self, lookback: int = 12, skip: int = 1):
        self.lookback = lookback
        self.skip = skip

    def compute(self, prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
        return prices.shift(self.skip) / prices.shift(self.lookback) - 1
    