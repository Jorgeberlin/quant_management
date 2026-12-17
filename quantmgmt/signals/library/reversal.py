import pandas as pd

from quantmgmt.signals.base import Signal


class ShortTermReversal(Signal):
    """
    Reversión a 1 mes: menos el retorno del último mes.

    Signo negativo para que un valor mayor = retorno esperado mayor
    (el que más ha caído debería rebotar).
    """

    name = "reversal_1m"

    def __init__(self, window: int = 1):
        self.window = window

    def compute(self, prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
        return -(prices / prices.shift(self.window) - 1)