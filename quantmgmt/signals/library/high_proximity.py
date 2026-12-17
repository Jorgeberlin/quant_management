import pandas as pd

from quantmgmt.signals.base import Signal


class HighProximity(Signal):
    """
    Señal propia: cercanía al máximo de los últimos `window` meses
    (George y Hwang, 2004).

        s_t = P_t / max(P_{t-window+1}, ..., P_t)

    Vale 1 si el activo está en máximos y es menor cuanto más lejos esté.
    Mayor valor = mayor retorno esperado (anclaje: las buenas noticias se
    incorporan despacio cuando el precio está cerca del máximo reciente).

    Usa precios AJUSTADOS: el cociente entre dos precios ajustados con el
    mismo factor no depende del ajuste futuro, y así un dividendo pagado
    entre el máximo y hoy no aleja artificialmente al activo de su máximo.
    """

    name = "high_proximity_12m"

    def __init__(self, window: int = 12):
        self.window = window

    def compute(self, prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
        rolling_max = prices.rolling(self.window, min_periods=self.window).max()
        return prices / rolling_max