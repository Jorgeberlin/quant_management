
from abc import ABC, abstractmethod
from typing import Literal
import pandas as pd

PriceField = Literal["Close", "Adj Close"]

class DataSource(ABC):
    """
    Common interface for historical market data providers.
    """

    @abstractmethod
    def get_prices(
        self,
        tickers: list[str],
        start: str,
        end: str,
        interval: str = "1d",
        price_field: PriceField = "Adj Close",
    ) -> pd.DataFrame:
        """
        Retrieve historical prices.

        Returns
        -------
        pd.DataFrame
            DatetimeIndex as rows and one column per ticker.
        """
        raise NotImplementedError
