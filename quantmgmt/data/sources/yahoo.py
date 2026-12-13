import pandas as pd
import yfinance as yf

from quantmgmt.data.sources.base import DataSource, PriceField


class YahooFinanceSource(DataSource):
    """
    Reutilizamos aquí la clase ya cread en la práctica 1. Simplemente la hacemos heredar de la clase abstarcta Base.
    """

    def download(
        self,
        tickers: list[str],
        start: str,
        end: str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """
        Download raw historical market data from Yahoo Finance.
        """

        data = yf.download(
            tickers,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=False,
            progress=False,
        )

        if data.empty:
            raise ValueError(
                f"No data found for {tickers} "
                f"between {start} and {end}."
            )

        return data

    def get_prices(
        self,
        tickers: list[str],
        start: str,
        end: str,
        interval: str = "1d",
        price_field: PriceField = "Adj Close",
    ) -> pd.DataFrame:
        """
        Retrieve normalized historical prices.

        Parameters
        ----------
        tickers : list[str]
            Yahoo Finance tickers.
        start : str
            Start date.
        end : str
            End date.
        interval : str
            Data frequency.
        price_field : str
            "Close" or "Adj Close".

        Returns
        -------
        pd.DataFrame
            One column per ticker, indexed by date.
        """

        if not tickers:
            raise ValueError("At least one ticker must be provided.")

        tickers = list(dict.fromkeys(tickers))

        data = self.download(
            tickers=tickers,
            start=start,
            end=end,
            interval=interval,
        )

        # Extract the requested price field.
        if isinstance(data.columns, pd.MultiIndex):

            if price_field in data.columns.get_level_values(0):
                prices = data.xs(
                    price_field,
                    axis=1,
                    level=0,
                )

            elif price_field in data.columns.get_level_values(1):
                prices = data.xs(
                    price_field,
                    axis=1,
                    level=1,
                )

            else:
                raise ValueError(
                    f"Price field '{price_field}' not found."
                )

        else:
            if price_field not in data.columns:
                raise ValueError(
                    f"Price field '{price_field}' not found."
                )

            prices = data[[price_field]].rename(
                columns={price_field: tickers[0]}
            )

        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=tickers[0])

        # Normalize columns and dates.
        prices.columns = prices.columns.astype(str)
        prices = prices.reindex(columns=tickers)

        prices.index = pd.to_datetime(prices.index)

        if prices.index.tz is not None:
            prices.index = prices.index.tz_localize(None)

        prices = prices.sort_index()
        prices = prices[~prices.index.duplicated(keep="last")]
        prices = prices.dropna(how="all")

        prices.columns.name = None
        prices.index.name = "Date"

        return prices
