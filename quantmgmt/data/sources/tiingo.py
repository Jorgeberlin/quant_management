
import os

import pandas as pd
import requests

from quantmgmt.data.sources.base import DataSource, PriceField


class TiingoSource(DataSource):
    """
    Historical market data provider based on Tiingo EOD API.
    """

    BASE_URL = "https://api.tiingo.com/tiingo/daily"

    def __init__(self, api_key: str | None = None):

        self.api_key = api_key or os.getenv("TIINGO_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Tiingo API key not found. "
                "Set the TIINGO_API_KEY environment variable."
            )

    def get_prices(
        self,
        tickers: list[str],
        start: str,
        end: str,
        interval: str = "1d",
        price_field: PriceField = "Adj Close",
    ) -> pd.DataFrame:

        if not tickers:
            raise ValueError("At least one ticker is required.")

        if interval != "1d":
            raise ValueError(
                "TiingoSource currently supports daily data only."
            )

        if price_field not in ("Close", "Adj Close"):
            raise ValueError(f"Invalid price field: {price_field}")

        # Yahoo uses an exclusive end date.
        # We reproduce that convention with Tiingo.
        start_date = pd.Timestamp(start).date()
        end_date = pd.Timestamp(end).date()

        if start_date >= end_date:
            raise ValueError("'start' must be earlier than 'end'.")

        tiingo_end_date = end_date - pd.Timedelta(days=1)

        field_mapping = {
            "Close": "close",
            "Adj Close": "adjClose",
        }

        selected_field = field_mapping[price_field]

        headers = {
            "Authorization": f"Token {self.api_key}"
        }

        all_prices = []

        for ticker in tickers:

            url = f"{self.BASE_URL}/{ticker}/prices"

            params = {
                "startDate": str(start_date),
                "endDate": str(tiingo_end_date),
            }

            response = requests.get(
                url,
                headers=headers,
                params=params,
                timeout=30,
            )

            response.raise_for_status()

            data = response.json()

            if not data:
                raise ValueError(
                    f"No data found for ticker {ticker}."
                )

            df = pd.DataFrame(data)

            if selected_field not in df.columns:
                raise ValueError(
                    f"Field {selected_field} not found for {ticker}."
                )

            series = df.set_index("date")[selected_field]
            series.name = ticker

            all_prices.append(series)

        prices = pd.concat(all_prices, axis=1)

        prices.index = pd.to_datetime(prices.index, utc=True)
        prices.index = prices.index.tz_localize(None)

        prices = prices.sort_index()
        prices = prices.dropna(how="all")

        prices.index.name = "Date"
        prices.columns.name = None

        return prices
