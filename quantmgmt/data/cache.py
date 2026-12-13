
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantmgmt.data.sources.base import DataSource, PriceField


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache"


class PriceCache:
    """
    Persistent cache for historical market prices.

    Stores price data in CSV files and metadata in JSON files.
    Supports extending the cached historical date range.
    """

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _normalize_date(value: str) -> pd.Timestamp:
        date = pd.Timestamp(value)

        if date.tz is not None:
            date = date.tz_localize(None)

        return date

    def _get_cache_paths(
        self,
        source: DataSource,
        tickers: list[str],
        interval: str,
        price_field: PriceField,
    ) -> tuple[Path, Path]:

        config = {
            "source": type(source).__name__,
            "tickers": sorted(tickers),
            "interval": interval,
            "price_field": price_field,
        }

        config_string = json.dumps(config, sort_keys=True)
        cache_key = hashlib.md5(
            config_string.encode("utf-8")
        ).hexdigest()

        csv_path = self.cache_dir / f"prices_{cache_key}.csv"
        json_path = self.cache_dir / f"prices_{cache_key}.json"

        return csv_path, json_path

    def get_prices(
        self,
        source: DataSource,
        tickers: list[str],
        start: str,
        end: str,
        interval: str = "1d",
        price_field: PriceField = "Adj Close",
        use_cache: bool = True,
    ) -> pd.DataFrame:

        if not tickers:
            raise ValueError("At least one ticker must be provided.")

        start_date = self._normalize_date(start)
        end_date = self._normalize_date(end)

        if start_date >= end_date:
            raise ValueError("'start' must be earlier than 'end'.")

        tickers = sorted(set(tickers))

        csv_path, json_path = self._get_cache_paths(
            source,
            tickers,
            interval,
            price_field,
        )

        # Download everything if caching is disabled.
        if not use_cache:
            return source.get_prices(
                tickers, start, end, interval, price_field
            )

        # Load existing cache if both files are available.
        if csv_path.exists() and json_path.exists():

            prices = pd.read_csv(
                csv_path,
                index_col=0,
                parse_dates=True,
            )

            with open(json_path, "r", encoding="utf-8") as file:
                metadata = json.load(file)

            cached_start = self._normalize_date(metadata["start"])
            cached_end = self._normalize_date(metadata["end"])

            missing_data = []

            # Fetch historical data before the cached range.
            if start_date < cached_start:
                earlier_prices = source.get_prices(
                    tickers,
                    str(start_date.date()),
                    str(cached_start.date()),
                    interval,
                    price_field,
                )
                missing_data.append(earlier_prices)

            # Fetch new data after the cached range.
            if end_date > cached_end:
                later_prices = source.get_prices(
                    tickers,
                    str(cached_end.date()),
                    str(end_date.date()),
                    interval,
                    price_field,
                )
                missing_data.append(later_prices)

            if missing_data:
                prices = pd.concat([prices, *missing_data])

                prices = prices.sort_index()
                prices = prices[
                    ~prices.index.duplicated(keep="last")
                ]

                metadata["start"] = str(
                    min(start_date, cached_start).date()
                )
                metadata["end"] = str(
                    max(end_date, cached_end).date()
                )

                metadata["downloaded_at"] = (
                    datetime.now(timezone.utc).isoformat()
                )

                prices.to_csv(csv_path, index_label="Date")

                with open(json_path, "w", encoding="utf-8") as file:
                    json.dump(metadata, file, indent=4)

            return prices.loc[
                (prices.index >= start_date)
                & (prices.index < end_date)
            ]

        # No cache available: download the requested period.
        prices = source.get_prices(
            tickers,
            start,
            end,
            interval,
            price_field,
        )

        metadata = {
            "source": type(source).__name__,
            "tickers": tickers,
            "interval": interval,
            "price_field": price_field,
            "start": str(start_date.date()),
            "end": str(end_date.date()),
            "downloaded_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        prices.to_csv(csv_path, index_label="Date")

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)

        return prices
