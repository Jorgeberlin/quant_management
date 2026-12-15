from abc import ABC, abstractmethod
import pandas as pd

class Signal(ABC):

    @abstractmethod
    def compute(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> pd.DataFrame:
        raise NotImplementedError
