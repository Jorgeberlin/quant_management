
"""
Esto es la propuesta del Universo para la Práctica 4. 
Este .py funciona como una BBDD pequeña para almacenar los tickers. Más adelante se puede hacer mejor.
De momento, es solo una lista con dos getters y ya.
"""

ETF_UNIVERSE = {
    "equity_us": [
        "SPY", "QQQ", "DIA", "IWM",
    ],

    "equity_international": [
        "EFA", "EEM", "VWO", "VGK", "EWJ",
        "EWU", "EWG", "EWC", "EWA", "EWZ", "FXI",
    ],

    "equity_sectors": [
        "XLB", "XLE", "XLF", "XLI", "XLK",
        "XLP", "XLU", "XLV", "XLY",
    ],

    "fixed_income": [
        "IEF", "TLT", "SHY", "TIP",
        "LQD", "HYG", "AGG", "BND",
    ],

    "commodities": [
        "GLD", "SLV", "DBC", "USO",
    ],

    "real_estate": [
        "VNQ",
    ],
}

IBEX_35_CONSTITUENTS = [
    "ANA.MC", "ANE.MC", "ACX.MC", "ACS.MC", "AENA.MC",
    "AMS.MC", "MTS.MC", "SAB.MC", "SAN.MC", "BKT.MC",
    "BBVA.MC", "CABK.MC", "CLNX.MC", "COL.MC", "ENG.MC",
    "ELE.MC", "FER.MC", "FDR.MC", "GRF.MC", "IAG.MC",
    "IBE.MC", "ITX.MC", "IDR.MC", "ROVI.MC", "LOG.MC",
    "MAP.MC", "MRL.MC", "NTGY.MC", "PUIG.MC", "RED.MC",
    "REP.MC", "SCYR.MC", "SLR.MC", "TEF.MC", "UNI.MC",
]

IBEX_35_INDEX = "^IBEX"



def get_universe() -> list[str]:
    """
    Return all tickers in the investment universe.
    """

    return [
        ticker
        for category in ETF_UNIVERSE.values()
        for ticker in category
    ]


def get_universe_by_category(category: str) -> list[str]:
    """
    Return tickers belonging to a specific category.
    """

    if category not in ETF_UNIVERSE:
        raise ValueError(
            f"Unknown category: {category}. "
            f"Available categories: {list(ETF_UNIVERSE)}"
        )

    return ETF_UNIVERSE[category]
