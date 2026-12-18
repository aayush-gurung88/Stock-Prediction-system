"""Active ArthaVed symbols and aliases used for headline entity matching."""

from __future__ import annotations


SYMBOLS = {
    "NEPSE": {"name": "Nepal Stock Exchange", "aliases": ("nepse", "nepal stock exchange", "stock market")},
    "NABIL": {"name": "Nabil Bank Limited", "aliases": ("nabil", "nabil bank")},
    "NICA": {"name": "NIC Asia Bank Limited", "aliases": ("nica", "nic asia", "nic asia bank")},
    "SBI": {"name": "Nepal SBI Bank Limited", "aliases": ("sbi", "nepal sbi", "nepal sbi bank")},
    "EBL": {"name": "Everest Bank Limited", "aliases": ("ebl", "everest bank")},
    "KBL": {"name": "Kumari Bank Limited", "aliases": ("kbl", "kumari bank")},
    "ADBL": {"name": "Agriculture Development Bank Limited", "aliases": ("adbl", "agriculture development bank")},
    "CHCL": {"name": "Chilime Hydropower Company Limited", "aliases": ("chcl", "chilime", "chilime hydropower")},
    "UPPER": {"name": "Upper Tamakoshi Hydropower Limited", "aliases": ("upper", "upper tamakoshi")},
    "NHPC": {"name": "National Hydro Power Company Limited", "aliases": ("nhpc", "national hydro power", "national hydropower")},
    "API": {"name": "Api Power Company Limited", "aliases": ("api", "api power")},
    "SHPC": {"name": "Sanima Mai Hydropower Limited", "aliases": ("shpc", "sanima mai")},
    "GUFL": {"name": "Gurkhas Finance Limited", "aliases": ("gufl", "gurkhas finance")},
    "GFCL": {"name": "Goodwill Finance Limited", "aliases": ("gfcl", "goodwill finance")},
    "NLIC": {"name": "Nepal Life Insurance Company Limited", "aliases": ("nlic", "nepal life")},
    "SICL": {"name": "Shikhar Insurance Company Limited", "aliases": ("sicl", "shikhar insurance")},
    "HEI": {"name": "Himalayan Everest Insurance Limited", "aliases": ("hei", "himalayan everest insurance")},
    "OHL": {"name": "Oriental Hotels Limited", "aliases": ("ohl", "oriental hotels", "oriental hotel")},
    "SHL": {"name": "Soaltee Hotel Limited", "aliases": ("shl", "soaltee", "soaltee hotel")},
}

ACTIVE_SYMBOLS = tuple(SYMBOLS)
TRACKED_STOCK_SYMBOLS = tuple(symbol for symbol in ACTIVE_SYMBOLS if symbol != "NEPSE")

# Headlines matching one of these are market-wide rather than company-specific.
MACRO_MARKET_ALIASES = (
    "nepse", "nepal stock exchange", "sebon", "nepal rastra bank", "nrb",
    "monetary policy", "interest rate", "liquidity", "capital market",
    "index", "turnover", "nrn",
    "नेप्से", "धितोपत्र", "पूँजी बजार", "मौद्रिक नीति", "ब्याजदर", "तरलता",
    "नेपाल राष्ट्र बैंक", "नेपाल धितोपत्र बोर्ड",
)

