"""The official names of the stocks we follow, for the event register (docs/oracle-provider-task.md, 5.8).

    python scripts/freeze_company_names.py > company_names.py

Read-only: Alpaca's list of assets, cut to the symbols whose news is kept. The register needs a name
because the news source tags some articles with the wrong company (Cresco Labs as CL). The result is
written as a Python module (stdout) and never edited by hand; other spellings of a name belong in
`ALIASES` of oracle/events.py.
"""

import re
import sys

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import AssetClass
from alpaca.trading.requests import GetAssetsRequest

from trading_system.config import Settings
from trading_system.data.universe import MARKET_SYMBOL, news_symbols

# What kind of share it is, which is not part of the company's name.
SHARE_KIND = re.compile(
    r"\s*(?:,?\s*(?:Class|Series) [A-Z]\b.*|(?:New )?(?:Common|Ordinary|Capital) (?:Stock|Shares?)\b.*"
    r"|American Depositary.*|Depositary.*|Registered Shares.*|\(.*|each representing.*)$",
    re.IGNORECASE,
)


def main() -> None:
    settings = Settings()
    client = TradingClient(
        settings.alpaca_api_key.get_secret_value(),
        settings.alpaca_secret_key.get_secret_value(),
        paper=True,
    )
    wanted = set(news_symbols(settings.watchlist_symbols)) - {MARKET_SYMBOL}
    names = {
        a.symbol: SHARE_KIND.sub("", (a.name or "").strip()).strip(" ,")
        for a in client.get_all_assets(GetAssetsRequest(asset_class=AssetClass.US_EQUITY))
        if a.symbol in wanted
    }
    missing = sorted(s for s in wanted if not names.get(s))
    print(f"{len(names)} names, missing: {missing}", file=sys.stderr)
    print('"""Official company names by symbol, from Alpaca\'s list of assets.')
    print("\nMade by scripts/freeze_company_names.py; never edited by hand.")
    print('"""\n\nCOMPANY_NAMES: dict[str, str] = {')
    for symbol in sorted(names):
        text = " ".join(names[symbol].split()).replace("\\", "").replace('"', "'")
        print(f'    "{symbol}": "{text}",')
    print("}")


if __name__ == "__main__":
    main()
