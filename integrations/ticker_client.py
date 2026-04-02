import logging
import httpx

logger = logging.getLogger(__name__)


class TickerClient:
    _last_known: list[str] = []

    def fetch_ibovespa_tickers(self) -> list[str]:
        try:
            response = httpx.get(
                "https://brapi.dev/api/quote/list",
                params={"type": "stock", "index": "IBOVESPA"},
                timeout=10.0,
            )
            response.raise_for_status()
            data = response.json()
            tickers = [
                s["stock"] if s["stock"].endswith(".SA") else s["stock"] + ".SA"
                for s in data["stocks"]
            ]
            TickerClient._last_known = tickers
            return tickers
        except httpx.HTTPError:
            if TickerClient._last_known:
                logger.warning("brapi.dev unreachable — using cached ticker list (%d tickers)", len(TickerClient._last_known))
                return list(TickerClient._last_known)
            raise RuntimeError(
                "Failed to fetch Ibovespa tickers from brapi.dev and no cache available"
            )
