import json
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    news_api_key: str = ""
    cache_ttl_minutes: int = 60

    model_config = {"env_file": ".env"}


settings = Settings()


def load_tickers() -> list[str]:
    path = Path(__file__).parent / "config" / "tickers.json"
    with open(path) as f:
        return json.load(f)
