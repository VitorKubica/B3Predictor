from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    news_api_key: str = ""
    cache_ttl_minutes: int = 60

    supabase_url: str = ""
    supabase_key: str = ""

    batch_max_workers: int = 4

    model_config = {"env_file": ".env"}


settings = Settings()
