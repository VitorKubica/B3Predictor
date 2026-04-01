from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    news_api_key: str = ""

    model_config = {"env_file": ".env"}


settings = Settings()
