from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "PathFinderAI"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    adzuna_app_id: str | None = None
    adzuna_app_key: str | None = None
    data_dir: str = "data-sources"
    store_path: str = ".pathfinder/index.json"
    top_k: int = 4


settings = Settings()
