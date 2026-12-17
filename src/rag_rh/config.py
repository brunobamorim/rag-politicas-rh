"""Configuração da aplicação lida do ambiente e do arquivo `.env`."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Variáveis de configuração (ver `.env.example`)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    llm_provider: Literal["fake", "openai", "azure"] = "fake"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    embedding_model: str = ""

    # Azure OpenAI (só se llm_provider=azure)
    azure_openai_endpoint: str = ""
    azure_openai_api_version: str = ""

    # Dados (políticas em `<data_dir>/policies/*.md`)
    data_dir: str = "./data"

    # Busca
    vector_store: str = "chroma"
    chroma_dir: str = "./chroma_data"
    top_k: int = 4
    refuse_score: float = 0.68  # recusa se o melhor trecho (top-1) ficar ABAIXO deste valor
    min_score: float = 0.35  # filtra os trechos enviados ao LLM como contexto
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Painel de debug do /ask (desligado: o campo `debug` do body é ignorado)
    debug_enabled: bool = False


@lru_cache
def get_settings() -> Settings:
    """Retorna a instância única de configuração."""
    return Settings()
