"""Configuração da aplicação lida do ambiente e do arquivo `.env`."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Variáveis de configuração (ver `.env.example`)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    llm_provider: Literal["fake", "openai", "azure", "openrouter"] = "fake"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    embedding_model: str = ""

    # OpenRouter (só se llm_provider=openrouter; chave vazia cai para LLM_API_KEY)
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # Modelos de chat tentados em ordem (vírgula); o próximo entra em 404/429/503.
    # "openrouter/free" é o roteador gratuito da OpenRouter (funciona em produção).
    llm_chat_models: str = "openrouter/free"
    openrouter_embedding_model: str = "nvidia/nemotron-3.5-embed-1b:free"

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

    # Indexa as políticas na subida da API se o índice estiver vazio (Docker/Render)
    auto_ingest: bool = False

    # Habilita POST /ingest (false em produção para evitar reindexação manual)
    ingest_enabled: bool = True

    # Modo do pipeline RAG: v1 = RAGPipeline clássico (padrão); v2 = grafo LangGraph
    rag_mode: Literal["v1", "v2"] = "v1"

    # LangFuse — observabilidade (opcional; sem chave a API sobe sem tracing)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # Limite de POST /ask por IP e por hora (demo pública)
    rate_limit_per_hour: int = 10

    @property
    def chat_models(self) -> list[str]:
        """Lista de `LLM_CHAT_MODELS`, sem espaços nem itens vazios."""
        return [m.strip() for m in self.llm_chat_models.split(",") if m.strip()]


@lru_cache
def get_settings() -> Settings:
    """Retorna a instância única de configuração."""
    return Settings()
