from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    coach_api_key: str
    deepseek_api_key: str
    llm_provider: str = "deepseek"
    chat_model: str = "deepseek-chat"
    command_model: str = "deepseek-flash"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    rerank_enabled: bool = False
    snapshot_path: str | None = None
    eval_path: str | None = None
    fixed_question_id: str | None = None
    base_url: str = "http://127.0.0.1:8000"
    records_path: str = "records"
    rate_limit_requests: int = 120
    rate_limit_window: int = 60
    max_request_bytes: int = 1_000_000

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            coach_api_key=os.environ["COACH_API_KEY"],
            deepseek_api_key=os.environ["DEEPSEEK_API_KEY"],
            llm_provider=os.environ.get("COACH_LLM_PROVIDER", "deepseek"),
            chat_model=os.environ.get("COACH_CHAT_MODEL", "deepseek-chat"),
            command_model=os.environ.get("COACH_COMMAND_MODEL", "deepseek-flash"),
            embedding_model=os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"),
            rerank_enabled=os.environ.get("RERANK_ENABLED", "false").lower() == "true",
            snapshot_path=os.environ.get("SNAPSHOT_PATH"),
            eval_path=os.environ.get("EVAL_PATH"),
            fixed_question_id=os.environ.get("COACH_FIXED_QUESTION_ID"),
            base_url=os.environ.get("BASE_URL", "http://127.0.0.1:8000"),
            records_path=os.environ.get("RECORDS_PATH", "records"),
            rate_limit_requests=int(os.environ.get("RATE_LIMIT_REQUESTS", "120")),
            rate_limit_window=int(os.environ.get("RATE_LIMIT_WINDOW", "60")),
            max_request_bytes=int(os.environ.get("MAX_REQUEST_BYTES", "1000000")),
        )
