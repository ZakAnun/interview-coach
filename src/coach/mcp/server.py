from __future__ import annotations

import asyncio
from dataclasses import dataclass

from coach.agent.feedback import citation_to_chunk
from coach.config import Settings
import coach.tools  # noqa: F401
from coach.tools import registry as tool_registry
from coach.tools.answer_read import answer_read


class McpToolError(RuntimeError):
    pass


@dataclass
class McpTool:
    name: str
    description: str
    inputSchema: dict


class McpServer:
    def __init__(self, index, model, settings: Settings, records_path: str) -> None:
        self.index = index
        self.model = model
        self.settings = settings
        self.records_path = records_path

    def tools(self) -> list[McpTool]:
        return [
            McpTool(name=t["name"], description=t["description"], inputSchema=t["inputSchema"])
            for t in tool_registry.list_tools()
        ]

    def call_tool(self, name: str, arguments: dict, state: str | None = None) -> dict:
        spec = tool_registry.REGISTRY.get(name)
        if spec is None:
            raise McpToolError(f"unknown tool {name}")
        if state is None:
            raise McpToolError(f"tool {name} requires an explicit state")
        try:
            return asyncio.run(_invoke(spec, dict(arguments), state, self.index, self.model, self.settings, self.records_path))
        except Exception as exc:  # noqa: BLE001
            raise McpToolError(str(exc)) from exc


async def _invoke(spec, arguments: dict, state: str, index, model, settings, records_path) -> dict:
    if spec.name == "question_query":
        return await spec.handler(index, state, arguments.get("exclude_ids"))
    if spec.name == "answer_read":
        return await spec.handler(index, state, arguments["question_id"], arguments["query"], arguments.get("top_k", 8))
    if spec.name == "evaluate":
        evidence = []
        question_id = arguments.get("question_id")
        query = arguments.get("query") or arguments.get("answer_text")
        if question_id:
            retrieved = await answer_read(index, state, question_id, query)
            evidence = [citation_to_chunk(chunk, order) for order, chunk in enumerate(retrieved["chunks"])]
        return await spec.handler(model, settings, state, evidence, arguments["answer_text"])
    if spec.name == "progress_record":
        await spec.handler(
            state, records_path,
            session_id=arguments["session_id"],
            question_id=arguments["question_id"],
            client_answer_id=arguments["client_answer_id"],
            evidence=arguments.get("evidence", []),
            usage=arguments.get("usage"),
        )
        return {"status": "recorded"}
    raise McpToolError(f"unhandled tool {spec.name}")


def build_mcp_server(index, model, settings: Settings, records_path: str) -> McpServer:
    return McpServer(index, model, settings, records_path)
