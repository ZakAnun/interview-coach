# interview-coach

公开的面试陪练服务。它读取 `kb_snapshot` v1，对外提供 `coach_api` v1：命令解析、出题、提示、流式评价、多轮会话。

本仓库只使用合成 fixture 和公开依赖。真实快照、评测集、运行记录和供应商密钥都不入库。

## 本地运行

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
export COACH_API_KEY=dev-key
export DEEPSEEK_API_KEY=dev-llm-key
export SNAPSHOT_PATH=fixtures/snapshot.json
python -m coach.main
```

未设置 `SNAPSHOT_PATH` 时服务仍可启动，但出题接口返回 `503`。普通测试不下载 embedding 权重。

## 测试

```bash
pip install -e ".[dev]"
python -m pytest
```

## 契约

- 鉴权：除 `GET /v1/health` 外，请求都带 `Authorization: Bearer <COACH_API_KEY>`。
- 出题只返回 `id`、`type`、`title`。
- 评价流事件：`start`、`tool`、`delta`、`citation`、`usage`、`done`、`error`。断流后用同一 `client_answer_id` 和 `Last-Event-ID` 续传。
- v1 只接受知识题。算法题返回 `422`。
