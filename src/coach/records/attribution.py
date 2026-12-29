ATTRIBUTION_CLASSES = frozenset({
    "no_answer", "chunking", "retrieval", "rerank", "generation",
    "citation", "tool", "degradation",
})


def attribution_class(code: str) -> str:
    if code not in ATTRIBUTION_CLASSES:
        raise ValueError(f"未知归因类别: {code}")
    return code
