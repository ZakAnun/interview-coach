class StateGateError(RuntimeError):
    pass


def require_state(state: str, allowed: frozenset[str]) -> None:
    if state not in allowed:
        raise StateGateError(f"tool not allowed in state {state!r}")
