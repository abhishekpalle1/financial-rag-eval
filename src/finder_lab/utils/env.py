"""Network / credential gating. Nothing in this package touches the network unless allowed."""

from __future__ import annotations

import os

ALLOW_NETWORK_ENV = "FINDER_ALLOW_NETWORK"


class NetworkDisabledError(RuntimeError):
    """Raised when code would reach a remote service while network access is disabled."""


def network_allowed() -> bool:
    return os.environ.get(ALLOW_NETWORK_ENV, "").strip().lower() in {"1", "true", "yes"}


def require_network(purpose: str) -> None:
    if not network_allowed():
        raise NetworkDisabledError(
            f"{purpose} needs outbound network access. Set {ALLOW_NETWORK_ENV}=1 on a machine "
            "that is permitted to reach the service, or use an offline backend."
        )


def require_env(name: str, purpose: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{purpose} requires the environment variable {name}.")
    return value