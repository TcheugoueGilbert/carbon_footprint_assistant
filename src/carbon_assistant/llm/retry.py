"""
llm/retry.py
=============

Small, dependency-free retry helper used by every LLM provider.

We avoid pulling in ``tenacity`` as a hard dependency to keep the package
lightweight; this implements straightforward exponential backoff which is
sufficient for handling transient network/rate-limit errors from LLM APIs.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Callable, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)


def with_retries(max_retries: int = 2, base_delay_seconds: float = 1.0):
    """Decorator that retries a function on exception with exponential backoff.

    Args:
        max_retries: Number of *additional* attempts after the first failure.
        base_delay_seconds: Initial delay before the first retry; doubles
            after each subsequent failure.

    Returns:
        Callable: A decorator that wraps the target function with retry logic.
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exc: Exception | None = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001 - intentionally broad, re-raised below
                    last_exc = exc
                    if attempt < max_retries:
                        delay = base_delay_seconds * (2 ** attempt)
                        logger.warning(
                            "Attempt %d/%d for %s failed (%s); retrying in %.1fs",
                            attempt + 1, max_retries + 1, func.__name__, exc, delay,
                        )
                        time.sleep(delay)
            assert last_exc is not None
            raise last_exc

        return wrapper

    return decorator
