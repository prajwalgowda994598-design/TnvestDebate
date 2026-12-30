"""
tests/_mocks.py
---------------
Shared test helpers.

The specialist agents (Fundamentals, News, Sentiment, ChartReader) run
concurrently, so a mock that hands out canned responses in *call order* is
nondeterministic.  `typed_queue_mock` hands out the first queued item whose type
matches the `response_model` the agent asked for, which is order-independent.
"""

from __future__ import annotations

import threading


def typed_queue_mock(queue: list, fallback):
    """
    Build a `call_structured` side_effect.

    `queue` holds (object, error) tuples.  Each call removes and returns the
    first tuple whose object is an instance of the requested `response_model`
    (queue order is still respected between items of the same type).  When
    nothing matches, `fallback` is returned.
    """
    lock = threading.Lock()

    def _fn(*args, **kwargs):
        response_model = kwargs.get("response_model")
        with lock:
            for i, item in enumerate(queue):
                if response_model is None or isinstance(item[0], response_model):
                    return queue.pop(i)
        return fallback

    return _fn
