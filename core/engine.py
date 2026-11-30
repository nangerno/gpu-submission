"""Scheduler decision: whether to defer the next prefill so running decodes keep stepping (hypothesis H2).

``should_defer_prefill(stock)`` returns the replacement method. As shipped it is stock's decision unchanged, so the
bundle's timing equals stock's scheduling. A policy goes in ``_decide``; it must be a pure function of state every
TP rank sees identically, because each rank is its own scheduler process.
"""

from __future__ import annotations


def _decide(scheduler, stock_answer):
    return stock_answer


def should_defer_prefill(stock):
    def _should_defer_prefill(self, *args, **kwargs):
        return _decide(self, stock(self, *args, **kwargs))

    _should_defer_prefill.__name__ = stock.__name__
    _should_defer_prefill.__qualname__ = stock.__qualname__
    _should_defer_prefill.__module__ = stock.__module__
    return _should_defer_prefill
