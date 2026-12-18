"""Host-side hand-off of a predicted action chunk at a feedback boundary."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import time
from typing import Any, Callable

import numpy as np

from flash_rt.runtime import (
    ActionChunkAdapter,
    FusedChunk,
    PredictionTicket,
    TemporalFusionBuffer,
)


class FeedbackHandoff:
    """One controller thread, one outstanding prediction, no automatic promotion.

    The host owns the worker, supplies observation snapshots and decides whether
    the feedback confirms the prediction. Only the controller touches the buffer.
    """

    def __init__(self, buffer: TemporalFusionBuffer, adapter: ActionChunkAdapter,
                 worker: ThreadPoolExecutor, *, clock: Callable[[], float] = time.monotonic):
        if buffer.config.switch_mode != "latency":
            raise ValueError("feedback hand-off requires latency switching")
        self.buffer = buffer
        self.adapter = adapter
        self.worker = worker
        self.clock = clock
        self._ticket: PredictionTicket | None = None
        self._future: Future[tuple[np.ndarray, float]] | None = None

    def _predict(self, snapshot: Any) -> tuple[np.ndarray, float]:
        # An adapter may reuse its output buffer on the next inference.
        actions = np.array(self.adapter.infer_actions(snapshot), copy=True)
        return actions, self.clock()

    def submit(self, snapshot: Any, *, start_step: int) -> PredictionTicket | None:
        """Predict for a target controller step while the current action runs."""
        if self._ticket is not None:
            raise RuntimeError("resolve the outstanding prediction first")
        if self._future is not None:
            # Cancellation cannot stop a running inference. Never queue behind
            # a missed deadline or let that result enter the next hand-off.
            if not self._future.done():
                return None
            late, self._future = self._future, None
            if not late.cancelled():
                late.result()  # surface worker failures even on discarded work
        ticket = self.buffer.begin_prediction(started_at=self.clock(), start_step=start_step)
        try:
            self._future = self.worker.submit(self._predict, snapshot)
        except BaseException:
            self.buffer.cancel_prediction(ticket)
            raise
        self._ticket = ticket
        return ticket

    def resolve(self, ticket: PredictionTicket, *, confirmed: bool) -> FusedChunk | None:
        """Consume matching feedback once. Never wait for unfinished inference."""
        if self._ticket is None or self._ticket is not ticket or self._future is None:
            raise ValueError("stale or unknown prediction ticket")
        switch = self.clock()
        self._ticket = None
        future = self._future
        fused = None
        try:
            if not future.done():
                future.cancel()
                return None
            self._future = None
            if future.cancelled():
                return None
            actions, ready = future.result()
            if ready > switch or not isinstance(confirmed, (bool, np.bool_)) or not confirmed:
                return None
            if actions.ndim != 2 or not actions.size:
                raise ValueError(f"expected non-empty [horizon, action_dim], got {actions.shape}")
            horizon = min(len(actions), self.buffer.config.action_horizon or len(actions))
            # The buffer normally clips to the first/last action. An early
            # or expired speculative chunk must instead stay out of fusion.
            if not 0 <= self.buffer.step_at(switch) - ticket.start_step < horizon:
                return None
            fused = self.buffer.complete_prediction(
                ticket, actions, ready_at=ready, switch_at=switch)
            return fused
        finally:
            if fused is None:
                self.buffer.cancel_prediction(ticket)
