from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import threading
import unittest

import numpy as np

from flash_rt.runtime import CallablePolicyAdapter, TemporalFusionBuffer, TemporalFusionConfig
from serving.robot_handoff.feedback_handoff import FeedbackHandoff


class FeedbackHandoffTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.worker.shutdown)
        self.config = TemporalFusionConfig(action_hz=10, action_horizon=3, epoch_s=0)
        self.buffer = TemporalFusionBuffer(self.config, clock=lambda: self.now)
        self.gate = FeedbackHandoff(self.buffer, CallablePolicyAdapter(lambda obs: obs()),
                                    self.worker, clock=lambda: self.now)

    def flush(self):
        # Test-only barrier behind the submitted prediction on the same worker.
        self.worker.submit(lambda: None).result(timeout=5)

    def test_confirmed_chunk_matches_direct_fusion_at_feedback_step(self):
        direct = TemporalFusionBuffer(self.config, clock=lambda: self.now)
        for buffer in (self.buffer, direct):
            first = buffer.begin_prediction()
            buffer.complete_prediction(first, [[1.], [2.], [3.]])
        data = np.array([[4.], [5.], [6.]])
        ticket = self.gate.submit(lambda: data, start_step=1)
        self.flush()
        self.assertEqual(len(self.buffer.raw_chunks), 1)
        self.now = 0.2
        expected = direct.complete_prediction(
            direct.begin_prediction(started_at=0, start_step=1), data,
            ready_at=0, switch_at=self.now)
        data.fill(99)
        got = self.gate.resolve(ticket, confirmed=True)
        self.assertEqual(got.switch_index, 1)
        self.assertEqual(got.ready_time_s, 0)
        np.testing.assert_array_equal(got.actions, expected.actions)
        np.testing.assert_array_equal(got.source_counts, [2, 2, 1])

    def test_rejected_early_and_expired_actions_never_enter_fusion(self):
        self.now = 0.3
        for step, confirmed in [(3, False), (4, True), (0, True)]:
            with self.subTest(step=step):
                ticket = self.gate.submit(lambda: np.ones((5, 1)), start_step=step)
                self.flush()
                self.assertIsNone(self.gate.resolve(ticket, confirmed=confirmed))
                self.assertEqual(self.buffer.raw_chunks, ())
                self.assertIsNone(self.buffer.latest)
                with self.assertRaisesRegex(ValueError, "cancelled"):
                    self.buffer.complete_prediction(ticket, [[9.]])

    def test_feedback_cannot_consume_another_ticket_or_be_replayed(self):
        ticket = self.gate.submit(lambda: [[4.]], start_step=0)
        self.flush()
        with self.assertRaisesRegex(ValueError, "stale"):
            self.gate.resolve(replace(ticket), confirmed=True)
        with self.assertRaisesRegex(RuntimeError, "outstanding"):
            self.gate.submit(lambda: [[5.]], start_step=0)
        self.assertIsNotNone(self.gate.resolve(ticket, confirmed=True))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.gate.resolve(ticket, confirmed=True)

    def test_running_prediction_misses_boundary_and_cannot_return_later(self):
        started, release = threading.Event(), threading.Event()

        def slow_prediction():
            started.set()
            if not release.wait(timeout=5):
                raise RuntimeError("controller waited on the worker")
            return [[100.]]

        try:
            late = self.gate.submit(slow_prediction, start_step=0)
            self.assertTrue(started.wait(timeout=5))
            self.assertIsNone(self.gate.resolve(late, confirmed=True))
            self.assertIsNone(self.gate.submit(lambda: [[3.]], start_step=0))
        finally:
            release.set()
        self.flush()
        next_ticket = self.gate.submit(lambda: [[7.]], start_step=0)
        self.flush()
        with self.assertRaisesRegex(ValueError, "stale"):
            self.gate.resolve(late, confirmed=True)
        result = self.gate.resolve(next_ticket, confirmed=True)
        np.testing.assert_array_equal(result.actions, [[7.]])

    def test_non_boolean_feedback_cannot_authorize_an_action(self):
        ticket = self.gate.submit(lambda: [[4.]], start_step=0)
        self.flush()
        self.assertIsNone(self.gate.resolve(ticket, confirmed="false"))
        self.assertEqual(self.buffer.raw_chunks, ())

    def test_invalid_chunk_preserves_previous_result(self):
        old = self.gate.submit(lambda: [[3.]], start_step=0)
        self.flush()
        previous = self.gate.resolve(old, confirmed=True)
        invalid = self.gate.submit(lambda: [[np.nan]], start_step=0)
        self.flush()
        with self.assertRaisesRegex(ValueError, "finite"):
            self.gate.resolve(invalid, confirmed=True)
        self.assertIs(self.buffer.latest, previous)
        self.assertEqual(len(self.buffer.raw_chunks), 1)
        with self.assertRaisesRegex(ValueError, "cancelled"):
            self.buffer.complete_prediction(invalid, [[4.]])

    def test_worker_failure_releases_ticket_and_allows_recovery(self):
        def failed_prediction():
            raise RuntimeError("model unavailable")

        ticket = self.gate.submit(failed_prediction, start_step=0)
        self.flush()
        with self.assertRaisesRegex(RuntimeError, "model unavailable"):
            self.gate.resolve(ticket, confirmed=True)
        with self.assertRaisesRegex(ValueError, "cancelled"):
            self.buffer.complete_prediction(ticket, [[1.]])
        recovered = self.gate.submit(lambda: [[3.]], start_step=0)
        self.flush()
        self.assertIsNotNone(self.gate.resolve(recovered, confirmed=True))
