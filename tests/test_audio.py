import json
import unittest
import numpy as np
from audio_engine import AudioEngine, MockAudioBackend


def event(i=1, chord='C', direction='down', velocity=90, t=10.):
    return {'event_id': i, 'source_frame_id': i, 'timestamp_monotonic_s': t,
            'chord': chord, 'direction': direction, 'velocity': velocity}


class AudioTests(unittest.TestCase):
    def make(self, clock=lambda: 10., **kwargs):
        backend = MockAudioBackend()
        engine = AudioEngine(backend, clock=clock, **kwargs)
        self.addCleanup(engine.close)
        return engine, backend

    def test_exactly_once_with_metadata_and_overlap(self):
        engine, backend = self.make()
        for i, chord in enumerate(('C', 'G', 'Am', 'F'), 1):
            e = event(i, chord, 'up' if i % 2 else 'down')
            self.assertTrue(engine.submit(e))
            self.assertFalse(engine.submit(e))
        block = backend.pump()
        self.assertEqual([e['chord'] for e in backend.events], ['C', 'G', 'Am', 'F'])
        self.assertEqual([e['velocity'] for e in backend.events], [90]*4)
        self.assertEqual(len(engine.voices), 4)
        self.assertGreater(np.max(np.abs(block)), 0)
        backend.pump()
        self.assertEqual(len(backend.events), 4)
        self.assertEqual(engine.snapshot()['duplicate_events'], 4)

    def test_amplitude_and_direction(self):
        low, lb = self.make()
        high, hb = self.make()
        low.submit(event(velocity=20))
        high.submit(event(velocity=100))
        np.testing.assert_allclose(hb.pump(), lb.pump()*5, atol=1e-7)
        self.assertFalse(np.allclose(high.sound_bank.get_sound(event(direction='up')), high.sound_bank.get_sound(event(direction='down'))))

    def test_bounded_queue_and_stale_events(self):
        engine, backend = self.make(queue_size=1)
        self.assertTrue(engine.submit(event()))
        self.assertFalse(engine.submit(event(2)))
        self.assertEqual(engine.snapshot()['queue_depth'], 1)
        backend.pump()
        self.assertFalse(engine.submit(event(3, t=9)))
        backend.pump()
        self.assertEqual(len(backend.events), 1)
        stats = engine.snapshot()
        self.assertEqual(stats['dropped_events'], 2)
        self.assertEqual(stats['drop_reasons']['queue_full'], 1)
        self.assertEqual(stats['drop_reasons']['source_expired'], 1)
        json.dumps(stats, allow_nan=False)

    def test_slow_inference_keeps_fresh_decision_and_reports_separate_latencies(self):
        now = [10.220]
        engine, backend = self.make(clock=lambda: now[0])
        e = dict(event(t=10.210), source_timestamp_monotonic_s=10.)
        self.assertTrue(engine.submit(e))
        now[0] = 10.235
        backend.pump()
        self.assertEqual(backend.events, [e])
        stats = engine.snapshot()
        for percentile in ('p50', 'p95'):
            self.assertAlmostEqual(stats[f'event_to_callback_ms_{percentile}'], 25.)
            self.assertAlmostEqual(stats[f'source_to_callback_ms_{percentile}'], 235.)
            self.assertAlmostEqual(stats[f'queue_wait_ms_{percentile}'], 15.)

    def test_source_expiry_checked_on_submit_and_again_before_playback(self):
        now = [10.]
        engine, backend = self.make(clock=lambda: now[0])
        stale = dict(event(), source_timestamp_monotonic_s=9.64)
        self.assertFalse(engine.submit(stale))
        self.assertFalse(engine.submit(stale))
        self.assertTrue(engine.submit(dict(event(2), source_timestamp_monotonic_s=9.66)))
        now[0] = 10.03
        backend.pump()
        self.assertEqual(backend.events, [])
        stats = engine.snapshot()
        self.assertEqual(stats['drop_reasons']['source_expired'], 2)
        self.assertEqual(stats['duplicate_events'], 1)

    def test_queue_expiry_uses_enqueue_time_and_expired_ids_cannot_replay(self):
        now = [10.]
        engine, backend = self.make(clock=lambda: now[0])
        self.assertTrue(engine.submit(event(t=9.78)))  # Legacy single timestamp.
        now[0] = 10.01
        backend.pump()
        self.assertTrue(engine.submit(event(2, t=10.01)))
        now[0] = 10.22
        backend.pump()
        self.assertFalse(engine.submit(event(2, t=10.22)))
        backend.pump()
        self.assertEqual(backend.events, [event(t=9.78)])
        stats = engine.snapshot()
        self.assertEqual(stats['drop_reasons']['queue_expired'], 1)
        self.assertEqual(stats['drop_reasons']['source_expired'], 0)
        self.assertEqual(stats['duplicate_events'], 1)

    def test_revision_drop_counts_both_pending_and_late_old_events(self):
        engine, backend = self.make()
        self.assertTrue(engine.submit(event()))
        engine.set_performance_revision(1)
        self.assertFalse(engine.submit(event(2)))
        backend.pump()
        self.assertEqual(backend.events, [])
        self.assertEqual(engine.snapshot()['drop_reasons']['revision_mismatch'], 2)

    def test_unavailable_device_is_reported(self):
        class Broken(MockAudioBackend):
            def start(self, *args):
                raise RuntimeError('No output device')
        engine = AudioEngine(Broken())
        self.addCleanup(engine.close)
        self.assertEqual(engine.snapshot()['status'], 'error')
        self.assertFalse(engine.submit(event()))
        self.assertIn('No output device', engine.snapshot()['error'])
        self.assertEqual(engine.snapshot()['drop_reasons']['backend_unavailable'], 1)

    def test_backend_error_while_queued_is_not_counted_as_playback(self):
        engine, backend = self.make()
        self.assertTrue(engine.submit(event()))
        backend.error = 'disconnected'
        backend.pump()
        stats = engine.snapshot()
        self.assertEqual(stats['status'], 'error')
        self.assertEqual(stats['played_events'], 0)
        self.assertEqual(stats['drop_reasons']['backend_unavailable'], 1)

    def test_invalid_event_and_disabled(self):
        engine, backend = self.make(enabled=False)
        self.assertFalse(engine.submit(event()))
        self.assertEqual(engine.snapshot()['status'], 'disabled')
        engine, backend = self.make()
        invalid = (event(chord='Dm'), event(velocity=0), event(direction='side'), event(t=float('nan')),
                   dict(event(), source_timestamp_monotonic_s=float('inf')), event(t=11.))
        for bad in invalid:
            self.assertFalse(engine.submit(bad))
        self.assertEqual(engine.snapshot()['drop_reasons']['invalid_event'], len(invalid))
