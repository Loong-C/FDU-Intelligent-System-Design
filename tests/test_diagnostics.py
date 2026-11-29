import unittest
from unittest.mock import Mock

from hand_tracking import HandTracker
from interaction_diagnostics import InteractionDiagnostics
from instrument_logic import InstrumentLogic
from pipeline import PerceptionPipeline
from synthetic_input import board_image
from tests.helpers import packet


class DiagnosticTests(unittest.TestCase):
    def test_counts_samples_and_keeps_trigger_after_waiting(self):
        diagnostics = InteractionDiagnostics()
        p = packet(1.)
        p.update(interaction={'strum_reason': 'right_hand_missing'}, events=[])
        for _ in range(4):
            result = diagnostics.update(p)
        self.assertEqual(result['reason_frames']['right_hand_missing'], 4)
        self.assertEqual(len(result['recent_results']), 1)
        p.update(frame_id=1002, events=[{'event_id': 1}])
        p['interaction']['strum_reason'] = 'strum_triggered'
        diagnostics.update(p)
        p['events'] = []
        p['interaction']['strum_reason'] = 'strum_waiting_crossing'
        result = diagnostics.update(p)
        self.assertEqual(result['generated_events'], 1)
        self.assertEqual(result['recent_results'][-1]['reason'], 'strum_triggered')
        for i in range(30):
            p['interaction']['strum_reason'] = 'right_hand_missing' if i % 2 else 'selection_not_ready'
            result = diagnostics.update(p)
        self.assertEqual(len(result['recent_results']), 12)

    def test_pipeline_passes_capture_clock_to_real_tracker_contract(self):
        raw = board_image()
        hands = Mock(spec=HandTracker)
        hands.process.return_value = (raw, packet(10., left=None, right=None))
        hands.configuration.return_value = {'continuity_s': .18}
        pipeline = PerceptionPipeline(hands=hands, logic=InstrumentLogic(clock=lambda: 10.1))
        _, result = pipeline.process(raw, 1000., 10.)
        hands.process.assert_called_once_with(raw, 1000., timestamp_monotonic_s=10.)
        self.assertEqual(result['timestamp_monotonic_s'], 10.)
        self.assertIn('reason_frames', result['diagnostics'])
        self.assertEqual(pipeline.configuration()['hand_tracking'], {'continuity_s': .18})
