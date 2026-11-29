import unittest
from aruco_tracking import ArucoBoardTracker, TrackingConfig
from instrument_logic import InstrumentLogic, InteractionConfig
from tests.helpers import packet
from tests.plane_fixtures import six_marker_board, render_board


class TemporalStrumTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.logic = InstrumentLogic(config=InteractionConfig(selection_grace_s=.18, strum_gap_s=.15), clock=lambda:self.now)
        self.step(0.)
        self.step(.11)

    def step(self, t, **kw):
        self.now = t
        return self.logic.process(packet(t, **kw))

    def test_missing_right_bridges_short_gap_only(self):
        self.assertEqual(self.step(.16, right=None)[1], [])
        self.assertEqual(len(self.step(.23, right=(.78,.7))[1]), 1)
        self.setUp()
        self.step(.16, right=None)
        self.assertEqual(self.step(.28, right=(.78,.7))[1], [])

    def test_left_selection_survives_short_dropout_but_expires(self):
        state, events = self.step(.20, left=None, right=(.78,.7))
        self.assertEqual(len(events), 1)
        self.assertEqual(state['selection_reason'], 'selection_temporarily_held')
        self.assertFalse(self.step(.31, left=None)[0]['selection_valid'])

    def test_left_returns_within_selection_grace(self):
        self.step(.20, left=None)
        state, events = self.step(.28, right=(.78, .7))
        self.assertTrue(state['selection_valid'])
        self.assertEqual([event['direction'] for event in events], ['down'])

    def test_left_returns_after_selection_grace(self):
        self.step(.20, left=None)
        state, events = self.step(.32, right=(.78, .7))
        self.assertFalse(state['selection_valid'])
        self.assertEqual(state['selection_reason'], 'dwelling')
        self.assertEqual(events, [])
        state, events = self.step(.43, right=(.78, .3))
        self.assertTrue(state['selection_valid'])
        self.assertEqual(events, [])
        self.assertEqual([event['direction'] for event in self.step(.53, right=(.78, .7))[1]], ['down'])

    def test_predicted_pose_allows_motion_without_fabricating_events(self):
        self.assertEqual(self.step(.16, board='predicted')[1], [])
        self.assertEqual(len(self.step(.23, board='predicted', right=(.78,.7))[1]), 1)
        self.assertEqual(self.step(.30, board='lost', right=(.78,.3))[1], [])

    def test_pose_prediction_expires_from_last_observed_pose(self):
        tracker = ArucoBoardTracker(board=six_marker_board(), config=TrackingConfig(prediction_s=.3))
        self.assertEqual(tracker.process(render_board(), 1.)['status'], 'valid')
        empty = render_board(visible=[])
        self.assertEqual(tracker.process(empty, 1.1)['status'], 'predicted')
        self.assertEqual(tracker.process(empty, 1.29)['status'], 'predicted')
        self.assertEqual(tracker.process(empty, 1.31)['status'], 'lost')

    def test_new_right_identity_never_completes_old_gesture(self):
        self.step(.16, right=None)
        self.now = .23
        p = packet(.23, right=(.78,.7))
        p['hands'][1]['track_id'] = 99
        self.assertEqual(self.logic.process(p)[1], [])
