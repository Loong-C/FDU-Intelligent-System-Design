import unittest

from board_calibration import region_preset
from instrument_geometry import InstrumentLayout
from instrument_logic import InstrumentLogic, InteractionConfig
from tests.helpers import packet


class StrumReliabilityTests(unittest.TestCase):
    def make_logic(self, layout=None, **options):
        self.now = 0.
        config = InteractionConfig(downstroke_only=True, **options)
        self.logic = InstrumentLogic(layout, config, clock=lambda: self.now)

    def step(self, t, y=.3, left=(.1, .5), delay=0.):
        self.now = t + delay
        return self.logic.process(packet(t, left=left, right=None if y is None else (.78, y)))

    def test_same_frame_selection_and_strum_compares_actual_crossing_to_dwell(self):
        for approach, expected in ((.09, True), (.04, False)):
            with self.subTest(approach=approach):
                self.make_logic()
                self.step(0.)
                self.step(approach, .35)
                state, events = self.step(.13, .65, delay=.11)
                self.assertTrue(state['selection_valid'])
                self.assertEqual(bool(events), expected)
                if expected:
                    self.assertAlmostEqual(events[0]['crossing_timestamp_monotonic_s'], .11)
                    self.assertAlmostEqual(events[0]['source_timestamp_monotonic_s'], .13)
                    self.assertAlmostEqual(events[0]['timestamp_monotonic_s'], .24)
                else:
                    self.assertEqual(self.step(.18, .7)[1], [])

    def test_crossing_during_dwell_is_not_replayed_after_a_later_threshold(self):
        self.make_logic()
        self.step(0.)
        self.step(.07, .45)
        self.step(.09, .52)
        state, events = self.step(.14, .60)
        self.assertTrue(state['selection_valid'])
        self.assertEqual(events, [])

    def test_narrow_calibration_accepts_same_board_sweep_and_rejects_true_jump(self):
        selection = [[.04, .2], [.6, .2], [.6, .8], [.04, .8]]
        for height in (.10, .40):
            box = [[.68, .5-height/2], [.90, .5-height/2], [.90, .5+height/2], [.68, .5+height/2]]
            layout = InstrumentLayout(preset=region_preset('narrow', selection, box))
            for start, end, dt, count in ((.47, .53, .04, 1), (.40, .60, .10, 1), (.30, .70, .02, 0)):
                with self.subTest(height=height, start=start, dt=dt):
                    self.make_logic(layout)
                    self.step(0., start)
                    self.step(.11, start)
                    state, events = self.step(.11+dt, end)
                    self.assertEqual(len(events), count)
                    if count:
                        self.assertEqual(events[0]['direction'], 'down')
                    else:
                        self.assertEqual(state['strum_reason'], 'strum_motion_outlier')

    def test_one_missed_sample_with_variable_cadence(self):
        for hz in (8, 10, 12.5, 15, 30):
            with self.subTest(hz=hz):
                self.make_logic(selection_grace_s=.18, strum_gap_s=.15, adaptive_grace=True)
                period = 1 / hz
                for i in range(6):
                    self.step(i * period)
                self.step(6 * period, None, left=None)
                state, events = self.step(7 * period, .7)
                self.assertAlmostEqual(state['frame_interval_s'], period)
                self.assertAlmostEqual(state['effective_selection_grace_s'], min(.30, max(.18, 2.5*period)))
                self.assertAlmostEqual(state['effective_strum_gap_s'], min(.30, max(.15, 2.5*period)))
                self.assertEqual(len(events), 1)

    def test_observed_dropout_can_span_more_than_one_frame_gap_but_ends_at_cap(self):
        for recovered, count in ((.60, 1), (.601, 0)):
            with self.subTest(recovered=recovered):
                self.make_logic(strum_gap_s=.15, adaptive_grace=True)
                for t in (0., .15, .30):
                    self.step(t)
                self.step(.45, None)
                state, events = self.step(recovered, .70)
                self.assertEqual(state['effective_strum_gap_s'], .30)
                self.assertEqual(len(events), count)
        self.make_logic(strum_gap_s=.15, adaptive_grace=True)
        for t in (0., .15, .30):
            self.step(t)
        self.assertEqual(self.step(.60, .7)[1], [])

    def test_disabled_grace_and_fixed_windows(self):
        for adaptive, window in ((True, 0.), (False, .15)):
            with self.subTest(adaptive=adaptive):
                self.make_logic(adaptive_grace=adaptive, strum_gap_s=window)
                for t in (0., .1, .2):
                    self.step(t)
                self.step(.3, None)
                state, events = self.step(.4, .7)
                self.assertEqual(state['effective_strum_gap_s'], window)
                self.assertEqual(events, [])

    def test_minimum_velocity_and_historical_mapping(self):
        for floor in (1, 48, 90):
            with self.subTest(floor=floor):
                self.make_logic(min_velocity=floor)
                self.step(0., .44)
                self.step(.11, .44)
                event, = self.step(.31, .56)[1]
                self.assertEqual(event['velocity'], floor)
        for invalid in (0, 128, True, 2.5):
            with self.assertRaises(ValueError):
                InteractionConfig(min_velocity=invalid)

    def test_flow_cannot_strum_with_an_unobserved_custom_node(self):
        self.make_logic(strum_node=17)
        self.step(0.)
        self.step(.11)
        self.now = .21
        p = packet(self.now, right=(.78, .7))
        hand = p['hands'][1]
        hand['landmark_xy_valid'] = [i != 17 for i in range(21)]
        state, events = self.logic.process(p)
        self.assertEqual(state['strum_reason'], 'right_hand_unreliable')
        self.assertEqual(events, [])

    def test_reported_hand_identity_conflict_breaks_the_gesture(self):
        for index in (0, 1):
            with self.subTest(hand=index):
                self.make_logic(selection_grace_s=.18, strum_gap_s=.15, adaptive_grace=True)
                self.step(0.)
                self.step(.11)
                self.now = .16
                p = packet(self.now, right=(.78, .7))
                p['hands'][index]['tracking_identity_conflict'] = True
                state, events = self.logic.process(p)
                self.assertEqual(state['reason'], 'ambiguous_hand_identity')
                self.assertFalse(state['selection_valid'])
                self.assertEqual(events, [])
                for t in (.20, .31):
                    self.assertEqual(self.step(t, .7)[1], [])
                self.assertEqual(self.step(.41, .3)[1], [])
                self.assertEqual([e['direction'] for e in self.step(.51, .7)[1]], ['down'])

    def test_unreliable_right_sample_bridges_only_its_own_id(self):
        for intermediate_id in (2, 17):
            with self.subTest(intermediate_id=intermediate_id):
                self.make_logic(strum_gap_s=.15, adaptive_grace=True)
                self.step(0.)
                self.step(.11)
                self.now = .16
                p = packet(self.now)
                p['hands'][1].update(track_id=intermediate_id, confidence=.4)
                state, events = self.logic.process(p)
                self.assertEqual(events, [])
                self.assertEqual(state['strum_reason'], 'strum_waiting_reacquisition' if intermediate_id == 2
                                 else 'strum_identity_changed')
                self.assertEqual(bool(self.step(.21, .7)[1]), intermediate_id == 2)
