import unittest

from instrument_logic import InstrumentLogic, InteractionConfig
from music import Performance
from tests.helpers import packet


class SelectionLatchTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        config = InteractionConfig(selection_latch=True, downstroke_only=True,
                                   selection_grace_s=.18, strum_gap_s=.15, adaptive_grace=True)
        self.logic = InstrumentLogic(config=config, clock=lambda: self.now)
        self.step(0.)
        self.step(.11)

    def step(self, t, left=(.10, .5), y=.3, left_id=1, right_id=2, weak=False, conflict=False,
             board='valid', status='running'):
        self.now = t
        p = packet(t, left=left, right=(.78, y) if y is not None else None, board=board)
        p['status'] = status
        for h in p['hands']:
            if h['handedness'] == 'Left':
                h.update(track_id=left_id, confidence=.2 if weak else .95)
            else:
                h.update(track_id=right_id, tracking_identity_conflict=conflict)
        return self.logic.process(p)

    def test_long_loss_and_uncertain_observations_keep_the_confirmed_note(self):
        for i in range(2, 10):
            # An uncertain model observation far outside the cell provides no selection command.
            left = (.85, .9) if i % 2 else None
            state, events = self.step(i/10, left=left, weak=True)
            self.assertTrue(state['selection_latched'])
            self.assertTrue(state['selection_valid'])
            self.assertEqual(state['selection_reason'], 'selection_latched')
            self.assertEqual(events, [])
        state, events = self.step(1., left=None, y=.7)
        self.assertEqual([event['degree'] for event in events], [1])
        state, events = self.step(1.1, left_id=9, y=.3)
        self.assertFalse(state['selection_latched'])
        self.assertTrue(state['selection_valid'])
        self.assertEqual(state['selection_reason'], 'selected')
        self.assertEqual(events, [])
        self.assertEqual(len(self.step(1.2, left_id=9, y=.7)[1]), 1)

    def test_sustained_exit_clears_note_and_weak_subsequent_frames_do_not_restore_it(self):
        self.step(.20, left=None)
        state, events = self.step(.30, left=(.85, .9), y=.7, left_id=13)
        self.assertEqual(state['selection_reason'], 'selection_releasing')
        self.assertEqual([event['degree'] for event in events], [1])
        state, events = self.step(.40, left=(.85, .9), y=.7, left_id=13)
        self.assertEqual(state['selection_reason'], 'outside_chord_regions')
        self.assertIsNone(state['selected_degree'])
        self.assertEqual(events, [])
        self.assertEqual(self.step(.5, weak=True, y=.7)[1], [])
        self.assertEqual(self.step(.60)[0]['selection_reason'], 'dwelling')

    def test_reliable_new_cell_requires_its_own_dwell(self):
        self.step(.2, left=None)
        state, events = self.step(.28, left=(.16, .5), left_id=14, y=.7)
        self.assertEqual(state['candidate_degree'], 2)
        self.assertTrue(state['selection_valid'])
        self.assertEqual(state['selection_reason'], 'selection_changing')
        self.assertEqual(state['selected_degree'], 1)
        self.assertEqual([e['degree'] for e in events], [1])
        state, events = self.step(.4, left=(.16, .5), left_id=14, y=.3)
        self.assertEqual(state['selected_degree'], 2)
        self.assertEqual(events, [])
        self.assertEqual([e['degree'] for e in self.step(.50, left=None, y=.7)[1]], [2])

    def test_crossing_on_the_confirmation_frame_uses_the_note_active_at_the_axis(self):
        for target, next_degree in (((.16, .5), 2), ((.85, .9), None)):
            for approach, end, expected in ((.45, .65, 1), (.35, .55, next_degree)):
                with self.subTest(target=target, approach=approach):
                    self.setUp()
                    self.step(.20, left=target, y=.3)
                    self.step(.25, left=target, y=approach)
                    state, events = self.step(.33, left=target, y=end)
                    self.assertEqual(state['selected_degree'], next_degree)
                    self.assertEqual([e['degree'] for e in events], [] if expected is None else [expected])
                    if events:
                        self.assertAlmostEqual(events[0]['crossing_timestamp_monotonic_s'],
                                               .27 if expected == 1 else .31)

    def test_pending_axis_crossing_keeps_its_note_until_the_opposite_threshold(self):
        for target, next_degree in (((.16, .5), 2), ((.85, .9), None)):
            for touches_axis in (False, True):
                with self.subTest(target=target, touches_axis=touches_axis):
                    self.setUp()
                    self.step(.20, left=target, y=.3)
                    self.step(.24, left=target, y=.45)
                    self.assertEqual(self.step(.28, left=target, y=.50 if touches_axis else .52)[1], [])
                    state, events = self.step(.31, left=target, y=.53)
                    self.assertEqual(state['selected_degree'], next_degree)
                    self.assertEqual(events, [])
                    event, = self.step(.34, left=target, y=.65)[1]
                    self.assertEqual(event['degree'], 1)
                    self.assertLess(event['crossing_timestamp_monotonic_s'], .30)
                    self.assertEqual(self.step(.38, left=target, y=.7)[1], [])

    def test_single_frame_cell_change_or_exit_never_clears_the_note(self):
        for position, reason in (((.16, .5), 'selection_changing'), ((.11, .82), 'selection_releasing')):
            with self.subTest(reason=reason):
                self.setUp()
                state, _ = self.step(.20, left=position)
                self.assertEqual(state['selection_reason'], reason)
                self.assertTrue(state['selection_valid'])
                state, events = self.step(.28, y=.7)
                self.assertEqual(state['selection_reason'], 'selected')
                self.assertEqual([event['degree'] for event in events], [1])

    def test_missing_or_uncertain_left_breaks_exit_and_change_confirmation(self):
        for position, reason in (((.85, .9), 'selection_releasing'), ((.16, .5), 'selection_changing')):
            for unknown in (dict(left=None), dict(left=position, weak=True)):
                with self.subTest(position=position, unknown=unknown):
                    self.setUp()
                    self.step(.20, left=position)
                    self.assertTrue(self.step(.28, **unknown)[0]['selection_latched'])
                    state, _ = self.step(.35, left=position)
                    self.assertEqual(state['selection_reason'], reason)
                    self.assertEqual(state['selected_degree'], 1)
                    state, _ = self.step(.46, left=position)
                    self.assertEqual(state['selected_degree'], 2 if reason == 'selection_changing' else None)

    def test_right_hand_observation_remains_required(self):
        self.step(.20, left=None)
        self.assertEqual(self.step(.30, left=None, y=None)[1], [])
        self.assertEqual(self.step(.40, left=None, y=.7, right_id=7)[1], [])
        self.assertEqual(self.step(.50, left=None, y=.7, right_id=7)[1], [])

    def test_global_invalidation_releases_latched_note(self):
        for cause in ('lost', 'degraded', 'service', 'stale', 'frame_gap', 'performance', 'conflict'):
            with self.subTest(cause=cause):
                self.setUp()
                self.step(.19, left=None)
                if cause in ('lost', 'degraded'):
                    state, _ = self.step(.24, left=None, board=cause)
                elif cause == 'service':
                    state, _ = self.step(.24, left=None, status='stopped')
                elif cause == 'performance':
                    self.logic.set_performance(Performance(mode='melody'))
                    state, _ = self.step(.24, left=None)
                elif cause == 'stale':
                    state, _ = self.logic.process(packet(.11))
                elif cause == 'frame_gap':
                    state, _ = self.step(.46, left=None)
                else:
                    state, _ = self.step(.24, left=None, conflict=True)
                self.assertFalse(state['selection_latched'])
                self.assertIsNone(state['selected_degree'])
                state, events = self.step(self.now + .10, left=None, y=.7)
                self.assertFalse(state['selection_valid'])
                self.assertEqual(events, [])

    def test_historical_configuration_keeps_a_bounded_hold(self):
        self.logic = InstrumentLogic(config=InteractionConfig(selection_grace_s=.18), clock=lambda: self.now)
        self.step(0.)
        self.step(.11)
        state, _ = self.step(.20, left=None)
        self.assertEqual(state['selection_reason'], 'selection_temporarily_held')
        self.assertFalse(state['selection_latched'])
        state, events = self.step(.32, left=None, y=.7)
        self.assertFalse(state['selection_valid'])
        self.assertEqual(events, [])
        with self.assertRaises(ValueError):
            InteractionConfig(selection_latch='yes')
