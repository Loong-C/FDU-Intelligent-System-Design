import unittest

from instrument_logic import InstrumentLogic, InteractionConfig
from music import Performance
from tests.helpers import packet


class SelectionReacquisitionTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.logic = InstrumentLogic(config=InteractionConfig(selection_grace_s=.18, selection_reacquire_s=.5,
                                                              downstroke_only=True),
                                     clock=lambda: self.now)

    def step(self, t, left=(.1, .5), right=(.78, .3), track=1, unreliable=False, board='valid'):
        self.now = t
        p = packet(t, left=left, right=right, board=board)
        if left is not None:
            p['hands'][0].update(track_id=track, confidence=.2 if unreliable else .95)
        return self.logic.process(p)

    def lose_confirmed_selection(self):
        self.step(0.)
        self.assertTrue(self.step(.11)[0]['selection_valid'])
        self.assertTrue(self.step(.22, left=None)[0]['selection_valid'])
        state, events = self.step(.33, left=None, right=(.78, .7))
        self.assertFalse(state['selection_valid'])
        self.assertEqual(events, [])

    def test_same_hand_and_same_region_restore_only_on_fresh_evidence(self):
        self.lose_confirmed_selection()
        state, events = self.step(.44, right=(.78, .7))
        self.assertTrue(state['selection_valid'])
        self.assertEqual(state['selected_degree'], 1)
        self.assertEqual(events, [])
        self.assertEqual(self.logic.selection_ready_at, .44)
        self.assertEqual(self.step(.54, right=(.78, .3))[1], [])
        self.assertEqual([e['direction'] for e in self.step(.64, right=(.78, .7))[1]], ['down'])

    def test_exact_time_bound_and_no_extending_by_uncertain_observations(self):
        for t, valid in ((.61, True), (.611, False)):
            with self.subTest(t=t):
                self.setUp()
                self.lose_confirmed_selection()
                self.step(.47, unreliable=True)
                state, events = self.step(t)
                self.assertEqual(state['selection_valid'], valid)
                self.assertEqual(events, [])

    def test_partial_dwell_requires_return_in_same_cell_before_shorter_grace(self):
        for t, position, track, valid in ((.17, (.1, .5), 1, True), (.19, (.1, .5), 1, False),
                                          (.17, (.16, .5), 1, False), (.17, (.1, .5), 9, False)):
            with self.subTest(t=t, position=position, track=track):
                self.setUp()
                self.step(0.)
                state, events = self.step(.08, left=None)
                self.assertFalse(state['selection_valid'])
                self.assertEqual(events, [])
                state, events = self.step(t, left=position, right=(.78, .7), track=track)
                self.assertEqual(state['selection_valid'], valid)
                self.assertEqual(events, [])
                if valid:
                    self.assertEqual(self.logic.selection_ready_at, t)

    def test_contradictory_observation_performance_or_bad_frame_cancels_memory(self):
        for cause in ('outside', 'boundary', 'other_cell', 'other_track', 'unreliable_other_track',
                      'board_lost', 'board_invalid', 'performance', 'stale', 'frame_gap'):
            with self.subTest(cause=cause):
                self.setUp()
                self.lose_confirmed_selection()
                if cause == 'performance':
                    self.logic.set_performance(Performance(mode='melody'))
                elif cause == 'stale':
                    self.logic.process(packet(.11))
                elif cause == 'frame_gap':
                    self.step(.59, left=None)
                else:
                    changes = {'outside': dict(left=(.7, .9)), 'boundary': dict(left=(.12, .5)),
                               'other_cell': dict(left=(.16, .5)), 'other_track': dict(track=18),
                               'unreliable_other_track': dict(track=18, unreliable=True),
                               'board_lost': dict(board='lost'), 'board_invalid': dict(board='degraded')}
                    self.step(.37, **changes[cause])
                state, events = self.step(.60 if cause == 'frame_gap' else .44)
                self.assertFalse(state['selection_valid'])
                self.assertEqual(events, [])

    def test_opt_out_keeps_strict_reacquisition_for_historical_recordings(self):
        self.logic = InstrumentLogic(config=InteractionConfig(selection_grace_s=.18), clock=lambda: self.now)
        self.lose_confirmed_selection()
        self.assertEqual(self.step(.44)[0]['selection_reason'], 'dwelling')
        for invalid in (-.01, .501):
            with self.assertRaises(ValueError):
                InteractionConfig(selection_reacquire_s=invalid)
