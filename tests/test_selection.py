"""Consolidated test suite: test_interaction.py, test_selection_latch.py, test_selection_reacquisition.py."""
import json
import unittest
from motionmuse.instrument.instrument_logic import InstrumentLogic, InteractionConfig
from motionmuse.instrument.instrument_geometry import InstrumentLayout
from tests.helpers import packet
from motionmuse.audio.music import Performance


class InteractionTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.logic = InstrumentLogic(clock=lambda: self.now)

    def step(self, t, **kwargs):
        self.now = t
        p = packet(t, **kwargs)
        state, events = self.logic.process(p)
        json.dumps([state, events], allow_nan=False)
        return state, events

    def arm(self):
        self.step(0)
        state, _ = self.step(.11)
        self.assertTrue(state['chord_valid'])

    def test_time_dwell_and_seven_chords(self):
        for chord, u in zip(('C', 'Dm', 'Em', 'F', 'G', 'Am', 'Bdim'), (.08, .16, .24, .32, .40, .48, .56)):
            self.setUp()
            self.assertFalse(self.step(0, left=(u, .5))[0]['chord_valid'])
            self.assertFalse(self.step(.09, left=(u, .5))[0]['chord_valid'])
            state, _ = self.step(.10, left=(u, .5))
            self.assertEqual(state['current_chord'], chord)
            self.assertTrue(state['chord_valid'])

    def test_stationary_and_boundary_jitter(self):
        self.arm()
        for i in range(1, 101):
            state, events = self.step(.11+i*.02, left=(.12+(-1)**i*.005, .5), right=(.78, .5+(-1)**i*.025))
            self.assertEqual(state['current_chord'], 'C')
            self.assertEqual(events, [])
        self.step(2.15, left=(.40, .5))
        self.assertEqual(self.step(2.26, left=(.40, .5))[0]['current_chord'], 'G')

    def test_fingertip_selects_with_palm_outside_and_without_right_hand(self):
        # A finger reaches onto the board while the knuckles stay below its edge.
        # Uniform synthetic landmarks previously hid this real holding posture.
        for flipped in (False, True):
            layout = InstrumentLayout(flip_u=flipped)
            for chord, u in zip(('C', 'Dm', 'Em', 'F', 'G', 'Am', 'Bdim'), (.08, .16, .24, .32, .40, .48, .56)):
                self.logic = InstrumentLogic(layout, clock=lambda: self.now)
                for t in (0., .05, .11):
                    self.now = t
                    p = packet(t, left=layout.local((u, -.2)), right=None)
                    p['hands'][0]['landmarks_instrument_uv'][8] = list(layout.local((u, .5)))
                    state, events = self.logic.process(p)
                    self.assertEqual(events, [])
                    if t < .1:
                        self.assertFalse(state['chord_valid'])
                        self.assertEqual(state['chord_reason'], 'dwelling')
                self.assertTrue(state['chord_valid'])
                self.assertEqual(state['current_chord'], chord)
                self.assertEqual(state['chord_point_uv'], list(layout.local((u, .5))))
                self.assertEqual(state['chord_reason'], 'selected')
                self.assertEqual(state['chord_dwell_progress'], 1.)

    def test_selection_diagnostics_and_right_hand_cannot_select_chords(self):
        cases = [({'left': None, 'right': (.1, .5)}, 'left_hand_missing'),
                 ({'left': (.1, -.2)}, 'outside_chord_regions'),
                 ({'left': (.12, .5)}, 'chord_boundary'),
                 ({'board': 'held'}, 'board_or_service_unavailable')]
        for kwargs, reason in cases:
            self.setUp()
            state, events = self.step(0, **kwargs)
            self.assertFalse(state['chord_valid'])
            self.assertEqual(state['chord_reason'], reason)
            self.assertEqual(events, [])
        self.setUp()
        self.arm()
        state, _ = self.step(.15, left=None)
        self.assertIsNone(state['chord_point_uv'])
        self.assertEqual(state['chord_dwell_progress'], 0.)
        self.assertTrue(state['chord_stale'])

    def test_explicit_knuckle_control_remains_supported(self):
        self.logic = InstrumentLogic(config=InteractionConfig(chord_nodes=(5, 9, 13, 17)),
                                     clock=lambda: self.now)
        for t in (0., .11):
            self.now = t
            p = packet(t, right=None)
            p['hands'][0]['landmarks_instrument_uv'][8] = [.8, -.2]
            state, _ = self.logic.process(p)
        self.assertTrue(state['chord_valid'])
        self.assertEqual(state['current_chord'], 'C')
        self.assertEqual(state['chord_point_uv'], [.1, .5])

    def test_fast_down_up_once_and_cooldown(self):
        self.arm()
        self.step(.15, right=(.78, .48))
        _, events = self.step(.19, right=(.78, .65))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['direction'], 'down')
        self.assertEqual(events[0]['chord'], 'C')
        self.assertTrue(1 <= events[0]['velocity'] <= 127)
        self.assertEqual(self.step(.23, right=(.78, .3))[1], [])
        self.step(.27, right=(.78, .65))
        self.step(.38, right=(.78, .65))
        _, events = self.step(.43, right=(.78, .3))
        self.assertEqual(events[0]['direction'], 'up')
        self.assertEqual(events[0]['event_id'], 2)

    def test_slow_crossing(self):
        self.arm()
        for i in range(1, 31):
            self.assertEqual(self.step(.11+i*.1, right=(.78, .3+i*.01))[1], [])

    def test_loss_board_hand_and_recovery(self):
        for failure in ({'board': 'held'}, {'board': 'lost'}, {'left': None}, {'right': None}):
            self.setUp()
            self.arm()
            self.assertEqual(self.step(.15, **failure)[1], [])
            self.assertEqual(self.step(.2, right=(.78, .65))[1], [])
            self.assertEqual(self.step(.31, right=(.78, .65))[1], [])
            self.assertEqual(self.step(.36, right=(.78, .3))[1][0]['direction'], 'up')

    def test_stale_reordered_large_gap_and_track_change(self):
        self.arm()
        p = packet(.15, right=(.78, .65))
        p['hands'][1]['track_id'] = 3
        self.now = .15
        self.assertEqual(self.logic.process(p)[1], [])
        self.assertEqual(self.logic.process(p)[1], [])
        self.assertEqual(self.step(.8, right=(.78, .65))[1], [])
        self.now = 2.
        self.assertEqual(self.logic.process(packet(.9, right=(.78, .3)))[1], [])

    def test_invalid_points_confidence_and_identity(self):
        for kind in ('nan', 'low', 'duplicate', 'switch', 'jump'):
            self.setUp()
            self.arm()
            p = packet(.15, right=(.78, .65))
            if kind == 'nan':
                p['hands'][1]['landmarks_instrument_uv'][self.logic.config.strum_node][0] = float('nan')
            elif kind == 'low':
                p['hands'][0]['confidence'] = .1
            elif kind == 'duplicate':
                p['hands'][1]['handedness'] = 'Left'
            elif kind == 'switch':
                p['hands'][0]['handedness'], p['hands'][1]['handedness'] = 'Right', 'Left'
            else:
                p['hands'][1]['landmarks_instrument_uv'][self.logic.config.strum_node][1] = .85
            self.now = .15
            state, events = self.logic.process(p)
            self.assertEqual(events, [], kind)
            json.dumps(state, allow_nan=False)

    def test_sample_rate_independence_and_dropped_frames(self):
        for fps in (10, 20, 30, 60):
            self.setUp()
            events = []
            for i in range(int(fps*.8)):
                t = i/fps
                v = .3 if t < .2 else min(.7, .3+(t-.2)*2)
                events.extend(self.step(t, right=(.78, v))[1])
            self.assertEqual(len(events), 1, fps)
            self.assertEqual(events[0]['direction'], 'down')

    def test_flip_layout_keeps_anatomical_roles(self):
        self.logic = InstrumentLogic(InstrumentLayout(flip_u=True), clock=lambda: self.now)
        self.step(0, left=(.9, .5), right=(.22, .3))
        self.step(.11, left=(.9, .5), right=(.22, .3))
        self.assertEqual(self.step(.2, left=(.9, .5), right=(.22, .65))[1][0]['chord'], 'C')

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            InteractionConfig(max_gap_s=0)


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


if __name__ == '__main__':
    unittest.main()
