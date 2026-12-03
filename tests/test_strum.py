"""Consolidated test suite: test_thumb_strum.py, test_strum_trajectory.py, test_temporal_strum.py, test_strum_reliability.py, test_image_strum_motion.py, test_diagnostics.py."""
import unittest
from motionmuse.instrument.instrument_logic import InstrumentLogic
from tests.helpers import packet
import numpy as np
from motionmuse.instrument.board_calibration import region_preset
from motionmuse.instrument.instrument_geometry import InstrumentLayout, project
from motionmuse.instrument.instrument_logic import InstrumentLogic, InteractionConfig
from motionmuse.pipeline import annotate_instrument
from motionmuse.vision.aruco_tracking import ArucoBoardTracker, TrackingConfig
from tests.plane_fixtures import six_marker_board, render_board
from motionmuse.instrument.instrument_geometry import InstrumentLayout
import math
from unittest.mock import Mock
from motionmuse.vision.hand_tracking import HandTracker
from motionmuse.instrument.interaction_diagnostics import InteractionDiagnostics
from motionmuse.pipeline import PerceptionPipeline
from motionmuse.synthetic_input import board_image


class ThumbStrumTests(unittest.TestCase):
    def run_motion(self, moving_node):
        now = [0.]
        logic = InstrumentLogic(clock=lambda: now[0])
        events = []
        for t, y in ((0., .3), (.11, .3), (.21, .7)):
            now[0] = t
            p = packet(t, right=(.78, .3))
            right = p['hands'][1]
            right['landmarks_instrument_uv'][moving_node] = [.78, y]
            state, emitted = logic.process(p)
            events.extend(emitted)
        return state, events

    def test_thumb_crossing_triggers_with_stationary_index(self):
        state, events = self.run_motion(4)
        self.assertEqual(state['strum_point_uv'], [.78, .7])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['direction'], 'down')
        self.assertEqual(events[0]['chord'], 'C')

    def test_index_crossing_does_not_trigger_with_stationary_thumb(self):
        state, events = self.run_motion(8)
        self.assertEqual(state['strum_point_uv'], [.78, .3])
        self.assertEqual(events, [])


class TrajectoryTests(unittest.TestCase):
    def setup_logic(self, flipped=False, matrix=None, legacy=False):
        self.now = 0.
        self.matrix = np.eye(3) if matrix is None else matrix
        selection = project([[0, 0], [1, 0], [1, 1], [0, 1]], self.matrix)
        strum = project([[2, 0], [3, 0], [3, 1], [2, 1]], self.matrix)
        self.layout = InstrumentLayout(flip_u=flipped, preset=region_preset('gesture', selection, strum))
        self.logic = InstrumentLogic(self.layout, InteractionConfig(strum_path_enabled=not legacy), clock=lambda: self.now)

    def at(self, p):
        return self.layout.local(project([p], self.matrix)[0])

    def step(self, t, x=.5, y=.3, left=True, right=True, board='valid', identity=2):
        self.now = t
        p = packet(t, left=self.at((.07, .5)) if left else None,
                   right=self.at((2+x, y)) if right else None, board=board)
        if right:
            p['hands'][-1]['track_id'] = identity
        return self.logic.process(p)

    def arm(self, y=.3, x=.5):
        self.step(0, x=x, y=y)
        self.assertTrue(self.step(.11, x=x, y=y)[0]['selection_valid'])

    def test_fast_sweeps_with_no_sample_inside_region_both_directions_and_transforms(self):
        matrices = [np.eye(3), np.array([[.2, -.7, .1], [.8, .15, -.4], [.02, .01, 1]])]
        for matrix in matrices:
            for flip in (False, True):
                for start, end in ((.15, .85), (-.1, 1.1)):
                    with self.subTest(flip=flip, start=start):
                        self.setup_logic(flip, matrix)
                        self.arm(start)
                        state, events = self.step(.24, y=end)
                        self.assertEqual(len(events), 1)
                        self.assertEqual(events[0]['direction'], 'down')
                        self.assertEqual(state['strum_reason'], 'strum_triggered')
                        self.assertEqual(self.step(.3, y=end)[1], [])
                        self.assertEqual(self.step(.43, y=start)[1][0]['direction'], 'up')

    def test_legacy_rule_reproduces_missed_fast_sweep(self):
        self.setup_logic(legacy=True)
        self.arm(.15)
        self.assertEqual(self.step(.24, y=.85)[1], [])

    def test_passing_next_to_axis_or_along_same_side_never_triggers(self):
        self.setup_logic()
        self.arm(.35, x=1.15)
        state, events = self.step(.21, x=1.15, y=.65)
        self.assertEqual(events, [])
        self.assertEqual(state['strum_reason'], 'strum_missed_axis')
        self.setup_logic()
        self.arm(.3)
        self.assertEqual(self.step(.21, x=.8, y=.3)[1], [])

    def test_curved_path_does_not_use_imaginary_anchor_to_endpoint_shortcut(self):
        self.setup_logic()
        self.arm(.3, x=-.2)
        self.assertEqual(self.step(.21, x=-.2, y=.52)[1], [])
        self.assertEqual(self.step(.31, x=.2, y=.54)[1], [])
        self.assertEqual(self.step(.41, x=.2, y=.7)[1], [])

    def test_real_axis_crossing_is_remembered_until_hysteresis_threshold(self):
        self.setup_logic()
        self.arm(.3)
        self.assertEqual(self.step(.21, y=.52)[1], [])
        self.assertEqual(self.step(.25, y=.54)[1], [])
        self.assertEqual(len(self.step(.29, y=.65)[1]), 1)
        for i in range(6):
            self.assertEqual(self.step(.32+i*.03, y=.5+(-1)**i*.025)[1], [])

    def test_return_across_axis_clears_pending_crossing_in_both_directions(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                self.setup_logic()
                self.arm(.5-.2*direction, x=.90)
                self.assertEqual(self.step(.16, x=.90, y=.5+.02*direction)[1], [])
                self.assertEqual(self.step(.19, x=.90, y=.5-.02*direction)[1], [])
                self.assertEqual(self.step(.23, x=1.15, y=.5-.02*direction)[1], [])
                state, events = self.step(.27, x=1.15, y=.5+.16*direction)
                self.assertEqual(events, [])
                self.assertEqual(state['strum_reason'], 'strum_missed_axis')

    def test_axis_touch_keeps_the_approach_side_until_the_next_sample(self):
        self.setup_logic()
        self.arm(.30, x=1.15)
        self.assertEqual(self.step(.16, x=1.15, y=.52)[1], [])
        self.assertEqual(self.step(.20, x=.90, y=.52)[1], [])
        self.assertEqual(self.step(.24, x=.90, y=.50)[1], [])
        state, events = self.step(.28, x=.90, y=.65)
        self.assertEqual(events, [])
        self.assertEqual(state['strum_reason'], 'strum_missed_axis')

        self.setup_logic()
        self.arm(.30)
        self.assertEqual(self.step(.21, y=.50)[1], [])
        self.assertEqual(self.step(.29, y=.65)[1][0]['direction'], 'down')

    def test_missing_data_and_outliers_cannot_be_bridged(self):
        for failure in ({'right':False}, {'left':False}, {'board':'held'}, {'board':'lost'}, {'identity':8}):
            self.setup_logic()
            self.arm(.15)
            self.assertEqual(self.step(.16, y=.4, **failure)[1], [])
            self.assertEqual(self.step(.24, y=.85)[1], [])
        self.setup_logic()
        self.arm(.15)
        state, events = self.step(.12, y=.85)
        self.assertEqual(events, [])
        self.assertEqual(state['strum_reason'], 'strum_motion_outlier')

    def test_diagnostics_separate_missing_right_from_unselected_left(self):
        self.setup_logic()
        self.arm()
        self.assertEqual(self.step(.2, right=False)[0]['strum_reason'], 'right_hand_missing')
        self.assertEqual(self.step(.3, left=False)[0]['strum_reason'], 'selection_not_ready')
        self.setup_logic()
        self.arm()
        self.assertEqual(self.step(.2, x=2)[0]['strum_reason'], 'outside_strum_zone')


class SelectionInteriorTests(unittest.TestCase):
    def test_each_cell_selects_across_its_interior_without_touching_boundary(self):
        for flip in (False, True):
            layout = InstrumentLayout(flip_u=flip)
            for degree in range(1, 8):
                for x in (.1, .5, .9):
                    for y in (.1, .5, .9):
                        now = [0.]
                        logic = InstrumentLogic(layout, clock=lambda: now[0])
                        position = layout.local((.04+(degree-1+x)*.08, .2+y*.6))
                        for t in (0, .11):
                            now[0] = t
                            state, events = logic.process(packet(t, left=position, right=None))
                        self.assertTrue(state['selection_valid'], (degree, x, y))
                        self.assertEqual(state['selected_degree'], degree)
                        self.assertEqual(events, [])

    def test_overlay_fills_selected_polygon_instead_of_only_outline(self):
        layout = InstrumentLayout()
        p = packet(0, left=None, right=None)
        p['instrument'].update(markers=[], homography_instrument_to_camera=[[460, 0, 90], [0, 300, 90], [0, 0, 1]])
        p['interaction'] = dict(selected_degree=1, selection_valid=True)
        image = annotate_instrument(np.zeros((480, 640, 3), np.uint8), p, layout)
        y = int(90+.35*300)
        active = image[y, int(90+.08*460)]
        inactive = image[y, int(90+.16*460)]
        self.assertTrue(np.any(active))
        self.assertGreater(int(active[2]), int(inactive[2]))
        self.assertGreater(int(inactive[0]), int(active[0]))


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


class ImageStrumMotionTests(unittest.TestCase):
    def start(self, scale=50., space='image', path_enabled=True):
        # Use identical screen geometry with two calibrations for the number of pixels per board V unit.
        self.scale = scale
        self.homography = np.array([[1/640, 0., 0.], [0., 1/scale, .5-240/scale], [0., 0., 1.]])
        selection = [[.04, .2], [.6, .2], [.6, .8], [.04, .8]]
        top, bottom = .5-100/scale, .5+100/scale
        box = [[.68, top], [.9, top], [.9, bottom], [.68, bottom]]
        layout = InstrumentLayout(preset=region_preset('test', selection, box))
        self.now = 0.
        config = InteractionConfig(strum_motion_space=space, strum_path_enabled=path_enabled)
        self.logic = InstrumentLogic(layout, config, clock=lambda: self.now)

    def sample(self, t, y, xy=None):
        self.now = t
        packet_data = packet(t, right=(.78, .5+(y-240)/self.scale))
        packet_data['instrument'].update(homography_camera_to_instrument=self.homography.tolist(),
                                         homography_instrument_to_camera=np.linalg.inv(self.homography).tolist())
        packet_data['hands'][1]['landmarks_px'][4][:2] = [499.2, y] if xy is None else xy
        return packet_data

    def step(self, t, y, xy=None):
        return self.logic.process(self.sample(t, y, xy))

    def test_recalibration_preserves_28px_approach_and_64px_downstroke(self):
        for scale in (50., 150.):
            with self.subTest(scale=scale):
                self.start(scale)
                self.step(0., 190)
                self.step(.11, 190)
                state, events = self.step(.20, 218)
                self.assertEqual(events, [])
                self.assertNotEqual(state['strum_reason'], 'strum_motion_outlier')
                state, events = self.step(.29, 282)
                self.assertEqual([e['direction'] for e in events], ['down'])
                self.assertEqual(state['strum_reason'], 'strum_triggered')

    def test_historical_board_rules_remain_reproducible(self):
        for start, end in ((190, 218), (218, 282)):
            with self.subTest(start=start):
                self.start(space='board')
                self.step(0., start)
                self.step(.11, start)
                state, events = self.step(.20, end)
                self.assertEqual(state['strum_reason'], 'strum_motion_outlier')
                self.assertEqual(events, [])

    def test_image_speed_blocks_a_jump_over_the_axis(self):
        self.start()
        self.step(0., 180)
        self.step(.11, 180)
        state, events = self.step(.15, 300)
        self.assertEqual(state['strum_reason'], 'strum_motion_outlier')
        self.assertEqual(events, [])

    def test_image_jump_limit_applies_on_the_approach(self):
        self.start()
        self.step(0., 60)
        self.step(.11, 60)
        state, events = self.step(.31, 188)
        self.assertEqual(state['strum_reason'], 'strum_motion_outlier')
        self.assertEqual(events, [])
        self.assertEqual(self.step(.41, 280)[1], [])

    def test_invalid_image_samples_cannot_bridge_to_a_later_crossing(self):
        for bad in ('missing_points', 'invalid_shape', 'nonfinite', 'outside_image', 'missing_width', 'bad_height'):
            with self.subTest(bad=bad):
                self.start()
                self.step(0., 205)
                self.step(.11, 205)
                p = self.sample(.16, 230)
                right = p['hands'][1]
                if bad == 'missing_points':
                    del right['landmarks_px']
                elif bad == 'invalid_shape':
                    right['landmarks_px'] = [[1.]]*21
                elif bad == 'nonfinite':
                    right['landmarks_px'][4][0] = math.nan
                elif bad == 'outside_image':
                    right['landmarks_px'][4][1] = p['frame_height']
                elif bad == 'missing_width':
                    del p['frame_width']
                else:
                    p['frame_height'] = 0
                state, events = self.logic.process(p)
                self.assertEqual(state['strum_reason'], 'strum_image_unavailable')
                self.assertEqual(events, [])
                self.assertEqual(self.step(.23, 275)[1], [])

    def test_frame_size_change_breaks_motion_even_when_the_hand_is_absent(self):
        self.start()
        self.step(0., 210)
        self.step(.11, 210)
        p = self.sample(.16, 210)
        p['frame_width'] = 800
        p['hands'].pop()
        state, events = self.logic.process(p)
        self.assertEqual(state['strum_reason'], 'strum_frame_size_changed')
        self.assertEqual(events, [])
        self.assertEqual(self.step(.23, 275)[1], [])

    def test_board_motion_alone_is_not_a_downstroke(self):
        # A small change in board pose moves the projected axis across a stationary thumb.
        for path_enabled in (True, False):
            with self.subTest(path_enabled=path_enabled):
                self.start(path_enabled=path_enabled)
                self.step(0., 225)
                self.step(.11, 225)
                self.homography[1, 2] += 30 / self.scale
                state, events = self.step(.21, 255, xy=(499.2, 225))
                self.assertEqual(events, [])
                self.assertEqual(state['strum_reason'], 'strum_missed_axis')

    def test_band_only_mode_accepts_observed_thumb_crossing_inside_the_region(self):
        self.start(path_enabled=False)
        self.step(0., 225)
        self.step(.11, 225)
        self.step(.16, 240)
        state, events = self.step(.21, 255)
        self.assertEqual(state['strum_reason'], 'strum_triggered')
        self.assertEqual([event['direction'] for event in events], ['down'])

    def test_large_pose_correction_breaks_the_trajectory(self):
        self.start()
        self.step(0., 210)
        self.step(.11, 210)
        self.homography[1, 2] += 80 / self.scale
        state, events = self.step(.21, 275, xy=(499.2, 195))
        self.assertEqual(events, [])
        self.assertEqual(state['strum_reason'], 'strum_board_shift')

    def test_configuration(self):
        self.assertEqual(InteractionConfig().strum_motion_space, 'board')
        for options in (dict(strum_motion_space='screen'), dict(max_jump_image_diag=0.),
                        dict(max_speed_image_diag_s=math.nan), dict(max_jump_image_diag=True)):
            with self.assertRaises(ValueError):
                InteractionConfig(**options)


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


if __name__ == '__main__':
    unittest.main()
