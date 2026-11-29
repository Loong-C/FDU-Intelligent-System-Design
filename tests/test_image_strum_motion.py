import math
import unittest

import numpy as np

from board_calibration import region_preset
from instrument_geometry import InstrumentLayout
from instrument_logic import InstrumentLogic, InteractionConfig
from tests.helpers import packet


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
