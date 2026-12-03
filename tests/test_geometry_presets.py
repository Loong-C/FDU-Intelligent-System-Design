"""Consolidated test suite: test_geometry.py, test_presets.py."""
import json
import unittest
import cv2 as cv
import numpy as np
from motionmuse.instrument.instrument_geometry import (BOARD_UV, InstrumentLayout, project, raw_to_display_xy,
                                 display_to_raw_xy, instrument_to_display_xy, fuse_hands, overlay_polygons)
from tests.helpers import packet
from motionmuse.instrument.instrument_preset import InstrumentPreset
from motionmuse.instrument.instrument_geometry import InstrumentLayout, overlay_polygons, project, display_to_raw_xy
from motionmuse.instrument.instrument_logic import InstrumentLogic, InteractionConfig
from tests.plane_fixtures import six_marker_board


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.float32([[80, 80], [590, 130], [30, 430], [520, 460]])
        self.h = cv.getPerspectiveTransform(self.raw, BOARD_UV)
        self.inverse = np.linalg.inv(self.h)

    def test_mirror_round_trip(self):
        uv = np.array([[.1, .2], [-.2, 1.3], [.85, .5]])
        for mirrored in (True, False):
            display = instrument_to_display_xy(uv, self.inverse, 640, mirrored)
            raw = display_to_raw_xy(display, 640, mirrored)
            np.testing.assert_allclose(project(raw, self.h), uv, atol=1e-9)
        self.assertEqual(raw_to_display_xy([[0, 0]], 640, True).tolist(), [[639, 0]])

    def test_regions_and_hit_test_share_inverse(self):
        for flipped in (False, True):
            layout = InstrumentLayout(flip_u=flipped)
            p = packet(0)
            p['mirrored'] = True
            p['instrument']['homography_instrument_to_camera'] = self.inverse.tolist()
            shapes = overlay_polygons(p, layout)
            for name in map(str, range(1, 8)):
                recovered = project(display_to_raw_xy(shapes[name], 640, True), self.h)
                np.testing.assert_allclose(recovered, layout.regions()['degree_regions'][name], atol=1e-9)
                self.assertEqual(layout.chord_at(recovered.mean(axis=0)), name)
            self.assertTrue(layout.in_strum_band(layout.local((.78, .5))))

    def test_invalid_projection_and_full_shapes(self):
        for matrix, points in ((None, [[0, 0]]), (np.zeros((3, 3)), [[0, 0]]),
                               (np.eye(3), [[float('nan'), 0]]),
                               ([[1, 0, 0], [0, 1, 0], [0, 1, 0]], [[1, 0]])):
            self.assertIsNone(project(points, matrix))
        p = packet(0)
        instrument = {'homography_camera_to_instrument': self.h.tolist()}
        fuse_hands(p, instrument)
        for hand in p['hands']:
            self.assertEqual(np.shape(hand['landmarks_instrument_uv']), (21, 2))
            self.assertEqual(np.shape(hand['landmarks_world_m']), (21, 3))
        json.dumps(p, allow_nan=False)
        fuse_hands(p, {'homography_camera_to_instrument': None})
        self.assertTrue(all(h['landmarks_instrument_uv'] is None for h in p['hands']))


class PresetTests(unittest.TestCase):
    def test_concave_regions_outside_unit_square_and_shared_overlay(self):
        preset = InstrumentPreset('custom', {'C': [[-.5, .2], [.2, .2], [.2, .4], [-.2, .4], [-.2, .8], [-.5, .8]]},
                                  [[.6, 0], [1.3, 0], [1.3, 1], [.6, 1]], [[.9, .9], [.9, .1]])
        layout = InstrumentLayout(preset=preset)
        self.assertEqual(layout.chord_at((-.3, .6)), 'C')
        self.assertIsNone(layout.chord_at((.1, .6)))
        self.assertTrue(layout.in_strum_band((1.2, .5)))
        p = packet(0)
        p['instrument']['homography_instrument_to_camera'] = [[600, 0, 100], [0, 500, 80], [.1, -.1, 1]]
        shapes = overlay_polygons(p, layout)
        H = np.linalg.inv(p['instrument']['homography_instrument_to_camera'])
        for name, points in layout.regions()['chords'].items():
            np.testing.assert_allclose(project(shapes[name], H), points, atol=1e-9)

    def test_directed_vertical_line_crossing_uses_normal_motion(self):
        preset = InstrumentPreset('vertical', {'C': [[0, .2], [.4, .2], [.4, .8], [0, .8]]},
                                  [[.6, .1], [1., .1], [1., .9], [.6, .9]], [[.8, .9], [.8, .1]])
        for flipped in (False, True):
            layout = InstrumentLayout(preset=preset, flip_u=flipped)
            now = [0.]
            logic = InstrumentLogic(layout, clock=lambda: now[0])
            def step(t, u):
                now[0] = t
                return logic.process(packet(t, left=layout.local((.2, .5)), right=layout.local((u, .5))))
            step(0, .65)
            step(.11, .65)
            event = step(.2, .95)[1][0]
            self.assertEqual(event['direction'], 'down')
            self.assertEqual(event['chord'], 'C')
            self.assertEqual(step(.4, .65)[1][0]['direction'], 'up')

    def test_board_is_independent_and_bad_preset_rejected(self):
        board = six_marker_board()
        before = board.to_dict()
        InstrumentLayout(preset=InstrumentPreset.default(), flip_u=True)
        self.assertEqual(board.to_dict(), before)
        data = InstrumentPreset.default().to_dict()
        for change in ({'axis': [[0, 0], [0, 0]]}, {'chords': {'D': [[0, 0], [1, 0], [0, 1]]}},
                       {'strum': [[0, 0], [1, 1], [1, 0], [0, 1]]}, {'interaction': {'cooldown_s': -1}},
                       {'chord_frame': [[0, 0], [1, 0], [0, 1]]},
                       {'strum_frame': [[0, 0], [1, 1], [1, 0], [0, 1]]}):
            with self.assertRaises(ValueError):
                InstrumentPreset.from_dict(dict(data, **change))

    def test_strum_horizon_is_rejected_for_new_presets_and_safe_for_legacy(self):
        frame = [[0, 0], [2, 0], [1.5, 1], [.5, 1]]
        axis = [[.2, .5], [1.8, .5]]
        data = InstrumentPreset.default().to_dict()
        for bottom in (2, 2.2):
            with self.subTest(bottom=bottom):
                strum = [[-.1, -.1], [2.1, -.1], [2.1, bottom], [-.1, bottom]]
                with self.assertRaisesRegex(ValueError, 'local projective horizon'):
                    InstrumentPreset.from_dict(dict(data, strum=strum, axis=axis, strum_frame=frame))

        chords = {'C': [[.04, .2], [.18, .2], [.18, .8], [.04, .8]]}
        legacy = InstrumentPreset('legacy', chords, strum, axis, strum_frame=frame)
        layout = InstrumentLayout(preset=legacy)
        for path_enabled in (False, True):
            with self.subTest(path_enabled=path_enabled):
                now = [0.]
                logic = InstrumentLogic(layout, InteractionConfig(strum_path_enabled=path_enabled), clock=lambda: now[0])
                for t, y in ((0, .35), (.11, .35), (.21, .65)):
                    now[0] = t
                    state, events = logic.process(packet(t, right=(1, y)))
                if path_enabled:
                    self.assertEqual(events, [])
                    self.assertEqual(state['strum_reason'], 'outside_strum_zone')
                else:
                    self.assertEqual([event['direction'] for event in events], ['down'])


if __name__ == '__main__':
    unittest.main()
