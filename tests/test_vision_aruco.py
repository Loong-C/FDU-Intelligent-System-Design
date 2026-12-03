"""Consolidated test suite: test_aruco.py, test_multimarker.py, test_board_definition.py, test_pose_safety.py."""
import json
import unittest
from unittest.mock import Mock
import cv2 as cv
import numpy as np
from motionmuse.vision.aruco_tracking import ArucoBoardTracker
from motionmuse.instrument.instrument_geometry import BOARD_UV, project
from tests.helpers import marker_image
from motionmuse.vision.aruco_tracking import ArucoBoardTracker, TrackingConfig
from motionmuse.instrument.board_definition import BoardDefinition
from motionmuse.instrument.instrument_geometry import project
from tests.plane_fixtures import six_marker_board, render_board, DEFAULT_INVERSE
from pathlib import Path
import tempfile
from motionmuse.instrument.instrument_geometry import fuse_hands, legacy_packet
from motionmuse.instrument.instrument_logic import InstrumentLogic
from tests.helpers import packet


class ArucoTests(unittest.TestCase):
    def test_synthetic_and_perspective(self):
        base = marker_image()
        source = np.float32([[0, 0], [639, 0], [0, 479], [639, 479]])
        for target in (source, np.float32([[70, 30], [600, 50], [20, 450], [570, 420]]),
                       np.float32([[120, 90], [540, 10], [50, 390], [610, 460]])):
            warp = cv.getPerspectiveTransform(source, target)
            image = cv.warpPerspective(base, warp, (640, 480), borderValue=(255, 255, 255))
            result = ArucoBoardTracker().process(image, 10.)
            self.assertEqual(result['status'], 'valid')
            centers = {m['id']: m['center_px_raw'] for m in result['markers']}
            np.testing.assert_allclose(project([centers[i] for i in range(4)], result['homography_camera_to_instrument']), BOARD_UV, atol=1e-5)
            # Independently transformed interior point remains close despite raster corner refinement.
            raw = project([[320., 240.]], warp)
            uv = project(raw, result['homography_camera_to_instrument'])
            np.testing.assert_allclose(uv, [[(320-89.5)/460, (240-89.5)/300]], atol=.008)
            json.dumps(result, allow_nan=False)

    def test_hold_expiry_recovery_and_clock(self):
        now = [10.]
        tracker = ArucoBoardTracker(clock=lambda: now[0])
        original = tracker.process(marker_image())
        image = marker_image()
        image[60:120, 60:120] = 255
        now[0] += .2
        held = tracker.process(image)
        self.assertEqual(held['status'], 'held')
        self.assertEqual(held['homography_camera_to_instrument'], original['homography_camera_to_instrument'])
        now[0] += .06
        lost = tracker.process(image)
        self.assertEqual(lost['status'], 'lost')
        self.assertIsNone(lost['homography_camera_to_instrument'])
        self.assertEqual(tracker.process(marker_image())['status'], 'valid')
        self.assertEqual(tracker.process(marker_image(), 9.)['reason'], 'invalid_timestamp')

    def test_no_markers(self):
        result = ArucoBoardTracker().process(np.zeros((480, 640, 3), np.uint8), 0)
        self.assertEqual(result['visible_ids'], [])
        self.assertIsNone(result['homography_instrument_to_camera'])

    def test_duplicates_and_degenerate_layout_clear_cache(self):
        real = ArucoBoardTracker()
        detections = real.detector.detectMarkers(marker_image())
        detector = Mock()
        tracker = ArucoBoardTracker(detector=detector)
        detector.detectMarkers.return_value = detections
        self.assertEqual(tracker.process(marker_image(), 0)['status'], 'valid')
        corners, ids, rejected = detections
        detector.detectMarkers.return_value = (list(corners) + [corners[0]], np.vstack([ids, ids[0]]), rejected)
        self.assertEqual(tracker.process(marker_image(), .01)['reason'], 'duplicate_required_ids')
        self.assertIsNone(tracker.last_valid_H)
        detector.detectMarkers.return_value = ([np.full((1, 4, 2), i*10, np.float32) for i in range(4)], np.arange(4).reshape(-1, 1), [])
        self.assertEqual(tracker.process(marker_image(), .02)['reason'], 'invalid_marker_layout')


class MultiMarkerTests(unittest.TestCase):
    def test_blank_frame_keeps_last_marker_translation_until_deadline(self):
        config = TrackingConfig(prediction_s=.3)
        tracker = ArucoBoardTracker(board=six_marker_board(), config=config)
        tracker.process(render_board(), 10.)
        moved = DEFAULT_INVERSE.copy()
        moved[1, 2] += 90
        translated = tracker.process(render_board(inverse=moved, visible=[4]), 10.1)
        self.assertEqual(translated['status'], 'predicted')
        fixed_thumb = [[568., 390.]]
        thumb_uv = project(fixed_thumb, translated['homography_camera_to_instrument'])
        np.testing.assert_allclose(thumb_uv, [[.78, .42]], atol=.005)

        replay = ArucoBoardTracker(board=six_marker_board(), config=config)
        replay.restore_state(json.loads(json.dumps(tracker.export_state())), time_offset=-9.)
        blank = render_board(visible=[])
        for current, start in ((tracker, 10.), (replay, 1.)):
            result = current.process(blank, start+.29)
            self.assertEqual(result['status'], 'predicted')
            np.testing.assert_allclose(project(fixed_thumb, result['homography_camera_to_instrument']), thumb_uv)
            self.assertAlmostEqual(result['homography_age_s'], .29)
            self.assertEqual(current.process(blank, start+.31)['status'], 'lost')

    def test_blank_frame_cannot_reenable_prediction_after_inconsistent_markers(self):
        moved = DEFAULT_INVERSE.copy()
        moved[0, 2] += 350
        size = (1400, 720)
        blank = render_board(visible=[], size=size)
        for visible in ([4], None):
            with self.subTest(visible=visible):
                config = TrackingConfig(prediction_s=.3)
                tracker = ArucoBoardTracker(board=six_marker_board(), config=config)
                self.assertEqual(tracker.process(render_board(size=size), 1.)['status'], 'valid')
                rejected = tracker.process(render_board(inverse=moved, visible=visible, size=size), 1.02)
                self.assertEqual(rejected['status'], 'degraded')
                replay = ArucoBoardTracker(board=six_marker_board(), config=config)
                replay.restore_state(tracker.export_state())
                for current in (tracker, replay):
                    self.assertEqual(current.process(blank, 1.04)['status'], 'held')

    def test_coverage_is_independent_of_drawn_region_outline(self):
        board = six_marker_board()
        expanded = BoardDefinition('expanded', board.markers,
                                   outline_uv=[[-4, -4], [4, -4], [4, 4], [-4, 4]])
        image = render_board(board, visible=[4, 7])
        original = ArucoBoardTracker(board=board).process(image, 1.)
        result = ArucoBoardTracker(board=expanded).process(image, 1.)
        self.assertEqual(original['status'], 'valid')
        self.assertEqual(result['status'], 'valid', result)
        self.assertAlmostEqual(original['pose_quality']['coverage_ratio'],
                               result['pose_quality']['coverage_ratio'])
        single = ArucoBoardTracker(board=expanded).process(render_board(board, visible=[4]), 1.)
        self.assertNotEqual(single['status'], 'valid')
        missing = ArucoBoardTracker(board=expanded).process(render_board(board, visible=[]), 1.)
        self.assertEqual(missing['status'], 'lost')

    def test_rotated_free_layout_perspective_and_rigid_motion(self):
        board = six_marker_board()
        points = [[.25, .5], [.8, .6], [-.05, .3], [1.2, .5]]
        for inverse in (DEFAULT_INVERSE, np.array([[490, -90, 200], [60, 410, 60], [.13, -.12, 1.]]),
                        np.array([[450, 95, 100], [-75, 420, 170], [-.13, .12, 1.]])):
            result = ArucoBoardTracker(board=board).process(render_board(board, inverse), 10)
            self.assertEqual(result['status'], 'valid', result)
            self.assertEqual(result['pose_quality']['correspondence_count'], 24)
            self.assertGreaterEqual(result['pose_quality']['inlier_count'], 20)
            # A hand moving with the plane retains the same board UV.
            actual = project(project(points, inverse), result['homography_camera_to_instrument'])
            np.testing.assert_allclose(actual, points, atol=.004)
            json.dumps(result, allow_nan=False)

    def test_occlusion_single_marker_loss_and_recovery(self):
        tracker = ArucoBoardTracker(board=six_marker_board())
        for i, ids in enumerate((range(4, 10), [4, 5, 7, 8], [4, 7, 8], [4, 7])):
            result = tracker.process(render_board(visible=ids), 10+i*.04)
            self.assertEqual(result['status'], 'valid', result)
        single = tracker.process(render_board(visible=[4]), 10.16)
        self.assertEqual(single['status'], 'degraded')
        self.assertEqual(single['reason'], 'single_marker_extrapolation')
        self.assertIsNotNone(single['homography_camera_to_instrument'])
        self.assertEqual(tracker.process(render_board(visible=[]), 10.2)['status'], 'held')
        lost = tracker.process(render_board(visible=[]), 10.4)
        self.assertEqual(lost['status'], 'lost')
        self.assertIsNone(lost['homography_camera_to_instrument'])
        self.assertEqual(tracker.process(render_board(), 10.5)['status'], 'valid')

    def test_legacy_learning_needs_no_new_calibration(self):
        tracker = ArucoBoardTracker(learn_legacy=True)
        self.assertEqual(tracker.process(marker_image(), 1)['status'], 'valid')
        image = marker_image()
        image[60:120, 60:120] = 255
        self.assertEqual(tracker.process(image, 1.04)['status'], 'valid')

    def test_ambiguity_bad_coordinates_outliers_and_unknown_ids(self):
        board = six_marker_board()
        real = ArucoBoardTracker(board=board)
        corners, ids, _ = real.detector.detectMarkers(render_board())
        detector = Mock()
        tracker = ArucoBoardTracker(board=board, detector=detector)
        detector.detectMarkers.return_value = (corners, ids, [])
        self.assertEqual(tracker.process(render_board(), 1)['status'], 'valid')
        detector.detectMarkers.return_value = (list(corners)+[corners[0]], np.vstack([ids, ids[0]]), [])
        result = tracker.process(render_board(), 1.1)
        self.assertEqual(result['status'], 'lost')
        self.assertEqual(result['reason'], 'duplicate_registered_ids')
        broken = [x.copy() for x in corners]
        broken[0][0, 0, 0] = np.nan
        detector.detectMarkers.return_value = (broken, ids, [])
        self.assertEqual(tracker.process(render_board(), 1.2)['reason'], 'invalid_marker_coordinates')
        broken = [x.copy() for x in corners]
        broken[0] += [80, 25]
        detector.detectMarkers.return_value = (broken, ids, [])
        result = tracker.process(render_board(), 1.3)
        self.assertEqual(result['status'], 'valid', result)  # 5 complete consistent markers survive RANSAC.
        self.assertEqual(result['pose_quality']['inlier_count'], 20)
        detector.detectMarkers.return_value = (list(corners)+[corners[0]], np.vstack([ids, [[49]]]), [])
        self.assertEqual(tracker.process(render_board(), 1.4)['pose_quality']['correspondence_count'], 24)
        broken[1] += [-90, 75]
        detector.detectMarkers.return_value = (broken, ids, [])
        self.assertNotEqual(tracker.process(render_board(), 1.5)['status'], 'valid')

    def test_coverage_and_temporal_jump_are_not_marker_counts(self):
        board = six_marker_board()
        tracker = ArucoBoardTracker(board=board)
        self.assertEqual(tracker.process(render_board(), 1)['status'], 'valid')
        moved = DEFAULT_INVERSE.copy()
        moved[0, 2] += 240
        image = render_board(inverse=moved, size=(1400, 720))
        # Same output canvas size makes the threshold independent of a resolution switch.
        tracker = ArucoBoardTracker(board=board)
        tracker.process(render_board(size=(1400, 720)), 1)
        moved[0, 2] += 110
        image = render_board(inverse=moved, size=(1400, 720))
        result = tracker.process(image, 1.02)
        self.assertEqual(result['status'], 'degraded', result)
        self.assertEqual(result['reason'], 'implausible_transform_jump')
        self.assertEqual(tracker.process(image, 1.07)['status'], 'degraded')
        self.assertEqual(tracker.process(image, 1.14)['status'], 'valid')
        tiny = {str(i): {'corners_uv': [[i*.08, 0], [i*.08+.03, 0], [i*.08+.03, .03], [i*.08, .03]]} for i in range(6)}
        compact = BoardDefinition('thin', tiny)
        result = ArucoBoardTracker(board=compact).process(render_board(compact), 0)
        self.assertNotEqual(result['status'], 'valid')

    def test_twelve_registered_markers_and_extreme_perspective(self):
        markers = {}
        for i in range(12):
            x, y = .1+(i % 4)*.25, .12+(i//4)*.35
            markers[str(i)] = {'corners_uv': [[x, y], [x+.08, y], [x+.08, y+.08], [x, y+.08]]}
        board = BoardDefinition('twelve', markers)
        result = ArucoBoardTracker(board=board).process(render_board(board), 0.)
        self.assertEqual(result['status'], 'valid')
        self.assertEqual(result['pose_quality']['correspondence_count'], 48)
        inverse = np.array([[500., 0, 100], [0, 500, 100], [-1.1, 0, 1]])
        detector = Mock()
        detector.detectMarkers.return_value = ([np.float32(project(v['corners_uv'], inverse)).reshape(1, 4, 2)
                                                for v in board.markers.values()], np.arange(12).reshape(-1, 1), [])
        result = ArucoBoardTracker(board=board, detector=detector).process(np.zeros((720, 960, 3), np.uint8), 0.)
        self.assertNotEqual(result['status'], 'valid')
        self.assertIsNotNone(result['reason'])

    def test_legacy_bootstrap_rejects_degenerate_corners_without_crashing(self):
        detector = Mock()
        detector.detectMarkers.return_value = ([np.full((1, 4, 2), p, np.float32) for p in
                                                ([100, 100], [500, 100], [100, 400], [500, 400])],
                                               np.arange(4).reshape(-1, 1), [])
        result = ArucoBoardTracker(detector=detector, learn_legacy=True).process(marker_image(), 0.)
        self.assertEqual(result['status'], 'lost')
        self.assertEqual(result['reason'], 'invalid_legacy_corner_geometry')


class BoardDefinitionTests(unittest.TestCase):
    def test_one_to_twelve_and_unclipped_coordinates(self):
        for n in range(1, 13):
            markers = {str(i): {'corners_uv': [[i-.2, 0], [i+.1, 0], [i+.1, .2], [i-.2, .2]]} for i in range(n)}
            board = BoardDefinition('test', markers)
            with tempfile.TemporaryDirectory() as root:
                path = Path(root)/'test.json'
                path.write_text(json.dumps(board.to_dict()))
                self.assertEqual(BoardDefinition.load(path).to_dict(), board.to_dict())
            self.assertEqual(board.points[0, 0], -.2)

    def test_invalid_config(self):
        valid = {'0': {'corners_uv': [[0, 0], [1, 0], [1, 1], [0, 1]]}}
        for kwargs in ({'board_id': '../bad'}, {'schema_version': 2}, {'dictionary': 'DICT_UNKNOWN'},
                       {'markers': {}}, {'markers': {'50': valid['0']}},
                       {'markers': {'0': valid['0'], '1': valid['0']}},
                       {'markers': {'0': {'corners_uv': [[0, 0], [1, 1], [0, 1], [1, 0]]}}},
                       {'markers': {'0': {'corners_uv': [[0, 0], [1, 0], [1, float('nan')], [0, 1]]}}}):
            data = dict(board_id='test', markers=valid)
            data.update(kwargs)
            with self.assertRaises(ValueError):
                BoardDefinition(**data)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'bad.json'
            path.write_text('{"board_id":"a","board_id":"b"}')
            with self.assertRaises(ValueError):
                BoardDefinition.load(path)


class PoseSafetyTests(unittest.TestCase):
    def test_projection_semantics_and_explicit_v2_adapter(self):
        for status in ('valid', 'degraded', 'held', 'lost'):
            p = packet(0)
            instrument = {'status': status, 'homography_camera_to_instrument': None if status == 'lost' else
                          [[1/640, 0, 0], [0, 1/480, 0], [0, 0, 1]]}
            fuse_hands(p, instrument)
            self.assertEqual(p['schema_version'], 3)
            for hand in p['hands']:
                self.assertEqual(hand['projection_available'], status != 'lost')
                self.assertEqual(hand['projection_status'], status if status != 'lost' else 'unavailable')
                self.assertEqual(hand['interaction_eligible'], status == 'valid')
            v2 = legacy_packet(p)
            self.assertEqual(v2['schema_version'], 2)
            self.assertEqual(v2['hands'][0]['projection_status'], 'valid' if status != 'lost' else 'unavailable')
            self.assertEqual(p['instrument']['status'], status)  # Adapter never mutates live data.

    def test_all_unreliable_states_reset_chord_and_strum(self):
        for failure in ('degraded', 'held', 'lost'):
            now = [0.]
            logic = InstrumentLogic(clock=lambda: now[0])
            def step(t, **kwargs):
                now[0] = t
                return logic.process(packet(t, **kwargs))
            step(0)
            self.assertTrue(step(.11)[0]['chord_valid'])
            self.assertEqual(step(.15, board=failure, right=(.78, .65))[1], [])
            self.assertFalse(step(.2, right=(.78, .65))[0]['chord_valid'])
            self.assertEqual(step(.31, right=(.78, .65))[1], [])
            self.assertEqual(step(.36, right=(.78, .3))[1][0]['direction'], 'up')


if __name__ == '__main__':
    unittest.main()
