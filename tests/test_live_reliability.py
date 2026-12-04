"""Regression tests for live hand disambiguation, 4-marker tolerance, hybrid strumming and camera grabbing."""
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np

from motionmuse.vision.aruco_tracking import ArucoBoardTracker, TrackingConfig
from motionmuse.instrument.board_calibration import region_preset
from motionmuse.vision.camera_sources import LatestFrameGrabber
from motionmuse.vision.hand_tracking import HandTracker
from motionmuse.instrument.instrument_geometry import InstrumentLayout, project
from motionmuse.instrument.instrument_logic import InstrumentLogic, InteractionConfig
from motionmuse.pipeline import PerceptionPipeline
from motionmuse.recording import Recorder
from motionmuse.replay import json_lines, replay_recording
from motionmuse.synthetic_input import SyntheticHandTracker, board_image
from tests.helpers import hand, packet
from tests.plane_fixtures import DEFAULT_INVERSE, render_board, six_marker_board


def make_hand_with_thumb(role, wrist_px, thumb_px, tid=2, palm_dx=-70., width=640, height=480, homography=None):
    """Build a realistic right/left hand whose palm [0,5,9,17] has a non-zero rigid span."""
    lm = np.zeros((21, 3), dtype=float)
    wx, wy = wrist_px
    lm[0, :2] = [wx, wy]
    lm[5, :2] = [wx + palm_dx, wy - 10.]
    lm[9, :2] = [wx + palm_dx, wy + 10.]
    lm[13, :2] = [wx + palm_dx, wy + 25.]
    lm[17, :2] = [wx + palm_dx, wy + 40.]
    lm[8, :2] = [wx + palm_dx * 1.9, wy - 10.]
    lm[1:5, :2] = [thumb_px] * 4
    # Place remaining joints smoothly near palm
    for i in (6, 7, 10, 11, 12, 14, 15, 16, 18, 19, 20):
        lm[i, :2] = lm[9, :2]
    item = hand(role, (.5, .5), tid)
    item['landmarks_px'] = lm.tolist()
    item['landmarks_normalized'] = (lm / [width, height, width]).tolist()
    if homography is not None:
        uv = project(lm[:, :2], homography)
        item['landmarks_instrument_uv'] = uv.tolist()
    return item


class RoleDisambiguationTests(unittest.TestCase):
    def setUp(self):
        with patch('motionmuse.vision.hand_tracking.MPPalmDet'), patch('motionmuse.vision.hand_tracking.MPHandPose'):
            self.tracker = HandTracker(continuity_s=.18, disambiguate_roles=True)

    def feed(self, t, hands):
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        self.tracker._disambiguate_roles(hands, t)
        result = self.tracker.continuity.update(image, hands, t)
        self.tracker._assign_track_ids(result, t)
        return result

    def test_duplicate_right_labels_disambiguate_when_spatially_separated(self):
        # Cold start: left hand gripping neck on the left, right hand on the right, both labeled 'Right'.
        left_flipped = make_hand_with_thumb('Right', (200., 220.), (190., 160.), tid=1, palm_dx=15., width=640, height=360)
        right_real = make_hand_with_thumb('Right', (560., 230.), (470., 160.), tid=2, palm_dx=-70., width=640, height=360)
        result = self.feed(1.0, [right_real, left_flipped])
        roles = {h['handedness']: h for h in result}
        self.assertEqual(set(roles), {'Left', 'Right'})
        self.assertTrue(roles['Left'].get('handedness_disambiguated'))
        self.assertFalse(any(h.get('tracking_identity_conflict') for h in result))
        ids = {role: h['track_id'] for role, h in roles.items()}

        # Subsequent frame: lone left hand flips to 'Right' while sitting on its previous Left track.
        lone_flipped = make_hand_with_thumb('Right', (202., 221.), (192., 161.), tid=99, palm_dx=15., width=640, height=360)
        next_res = self.feed(1.05, [lone_flipped])
        left_out = next(h for h in next_res if h['handedness'] == 'Left')
        self.assertEqual(left_out['track_id'], ids['Left'])
        self.assertTrue(left_out.get('handedness_disambiguated'))
        self.assertFalse(left_out.get('tracking_identity_conflict'))

    def test_overlapping_duplicate_palms_still_report_conflict(self):
        first = make_hand_with_thumb('Right', (300., 200.), (260., 160.), width=640, height=360)
        second = make_hand_with_thumb('Right', (305., 202.), (265., 162.), width=640, height=360)
        result = self.feed(1.0, [first, second])
        self.assertTrue(all(h.get('tracking_identity_conflict') for h in result))

    def _vertical_left_grip(self, role, center_x, inverted=False, width=640, height=360, half_span=24.):
        """Four vertical fingers gripping a guitar neck; normal mirror=True has index(5..8) on left."""
        lm = np.zeros((21, 3), dtype=float)
        lm[0, :2] = [center_x, 260.]
        xs = np.linspace(center_x - half_span, center_x + half_span, 4)
        if inverted:
            xs = xs[::-1]
        for finger, x in enumerate(xs):
            base = 5 + finger * 4
            for j, y in enumerate((220., 195., 175., 155.)):
                lm[base + j, :2] = [x, y]
        lm[1:5, :2] = [[center_x + (half_span + 6 if inverted else -half_span - 6), 210.]] * 4
        item = hand(role, (.3, .5), 1)
        item['landmarks_px'] = lm.tolist()
        item['landmarks_normalized'] = (lm / [width, height, width]).tolist()
        item['landmarks_world_m'] = (lm * 0.001).tolist()
        return item

    def test_disambiguated_back_of_left_hand_unflips_inverted_finger_chains(self):
        right_real = make_hand_with_thumb('Right', (560., 230.), (470., 160.), tid=2, palm_dx=-70., width=640, height=360)
        # Frame 1: normal left hand (index x=176, pinky x=224).
        normal_left = self._vertical_left_grip('Left', 200., inverted=False)
        res1 = self.feed(1.0, [normal_left, right_real])
        left1 = next(h for h in res1 if h['handedness'] == 'Left')
        self.assertFalse(left1.get('landmarks_unflipped', False))
        self.assertAlmostEqual(left1['landmarks_px'][8][0], 176., places=3)
        self.assertAlmostEqual(left1['landmarks_px'][20][0], 224., places=3)
        tid = left1['track_id']

        # Frame 2: model misclassifies back-of-left-hand as Right with mirrored 4-finger chains (index x=224, pinky x=176).
        flipped_left = self._vertical_left_grip('Right', 200., inverted=True)
        res2 = self.feed(1.04, [flipped_left, right_real])
        left2 = next(h for h in res2 if h['handedness'] == 'Left')
        self.assertTrue(left2.get('handedness_disambiguated'))
        self.assertTrue(left2.get('landmarks_unflipped'))
        self.assertEqual(left2['track_id'], tid)
        self.assertAlmostEqual(left2['landmarks_px'][8][0], 176., places=3)
        self.assertAlmostEqual(left2['landmarks_px'][20][0], 224., places=3)
        self.assertAlmostEqual(left2['landmarks_world_m'][7][0], 0.176, places=5)
        self.assertAlmostEqual(left2['landmarks_world_m'][19][0], 0.224, places=5)

        # Frame 3: lone wide flipped left hand (no right hand visible) still disambiguates and un-flips cleanly.
        lone_wide = self._vertical_left_grip('Right', 202., inverted=True, half_span=34.)
        res3 = self.feed(1.08, [lone_wide])
        left3 = next(h for h in res3 if h['handedness'] == 'Left')
        self.assertTrue(left3.get('handedness_disambiguated'))
        self.assertTrue(left3.get('landmarks_unflipped'))
        self.assertEqual(left3['track_id'], tid)
        self.assertLess(left3['landmarks_px'][8][0], left3['landmarks_px'][20][0])

    def test_normal_palm_facing_left_hand_is_never_unflipped(self):
        # Genuine palm-facing Left hand in mirror=True naturally has index(5..8) to the right of pinky(17..20).
        palm_left = self._vertical_left_grip('Left', 200., inverted=True)
        res = self.feed(1.0, [palm_left])
        left = next(h for h in res if h['handedness'] == 'Left')
        self.assertFalse(left.get('landmarks_unflipped', False))
        self.assertAlmostEqual(left['landmarks_px'][8][0], 224., places=3)
        self.assertAlmostEqual(left['landmarks_px'][20][0], 176., places=3)


class LiveArucoResilienceTests(unittest.TestCase):
    def test_four_marker_board_tolerates_one_glary_marker_and_sustains_marker_prediction(self):
        board = six_marker_board()
        four_ids = [4, 5, 6, 7]
        four_board = type(board)('four', {k: board.markers[k] for k in four_ids})
        config = TrackingConfig(prediction_s=.40, marker_prediction_s=1.20, min_inlier_ratio=.50, max_rmse_px=2.5)
        real = ArucoBoardTracker(board=four_board, config=config)
        image = render_board(four_board)
        corners, ids, _ = real.detector.detectMarkers(image)

        detector = Mock()
        tracker = ArucoBoardTracker(board=four_board, detector=detector, config=config)
        detector.detectMarkers.return_value = (corners, ids, [])
        self.assertEqual(tracker.process(image, 1.0)['status'], 'valid')

        # Corrupt 1 of 4 markers (3/4 = 0.75 >= 0.50): must remain valid!
        glary = [c.copy() for c in corners]
        glary[0] += [50., -30.]
        detector.detectMarkers.return_value = (glary, ids, [])
        res = tracker.process(image, 1.05)
        self.assertEqual(res['status'], 'valid', res)
        self.assertEqual(res['pose_quality']['inlier_marker_count'], 3)

        # Keep only 1 clean marker + 1 glary marker: marker_prediction_s=1.20 sustains predicted past prediction_s=0.40.
        two_corners = [corners[1].copy(), glary[0].copy()]
        two_ids = np.array([ids[1], ids[0]])
        detector.detectMarkers.return_value = (two_corners, two_ids, [])
        pred = tracker.process(image, 1.70)
        self.assertEqual(pred['status'], 'predicted', pred)

        # Zero visible markers still expires past prediction_s=0.40!
        detector.detectMarkers.return_value = ([], None, [])
        blank = tracker.process(image, 1.75)
        self.assertEqual(blank['status'], 'lost', blank)


class HybridStrumAndLatchTests(unittest.TestCase):
    def make_logic(self, **options):
        self.now = 0.
        self.H = np.array([[1/640., 0., 0.], [0., 1/480., 0.], [0., 0., 1.]])
        self.inv_H = np.linalg.inv(self.H)
        selection = [[.05, .20], [.55, .20], [.55, .80], [.05, .80]]
        strum = [[.65, .15], [.92, .15], [.92, .85], [.65, .85]]
        self.layout = InstrumentLayout(preset=region_preset('hybrid_test', selection, strum))
        defaults = dict(
            selection_latch=True,
            selection_release_s=.45,
            board_latch_hold_s=.50,
            strum_motion_space='image',
            strum_detection_mode='hybrid',
            max_jump_image_diag=.25,
            max_speed_image_diag_s=3.5,
            strum_tracking_margin=.45,
            downstroke_only=True,
            strum_gap_s=.15,
            adaptive_grace=True,
        )
        defaults.update(options)
        self.logic = InstrumentLogic(self.layout, InteractionConfig(**defaults), clock=lambda: self.now)

    def frame(self, t, thumb_y, wrist_y=260., thumb_x=500., wrist_x=570.,
              left_xy=(120., 240.), board='valid', status='running', shift_board_y=0.):
        self.now = t
        inv = self.inv_H.copy()
        inv[1, 2] += shift_board_y
        H = np.linalg.inv(inv)
        p = packet(t, left=None, right=None, board=board)
        p['status'] = status
        p['mirrored'] = False
        p['instrument'].update(homography_camera_to_instrument=H.tolist(),
                               homography_instrument_to_camera=inv.tolist())
        hands = []
        if left_xy is not None:
            lh = make_hand_with_thumb('Left', (left_xy[0], left_xy[1] + 60.), (left_xy[0] - 10., left_xy[1] + 20.),
                                      tid=1, palm_dx=40., width=640, height=480, homography=H)
            lh['landmarks_px'][8][:2] = list(left_xy)
            lh['landmarks_instrument_uv'][8] = project([left_xy], H)[0].tolist()
            hands.append(lh)
        if thumb_y is not None:
            rh = make_hand_with_thumb('Right', (wrist_x, wrist_y), (thumb_x, thumb_y),
                                      tid=2, palm_dx=-70., width=640, height=480, homography=H)
            hands.append(rh)
        p['hands'] = hands
        return self.logic.process(p)

    def arm(self, thumb_y=180., wrist_y=260., **kwargs):
        self.frame(0.00, thumb_y, wrist_y, **kwargs)
        state, _ = self.frame(0.11, thumb_y, wrist_y, **kwargs)
        self.assertTrue(state['selection_valid'])

    def test_relative_thumb_flick_triggers_even_without_crossing_fixed_midline(self):
        self.make_logic()
        # Thumb stays strictly BELOW midline (v = 0.52 -> 0.80, i.e., y = 250 -> 340 in 480px image,
        # never lifting above above_v=0.45 -> y=224!)
        self.arm(thumb_y=252., wrist_y=320.)
        events = []
        for t, ty in ((.15, 255.), (.19, 278.), (.23, 305.), (.27, 325.)):
            _, evs = self.frame(t, ty, wrist_y=320.)
            events.extend(evs)
        self.assertEqual([e['direction'] for e in events], ['down'])

        # Lift thumb back up only to y=275 (still strictly below 0.50 midline!) then pluck again to y=335!
        for t, ty in ((.33, 295.), (.39, 272.), (.45, 295.), (.50, 325.), (.55, 340.)):
            _, evs = self.frame(t, ty, wrist_y=320.)
            events.extend(evs)
        self.assertEqual(len(events), 2)

    def test_single_downstroke_crossing_midline_never_double_fires(self):
        self.make_logic()
        self.arm(thumb_y=150., wrist_y=260.)
        events = []
        for i, ty in enumerate((170., 205., 245., 290., 335., 350.)):
            _, evs = self.frame(.15 + i*.04, ty, wrist_y=260.)
            events.extend(evs)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['direction'], 'down')

    def test_whole_hand_rigid_strum_still_triggers_via_axis_path(self):
        self.make_logic()
        self.arm(thumb_y=150., wrist_y=200.)
        events = []
        # Both thumb and wrist move together rigidly (thumb - wrist = -50 constant).
        for i, dy in enumerate((30., 75., 125., 170.)):
            _, evs = self.frame(.15 + i*.05, 150. + dy, wrist_y=200. + dy)
            events.extend(evs)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['direction'], 'down')

    def test_jitter_around_midline_and_board_shake_never_trigger_ghost_notes(self):
        self.make_logic()
        self.arm(thumb_y=235., wrist_y=300.)
        events = []
        # 10px jitter right across midline + 15px board shake for 2 seconds -> must emit 0 notes!
        for i in range(60):
            t = .15 + i*.033
            jitter = 5. * ((-1) ** i)
            board_shake = 12. * np.sin(i * .7)
            _, evs = self.frame(t, 240. + jitter, wrist_y=300., shift_board_y=board_shake)
            events.extend(evs)
        self.assertEqual(events, [])

    def test_thumb_flick_outside_strum_zone_never_triggers(self):
        self.make_logic()
        self.arm(thumb_y=150., wrist_y=220., thumb_x=100., wrist_x=170.)
        events = []
        for i, ty in enumerate((180., 220., 270., 310.)):
            _, evs = self.frame(.15 + i*.04, ty, wrist_y=220., thumb_x=100., wrist_x=170.)
            events.extend(evs)
        self.assertEqual(events, [])

    def test_selection_release_debounce_and_brief_board_outage_keep_latched_note(self):
        self.make_logic()
        self.arm(thumb_y=180., wrist_y=260.)
        # Slip outside chord region for 0.30s (< selection_release_s=0.45): chord stays valid!
        state, _ = self.frame(.20, 180., left_xy=(120., 10.))
        self.assertTrue(state['selection_valid'])
        self.assertEqual(state['selection_reason'], 'selection_releasing')
        state, _ = self.frame(.45, 180., left_xy=(120., 10.))
        self.assertTrue(state['selection_valid'])
        # Return inside neck -> still selected
        state, _ = self.frame(.50, 180., left_xy=(120., 240.))
        self.assertTrue(state['selection_valid'])

        # Brief board outage (0.20s <= board_latch_hold_s=0.50): pauses safely, then restores!
        state, evs = self.frame(.60, 260., board='degraded', left_xy=None)
        self.assertFalse(state['selection_valid'])
        self.assertEqual(evs, [])
        state, _ = self.frame(.70, 180., board='valid', left_xy=None)
        self.assertTrue(state['selection_valid'])
        self.assertEqual(state['selection_reason'], 'selection_latched')

        # Long board outage (> 0.50s) clears the latch permanently.
        self.frame(.80, 180., board='degraded', left_xy=None)
        self.frame(1.00, 180., board='degraded', left_xy=None)
        self.frame(1.20, 180., board='degraded', left_xy=None)
        state, _ = self.frame(1.35, 180., board='valid', left_xy=None)
        self.assertFalse(state['selection_valid'])

    def test_four_finger_dip_selection_is_invariant_to_finger_flip_and_handles_partial_flow(self):
        self.make_logic(chord_nodes=(7, 11, 15, 19), selection_smoothing=1.0, selection_latch=False)

        def make_pkt(t, xs, valid_mask=None):
            self.now = t
            p = packet(t, left=None, right=None)
            p['mirrored'] = False
            p['instrument'].update(homography_camera_to_instrument=self.H.tolist(),
                                   homography_instrument_to_camera=self.inv_H.tolist())
            lh = make_hand_with_thumb('Left', (160., 300.), (130., 250.), tid=1, palm_dx=20., width=640, height=480, homography=self.H)
            for node, x in zip((7, 11, 15, 19), xs):
                lh['landmarks_px'][node][:2] = [x, 240.]
                lh['landmarks_instrument_uv'][node] = project([[x, 240.]], self.H)[0].tolist()
            if valid_mask is not None:
                lh['landmark_xy_valid'] = valid_mask
            p['hands'] = [lh]
            return p

        # Normal order vs completely reversed finger order yields the exact same UV selection point.
        s1, _ = self.logic.process(make_pkt(0.00, (120., 140., 160., 180.)))
        s2, _ = self.logic.process(make_pkt(0.11, (180., 160., 140., 120.)))
        self.assertTrue(s2['selection_valid'])
        self.assertAlmostEqual(s1['chord_point_uv'][0], s2['chord_point_uv'][0], places=6)
        self.assertAlmostEqual(s1['chord_point_uv'][0], 150. / 640., places=6)

        # Optical-flow frame with 3 of 4 DIP joints valid stays eligible using only valid joints.
        mask3 = [True] * 21
        mask3[19] = False
        s3, _ = self.logic.process(make_pkt(0.15, (120., 140., 160., 500.), valid_mask=mask3))
        self.assertTrue(s3['selection_valid'])
        self.assertAlmostEqual(s3['chord_point_uv'][0], 140. / 640., places=6)

        # Optical-flow frame with only 2 of 4 DIP joints valid is rejected as unreliable.
        mask2 = [True] * 21
        mask2[15] = mask2[19] = False
        s4, _ = self.logic.process(make_pkt(0.19, (120., 140., 160., 180.), valid_mask=mask2))
        self.assertFalse(s4['selection_valid'])
        self.assertEqual(s4['selection_reason'], 'left_hand_unreliable')

    def test_selection_smoothing_dampens_jitter_and_resets_on_loss_or_track_change(self):
        self.make_logic(chord_nodes=(8,), selection_smoothing=.60, selection_latch=False)
        # First frame snaps immediately (no prior history).
        s1, _ = self.frame(0.00, None, left_xy=(128., 240.))
        self.assertAlmostEqual(s1['chord_point_uv'][0], 128. / 640., places=6)
        # Single-frame spike to 228 px is damped to 0.6 * 228 + 0.4 * 128 = 188 px.
        s2, _ = self.frame(0.04, None, left_xy=(228., 240.))
        self.assertAlmostEqual(s2['chord_point_uv'][0], 188. / 640., places=6)
        # Missing left hand resets smoothing state; reappearance snaps cleanly without old lag.
        self.frame(0.08, None, left_xy=None)
        s3, _ = self.frame(0.12, None, left_xy=(320., 240.))
        self.assertAlmostEqual(s3['chord_point_uv'][0], 320. / 640., places=6)
        # Track ID change also resets smoothing state immediately.
        self.now = 0.16
        p = packet(0.16, left=None, right=None)
        p['mirrored'] = False
        p['instrument'].update(homography_camera_to_instrument=self.H.tolist(),
                               homography_instrument_to_camera=self.inv_H.tolist())
        lh = make_hand_with_thumb('Left', (100., 300.), (90., 260.), tid=99, palm_dx=40., width=640, height=480, homography=self.H)
        lh['landmarks_px'][8][:2] = [100., 240.]
        lh['landmarks_instrument_uv'][8] = project([[100., 240.]], self.H)[0].tolist()
        p['hands'] = [lh]
        s4, _ = self.logic.process(p)
        self.assertAlmostEqual(s4['chord_point_uv'][0], 100. / 640., places=6)

    def test_config_validation_rejects_invalid_new_fields(self):
        for bad in (dict(strum_detection_mode='magic'), dict(selection_release_s=0.),
                    dict(board_latch_hold_s=-.1), dict(relative_trigger_amp=0.),
                    dict(relative_smoothing=1.5), dict(relative_full_speed=.5),
                    dict(selection_smoothing=0.), dict(selection_smoothing=1.2),
                    dict(selection_smoothing=True), dict(chord_nodes=[True]),
                    dict(chord_nodes=8)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    InteractionConfig(**bad)


class LatestFrameGrabberTests(unittest.TestCase):
    def test_grabber_drains_stale_frames_and_releases_cleanly(self):
        counter = [0]
        released = [False]

        class FakeCap:
            def read(self):
                counter[0] += 1
                time.sleep(.005)
                return True, np.full((10, 10, 3), counter[0] % 255, dtype=np.uint8)

            def getBackendName(self):
                return 'FAKE'

            def release(self):
                released[0] = True

        grabber = LatestFrameGrabber(FakeCap(), np.zeros((10, 10, 3), dtype=np.uint8), 100., 1.)
        try:
            ok, first, _, _ = grabber.read(timeout=.2)
            self.assertTrue(ok)
            self.assertEqual(int(first[0, 0, 0]), 0)
            time.sleep(.05)
            ok, newer, _, mono = grabber.read(timeout=.2)
            self.assertTrue(ok)
            self.assertGreater(int(newer[0, 0, 0]), 1)
            self.assertGreater(mono, 1.)
            self.assertEqual(grabber.getBackendName(), 'FAKE')
        finally:
            grabber.release()
        self.assertTrue(released[0])


class LiveReplayRoundTripTests(unittest.TestCase):
    def test_new_live_configs_round_trip_through_recording_and_replay(self):
        config = InteractionConfig(
            chord_nodes=(7, 11, 15, 19), selection_smoothing=.60,
            selection_latch=True, selection_release_s=.45, board_latch_hold_s=.50,
            strum_motion_space='image', strum_detection_mode='hybrid', downstroke_only=True,
            strum_gap_s=.15, adaptive_grace=True,
        )
        tracking = TrackingConfig(prediction_s=.40, marker_prediction_s=1.20, min_inlier_ratio=.50)
        now = [1.]
        pipeline = PerceptionPipeline(
            hands=SyntheticHandTracker(),
            board=ArucoBoardTracker(learn_legacy=True, config=tracking),
            logic=InstrumentLogic(config=config, clock=lambda: now[0]),
        )
        raw = board_image()
        with tempfile.TemporaryDirectory() as root:
            recorder = Recorder(root, raw_frames=True)
            try:
                for i in range(8):
                    now[0] = 1. + i * .1
                    _, p = pipeline.process(raw, 1000. + i * .1, now[0])
                    self.assertTrue(recorder.submit(p, raw, pipeline.configuration()))
            finally:
                recorder.close()
            output = Path(root) / 'replayed.jsonl'
            report = replay_recording(recorder.folder, output)
            self.assertEqual(report['frames'], 8)
            replayed = list(json_lines(output))
            self.assertEqual(replayed[-1]['interaction']['strum_detection_mode'], 'hybrid')
            self.assertEqual(replayed[-1]['interaction']['chord_nodes'], [7, 11, 15, 19])


if __name__ == '__main__':
    unittest.main()
