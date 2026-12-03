"""Consolidated test suite: test_pipeline.py, test_hand_continuity.py."""
import json
from pathlib import Path
import sys
import unittest
import cv2 as cv
import numpy as np
from motionmuse.vision.hand_tracking import ROOT, HandTracker
from unittest.mock import Mock, patch
from motionmuse.vision.hand_continuity import HandContinuity
from motionmuse.vision.hand_tracking import HandTracker
from tests.helpers import hand, packet
from motionmuse.instrument.instrument_logic import InstrumentLogic, InteractionConfig


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(4)
        cls.tracker = HandTracker()
        sample = ROOT / 'outputs/test_hands.jpg'
        if not sample.exists():
            raise RuntimeError('Missing sample: download woman_hands.jpg as described in README.md')
        cls.image = cv.imdecode(np.fromfile(sample, dtype=np.uint8), cv.IMREAD_COLOR)

    def test_two_hands_and_coordinate_contract(self):
        _, packet = self.tracker.process(self.image)
        self.assertEqual(len(packet['hands']), 2)
        self.assertEqual({h['handedness'] for h in packet['hands']}, {'Left', 'Right'})
        for hand in packet['hands']:
            for field in ['landmarks_px', 'landmarks_normalized', 'landmarks_world_m']:
                data = np.array(hand[field])
                self.assertEqual(data.shape, (21, 3))
                self.assertTrue(np.isfinite(data).all())
            np.testing.assert_allclose(np.array(hand['landmarks_normalized']) *
                                       [packet['frame_width'], packet['frame_height'], packet['frame_width']],
                                       hand['landmarks_px'])
        self.assertEqual(len(packet['landmark_names']), 21)
        json.dumps(packet, allow_nan=False)
        _, repeated = self.tracker.process(self.image)
        self.assertEqual([h['track_id'] for h in packet['hands']], [h['track_id'] for h in repeated['hands']])

    def test_hand_loss_clears_nodes(self):
        self.tracker.process(self.image)
        _, empty = self.tracker.process(np.zeros_like(self.image))
        self.assertEqual(empty['hands'], [])

    def test_handedness_without_mirror(self):
        other = HandTracker(mirror=False)
        _, packet = other.process(self.image)
        self.assertFalse(packet['mirrored'])
        self.assertEqual(len(packet['hands']), 2)
        self.assertEqual({h['handedness'] for h in packet['hands']}, {'Left', 'Right'})

    def test_anatomical_identity_in_both_display_modes(self):
        # In woman_hands.jpg, the subject's right arm reaches across her forehead;
        # her left arm crosses below it. Checking only the set {Left, Right}
        # lets a complete role reversal pass unnoticed.
        for mirror in (False, True):
            with self.subTest(mirror=mirror):
                _, packet = HandTracker(mirror=mirror).process(self.image)
                upper, lower = sorted(packet['hands'], key=lambda hand: hand['landmarks_px'][0][1])
                self.assertEqual(upper['handedness'], 'Right')
                self.assertEqual(lower['handedness'], 'Left')


class HandContinuityTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(12).integers(0,256,(240,320,3),dtype=np.uint8)
        self.image = cv.GaussianBlur(self.image,(5,5),1.)
        self.hand = hand('Right', (.5,.5), 2)
        self.points = np.array([[90+x*18,70+y*18,0.] for y in range(3) for x in range(7)])
        self.hand['landmarks_px'] = self.points.tolist()
        self.continuity = HandContinuity(.18)
        self.continuity.update(self.image, [self.hand], 1.)

    def test_visual_motion_survives_detector_dropout_and_expires(self):
        moved = cv.warpAffine(self.image,np.float32([[1,0,3],[0,1,5]]),(320,240))
        hands = self.continuity.update(moved, [], 1.06)
        self.assertEqual(len(hands),1)
        self.assertEqual(hands[0]['tracking_method'],'optical_flow')
        np.testing.assert_allclose(np.array(hands[0]['landmarks_px'])[:,:2],self.points[:,:2]+[3,5],atol=.4)
        self.assertEqual(len(self.continuity.update(moved, [], 1.15)),1)
        self.assertEqual(self.continuity.update(moved, [], 1.19),[])

    def test_observation_prevents_duplicate_fallback(self):
        result = self.continuity.update(self.image,[self.hand],1.06)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['tracking_method'],'model')

    def test_large_time_gap_does_not_reuse_stale_image(self):
        self.assertEqual(self.continuity.update(self.image,[],1.3),[])

    def test_blank_occlusion_is_not_motion_evidence(self):
        self.assertEqual(self.continuity.update(np.zeros_like(self.image),[],1.06),[])

    def test_unreliable_models_do_not_replace_or_refresh_good_optical_track(self):
        for field, low_score in [('handedness_score', .51), ('confidence', .75)]:
            with self.subTest(field=field):
                continuity = HandContinuity(.18)
                continuity.update(self.image, [self.hand], 1.)
                weak = dict(self.hand, **{field: low_score})
                for t in (1.06, 1.15):
                    result, = continuity.update(self.image, [weak], t)
                    self.assertEqual(result['tracking_method'], 'optical_flow')
                    self.assertEqual(result['last_observed_monotonic_s'], 1.)
                    self.assertFalse(result['world_landmarks_current'])
                    self.assertFalse(result['depth_current'])
                result, = continuity.update(self.image, [weak], 1.19)
                self.assertEqual(result[field], low_score)
                self.assertEqual(continuity.update(self.image, [], 1.22), [])

    def test_nearby_opposite_palm_can_coexist_but_same_palm_cannot(self):
        left = dict(self.hand, handedness='Left')
        shifted = self.points.copy()
        shifted[:, 0] += 25  # Within the old 48 px wrist rejection radius.
        left['landmarks_px'] = shifted.tolist()
        result = self.continuity.update(self.image, [left], 1.06)
        self.assertEqual([(h['handedness'], h['tracking_method']) for h in result],
                         [('Left', 'model'), ('Right', 'optical_flow')])
        left['landmarks_px'] = self.points.tolist()
        result = self.continuity.update(self.image, [left], 1.12)
        self.assertEqual([h['handedness'] for h in result], ['Left'])
        self.assertEqual(self.continuity.conflicted_roles, {'Right', 'Left'})
        self.assertEqual(self.continuity.update(self.image, [], 1.15), [])

    def test_only_role_specific_tip_and_supported_palm_can_drive_flow(self):
        for role, active_tip, inactive_tip in [('Left', 8, 4), ('Right', 4, 8)]:
            for missing in (active_tip, inactive_tip, 0):
                with self.subTest(role=role, missing=missing):
                    continuity = HandContinuity(.18)
                    continuity.update(self.image, [dict(self.hand, handedness=role)], 1.)
                    usable = np.zeros((21, 1), dtype=np.uint8)
                    usable[[0, 1, 2, 3, 4, 5, 8, 9, 17]] = 1
                    usable[missing] = 0
                    def flow(previous, current, points, target, **kwargs):
                        return points.copy(), usable.copy(), None
                    with patch('motionmuse.vision.hand_continuity.cv.calcOpticalFlowPyrLK', side_effect=flow):
                        result = continuity.update(self.image, [], 1.05)
                    if missing == inactive_tip:
                        self.assertEqual(len(result), 1)
                        self.assertFalse(result[0]['landmark_xy_valid'][inactive_tip])
                        self.assertTrue(result[0]['landmark_xy_valid'][active_tip])
                        self.assertEqual(result[0]['landmarks_world_m'], self.hand['landmarks_world_m'])
                    else:
                        self.assertEqual(result, [])


class HandTrackerTimingTests(unittest.TestCase):
    def setUp(self):
        with patch('motionmuse.vision.hand_tracking.MPPalmDet'), patch('motionmuse.vision.hand_tracking.MPHandPose'):
            self.tracker = HandTracker(continuity_s=.18)

    def test_timing_is_taken_before_inference_and_explicit_capture_clock_wins(self):
        self.tracker.palm.infer.return_value = []
        self.tracker.continuity.update = Mock(return_value=[])
        times = []
        with patch('motionmuse.vision.hand_tracking.monotonic_s', side_effect=lambda: times.append('clock') or 12.):
            self.tracker.palm.infer.side_effect = lambda _: times.append('palm') or []
            image = np.zeros((20, 20, 3), dtype=np.uint8)
            _, packet = self.tracker.process(image)
            self.assertEqual(times, ['clock', 'palm'])
            self.assertEqual(packet['timestamp_monotonic_s'], 12.)
            _, packet = self.tracker.process(image, 200., 8.)
            self.assertEqual(times, ['clock', 'palm', 'palm'])
            self.assertEqual(packet['timestamp_monotonic_s'], 8.)
            self.assertEqual(self.tracker.continuity.update.call_args.args[-1], 8.)

    def tracked_hands(self, t, hands):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        result = self.tracker.continuity.update(image, hands, t)
        self.tracker._assign_track_ids(result, t)
        return result

    def test_role_swap_clears_latched_selection_and_optical_tracks(self):
        for start, swap_both in enumerate((True, False), 1):
            with self.subTest(swap_both=swap_both):
                logic = InstrumentLogic(config=InteractionConfig(selection_latch=True), clock=lambda: t)
                for t in (start, start+.11):
                    frame = packet(t)
                    frame['hands'] = self.tracked_hands(t, frame['hands'])
                    state, _ = logic.process(frame)
                self.assertTrue(state['selection_valid'])
                old_ids = {h['track_id'] for h in frame['hands']}
                t = start+.16
                frame = packet(t)
                left, right = frame['hands']
                left['handedness'], right['handedness'] = 'Right', 'Left'
                frame['hands'] = self.tracked_hands(t, [left, right] if swap_both else [left])
                state, events = logic.process(frame)
                self.assertTrue(all(h['tracking_identity_conflict'] for h in frame['hands']))
                self.assertTrue(old_ids.isdisjoint(h['track_id'] for h in frame['hands']))
                self.assertEqual(state['reason'], 'ambiguous_hand_identity')
                self.assertIsNone(state['selected_degree'])
                self.assertEqual(events, [])
                self.assertEqual(self.tracker.tracks, {})
                self.assertEqual(self.tracker.continuity.previous, [])
                t = start+.21
                frame = packet(t)
                frame['hands'] = self.tracked_hands(t, frame['hands'])
                state, events = logic.process(frame)
                self.assertEqual(state['selection_reason'], 'dwelling')
                self.assertFalse(state['selection_valid'])
                self.assertEqual(events, [])

    def test_nearby_hands_preserve_ids_through_a_short_model_dropout(self):
        left, right = hand('Left', (.45, .5), 1), hand('Right', (.49, .5), 2)
        first = self.tracked_hands(1., [left, right])
        ids = {h['handedness']: h['track_id'] for h in first}
        for t, observations in ((1.05, [right]), (1.10, [right, left])):
            result = self.tracked_hands(t, observations)
            self.assertEqual(len(result), len(observations))
            self.assertTrue(all(h['track_id'] == ids[h['handedness']] for h in result))
            self.assertFalse(any(h.get('tracking_identity_conflict') for h in result))

        # The left hand moves into the former right-hand position as both hands move to the right.
        moved = [hand('Left', (.49, .5), 1), hand('Right', (.53, .5), 2)]
        result = self.tracked_hands(1.15, moved)
        self.assertFalse(any(h.get('tracking_identity_conflict') for h in result))
        self.assertEqual(result[1]['track_id'], ids['Right'])

    def test_threshold_update_expires_old_tracks_and_serializes_current_settings(self):
        tracker = self.tracker
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        observation = dict(hand('Left', (.25, .5), 11), handedness_score=.65)
        tracker.continuity.update(image, [observation], 1.)
        tracker._assign_track_ids([observation], 1.)
        tracker.set_confidence_thresholds(.8, .7)
        self.assertFalse(tracker.tracks)
        self.assertEqual(tracker.continuity.previous, [])
        tracker.continuity.update(image, [observation], 1.05)
        self.assertEqual(tracker.continuity.previous, [])
        self.assertEqual(tracker.configuration()['handedness_min'], .7)


class DownstrokeTests(unittest.TestCase):
    def test_upstroke_rearms_without_sound_or_cooldown(self):
        now = [0.]
        logic = InstrumentLogic(config=InteractionConfig(downstroke_only=True),clock=lambda:now[0])
        events=[]
        for t,y in ((0.,.3),(.11,.3),(.21,.7),(.34,.3),(.42,.7)):
            now[0]=t
            state,new=logic.process(packet(t,right=(.78,y)))
            if t==.34:
                self.assertEqual(new,[])
                self.assertEqual(state['strum_reason'],'strum_upstroke_rearmed')
            events.extend(new)
        self.assertEqual([e['direction'] for e in events],['down','down'])
        self.assertEqual([e['event_id'] for e in events],[1,2])


if __name__ == '__main__':
    unittest.main()
