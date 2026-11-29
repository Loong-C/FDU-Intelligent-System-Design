import unittest
from unittest.mock import Mock, patch
import cv2 as cv
import numpy as np
from hand_continuity import HandContinuity
from hand_tracking import HandTracker
from tests.helpers import hand, packet
from instrument_logic import InstrumentLogic, InteractionConfig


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
                    with patch('hand_continuity.cv.calcOpticalFlowPyrLK', side_effect=flow):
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
        with patch('hand_tracking.MPPalmDet'), patch('hand_tracking.MPHandPose'):
            self.tracker = HandTracker(continuity_s=.18)

    def test_timing_is_taken_before_inference_and_explicit_capture_clock_wins(self):
        self.tracker.palm.infer.return_value = []
        self.tracker.continuity.update = Mock(return_value=[])
        times = []
        with patch('hand_tracking.monotonic_s', side_effect=lambda: times.append('clock') or 12.):
            self.tracker.palm.infer.side_effect = lambda _: times.append('palm') or []
            image = np.zeros((20, 20, 3), dtype=np.uint8)
            _, packet = self.tracker.process(image)
            self.assertEqual(times, ['clock', 'palm'])
            self.assertEqual(packet['timestamp_monotonic_s'], 12.)
            _, packet = self.tracker.process(image, 200., 8.)
            self.assertEqual(times, ['clock', 'palm', 'palm'])
            self.assertEqual(packet['timestamp_monotonic_s'], 8.)
            self.assertEqual(self.tracker.continuity.update.call_args.args[-1], 8.)

    def test_role_swap_cannot_inherit_either_previous_id(self):
        left, right = hand('Left', (.25, .5), 11), hand('Right', (.75, .5), 12)
        self.tracker._assign_track_ids([left, right], 1.)
        old_ids = {left['track_id'], right['track_id']}
        flipped = [dict(left, handedness='Right'), dict(right, handedness='Left')]
        self.tracker._assign_track_ids(flipped, 1.05)
        self.assertTrue(old_ids.isdisjoint({item['track_id'] for item in flipped}))
        self.tracker.continuity.conflicted_roles = {'Left', 'Right'}
        self.tracker._assign_track_ids(flipped, 1.08)
        self.assertEqual(self.tracker.tracks, {})
        self.assertTrue(all(hand['tracking_identity_conflict'] for hand in flipped))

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
