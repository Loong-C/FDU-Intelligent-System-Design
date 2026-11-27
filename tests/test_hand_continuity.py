import unittest
import cv2 as cv
import numpy as np
from hand_continuity import HandContinuity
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
