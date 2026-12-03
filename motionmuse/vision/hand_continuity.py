"""Short visual tracking across detector dropouts, timed from the last reliable model observation."""
from copy import deepcopy
import cv2 as cv
import numpy as np


PALM_NODES = [0, 5, 9, 17]
ACTIVE_TIP = {'Left': 8, 'Right': 4}


def reliable(hand, confidence_min, handedness_min):
    return (hand['handedness'] in ACTIVE_TIP and hand['confidence'] >= confidence_min and
            hand['handedness_score'] >= handedness_min)


def palm_points(hand, field='landmarks_px'):
    return np.asarray(hand[field], dtype=float)[PALM_NODES, :2]


def same_image_palm(first, second):
    """Coincident palm landmarks cannot support two distinct identities."""
    a, b = palm_points(first), palm_points(second)
    span = min(np.linalg.norm(np.ptp(a, axis=0)), np.linalg.norm(np.ptp(b, axis=0)))
    rms = np.sqrt(np.mean(np.sum((a-b)**2, axis=1)))
    return rms <= max(3., .12*span)


class HandContinuity:
    def __init__(self, grace_s=.18, confidence_min=.8, handedness_min=.6):
        self.grace_s = grace_s
        self.confidence_min = confidence_min
        self.handedness_min = handedness_min
        self.gray = None
        self.previous = []
        self.time = None
        self.conflicted_roles = set()

    def _track(self, gray, old, age):
        height, width = gray.shape
        points = np.float32(old['landmarks_px'])[:, :2].copy()
        source = points.reshape(-1, 1, 2)
        target, ok, _ = cv.calcOpticalFlowPyrLK(self.gray, gray, source, None, winSize=(21, 21), maxLevel=3)
        if target is None or ok is None:
            return None
        finite = np.isfinite(target.reshape(-1, 2)).all(axis=1)
        target[~finite] = source[~finite]
        back, back_ok, _ = cv.calcOpticalFlowPyrLK(gray, self.gray, target, source.copy(), winSize=(21, 21),
                                                    maxLevel=2, flags=cv.OPTFLOW_USE_INITIAL_FLOW)
        if back is None or back_ok is None:
            return None
        moved = target.reshape(-1, 2)
        fb_limit = max(2.5, .004*np.hypot(width, height))
        valid = (np.asarray(old['landmark_xy_valid']) & finite & (ok.ravel() != 0) & (back_ok.ravel() != 0) &
                 (np.linalg.norm(back.reshape(-1, 2)-points, axis=1) < fb_limit) &
                 (moved[:, 0] >= 0) & (moved[:, 0] < width) & (moved[:, 1] >= 0) & (moved[:, 1] < height))
        required = [*PALM_NODES, ACTIVE_TIP[old['handedness']]]
        if valid.sum() < 7 or not valid[required].all():
            return None
        motion = moved-points
        if np.linalg.norm(motion[valid], axis=1).max() > .18*np.hypot(width, height):
            return None
        # Preserve the 21-point display contract. Estimated joints stay ineligible until model reacquisition.
        moved[~valid] = points[~valid]+np.median(motion[valid], axis=0)
        hand = deepcopy(old)
        screen = np.asarray(hand['landmarks_px'], dtype=float)
        screen[:, :2] = moved
        hand.update(landmarks_px=screen.tolist(), landmarks_normalized=(screen/[width, height, width]).tolist(),
                    bbox_px=[*moved.min(axis=0).tolist(), *moved.max(axis=0).tolist()],
                    tracking_method='optical_flow', tracking_age_s=age, landmark_xy_valid=valid.tolist(),
                    world_landmarks_current=False, depth_current=False)
        return hand

    def update(self, frame, hands, now):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        self.conflicted_roles.clear()
        models, uncertain = [], []
        for observation in hands:
            hand = deepcopy(observation)
            hand.update(tracking_method='model', landmark_xy_valid=[True]*21, world_landmarks_current=True,
                        depth_current=True)
            if reliable(hand, self.confidence_min, self.handedness_min):
                hand['last_observed_monotonic_s'] = now
                models.append(hand)
            else:
                uncertain.append(hand)
        observed_roles = [hand['handedness'] for hand in models]
        recent = (self.gray is not None and self.gray.shape == gray.shape and
                  self.time is not None and 0 < now-self.time <= self.grace_s)
        tracked = []
        if recent:
            for old in self.previous:
                age = now-old['last_observed_monotonic_s']
                if age <= self.grace_s and old['handedness'] not in observed_roles:
                    candidate = self._track(gray, old, age)
                    if candidate is not None:
                        if any(same_image_palm(candidate, hand) for hand in models):
                            self.conflicted_roles.update(ACTIVE_TIP)
                        else:
                            tracked.append(candidate)
        if len(tracked) == 2 and same_image_palm(*tracked):
            self.conflicted_roles.update(ACTIVE_TIP)
            tracked.clear()
        if len(models) == 2 and same_image_palm(*models):
            self.conflicted_roles.update(ACTIVE_TIP)
        result = models+tracked
        # Ambiguous model observations remain available for display, but cannot seed or extend an optical track.
        self.previous = deepcopy([hand for hand in result if observed_roles.count(hand['handedness']) < 2
                                  and hand['handedness'] not in self.conflicted_roles])
        self.gray, self.time = gray, now
        for hand in uncertain:
            if not any(other['handedness'] == hand['handedness'] or same_image_palm(other, hand) for other in result):
                result.append(hand)
        return result
