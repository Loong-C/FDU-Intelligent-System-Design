"""Short visual tracking across detector dropouts; never extends its own deadline."""
from copy import deepcopy
import cv2 as cv
import numpy as np


class HandContinuity:
    def __init__(self, grace_s=.18):
        self.grace_s = grace_s
        self.gray = None
        self.previous = []
        self.time = None

    def update(self, frame, hands, now):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        height, width = gray.shape
        result = [deepcopy(h) for h in hands]
        for h in result:
            h['tracking_method'] = 'model'
            h['last_observed_monotonic_s'] = now
        recent = (self.gray is not None and self.gray.shape == gray.shape and
                  self.time is not None and 0 < now-self.time <= self.grace_s)
        if recent:
            for old in self.previous:
                age = now-old['last_observed_monotonic_s']
                if age > self.grace_s:
                    continue
                points = np.float32(old['landmarks_px'])[:, :2].copy()
                # An observed nearby hand or the same role takes precedence over fallback.
                if any(h['handedness'] == old['handedness'] or
                       np.linalg.norm(np.array(h['landmarks_px'])[0,:2]-points[0]) < .2*min(width,height)
                       for h in result):
                    continue
                source = points.reshape(-1,1,2)
                target, ok, _ = cv.calcOpticalFlowPyrLK(self.gray, gray, source, None, winSize=(21,21), maxLevel=3)
                if target is None or ok is None:
                    continue
                back, back_ok, _ = cv.calcOpticalFlowPyrLK(gray, self.gray, target, source.copy(), winSize=(21,21), maxLevel=2, flags=cv.OPTFLOW_USE_INITIAL_FLOW)
                if back is None or back_ok is None:
                    continue
                moved = target.reshape(-1,2)
                valid = ((ok.ravel() != 0) & (back_ok.ravel() != 0) &
                         (np.linalg.norm(back.reshape(-1,2)-points,axis=1) < 1.5) &
                         np.isfinite(moved).all(axis=1) & (moved[:,0] >= 0) & (moved[:,0] < width) &
                         (moved[:,1] >= 0) & (moved[:,1] < height))
                if valid.sum() < 17 or not valid[[0,4,8,5,9,17]].all():
                    continue
                motion = moved-points
                if np.linalg.norm(motion[valid],axis=1).max() > .18*np.hypot(width,height):
                    continue
                # Fill non-interaction joints only; thumb/index/wrist must be actually tracked.
                moved[~valid] = points[~valid]+np.median(motion[valid],axis=0)
                h = deepcopy(old)
                screen = np.array(h['landmarks_px'])
                screen[:,:2] = moved
                h['landmarks_px'] = screen.tolist()
                h['landmarks_normalized'] = (screen/[width,height,width]).tolist()
                h['bbox_px'] = [*moved.min(axis=0).tolist(), *moved.max(axis=0).tolist()]
                h['tracking_method'] = 'optical_flow'
                h['tracking_age_s'] = age
                result.append(h)
        self.gray, self.previous, self.time = gray, deepcopy(result), now
        return result
