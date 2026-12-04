"""OpenCV Zoo inference and a reusable, JSON-compatible landmark contract."""
from motionmuse import ROOT
from motionmuse.vision.hand_continuity import HandContinuity, palm_points, reliable, same_image_palm
from motionmuse.timing import monotonic_s
import sys
import time
import cv2 as cv
import numpy as np

ZOO = ROOT / 'vendor' / 'opencv_zoo_runtime' / 'models'
sys.path[:0] = [str(ZOO / 'palm_detection_mediapipe'), str(ZOO / 'handpose_estimation_mediapipe')]
from mp_palmdet import MPPalmDet
from mp_handpose import MPHandPose

NAMES = ['wrist'] + [f'{finger}_{joint}' for finger, joints in
    [('thumb', ['cmc', 'mcp', 'ip', 'tip']), ('index', ['mcp', 'pip', 'dip', 'tip']),
     ('middle', ['mcp', 'pip', 'dip', 'tip']), ('ring', ['mcp', 'pip', 'dip', 'tip']),
     ('pinky', ['mcp', 'pip', 'dip', 'tip'])] for joint in joints]
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
         (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
_FINGER_MIRROR_PAIRS = (
    (5, 17), (6, 18), (7, 19), (8, 20),
    (9, 13), (10, 14), (11, 15), (12, 16),
)


def _palm_orientation(points):
    """Signed 2D cross product (wrist->middle_mcp) x (index_mcp->pinky_mcp)."""
    v_mid = points[2] - points[0]
    v_across = points[3] - points[1]
    return float(v_mid[0] * v_across[1] - v_mid[1] * v_across[0])


class HandTracker:
    def __init__(self, palm_threshold=0.6, hand_threshold=0.8, max_hands=2, mirror=True, continuity_s=0.,
                 confidence_min=.8, handedness_min=.6, disambiguate_roles=False):
        self.palm = MPPalmDet(str(ROOT / 'models/palm_detection_mediapipe_2023feb.onnx'),
                              scoreThreshold=palm_threshold, nmsThreshold=0.3)
        self.pose = MPHandPose(str(ROOT / 'models/handpose_estimation_mediapipe_2023feb.onnx'),
                               confThreshold=hand_threshold)
        self.max_hands, self.mirror = max_hands, mirror
        self.confidence_min, self.handedness_min = confidence_min, handedness_min
        self.disambiguate_roles = bool(disambiguate_roles)
        self._configuration = dict(palm_threshold=palm_threshold, hand_threshold=hand_threshold,
                                   max_hands=max_hands, continuity_s=continuity_s,
                                   disambiguate_roles=self.disambiguate_roles)
        self.continuity = HandContinuity(continuity_s, confidence_min, handedness_min) if continuity_s > 0 else None
        self.tracks, self.next_id, self.frame_id = {}, 1, 0

    def configuration(self):
        return dict(self._configuration, confidence_min=self.confidence_min, handedness_min=self.handedness_min)

    def set_confidence_thresholds(self, confidence_min, handedness_min):
        if (confidence_min, handedness_min) == (self.confidence_min, self.handedness_min):
            return
        self.confidence_min, self.handedness_min = confidence_min, handedness_min
        self.tracks.clear()
        if self.continuity is not None:
            self.continuity = HandContinuity(self.continuity.grace_s, confidence_min, handedness_min)

    def _unflip_left_fingers(self, hand, previous_left):
        """Restore mirrored 4-finger chains when a back-of-left-hand is misclassified as Right."""
        cur = _palm_orientation(palm_points(hand, 'landmarks_normalized'))
        if abs(cur) < 1e-6:
            return
        if previous_left is not None:
            prev = _palm_orientation(previous_left[1])
            inverted = abs(prev) >= 1e-6 and (cur * prev < 0)
        else:
            inverted = (cur < 0) == self.mirror
        if not inverted:
            return
        for key in ('landmarks_px', 'landmarks_normalized', 'landmarks_world_m', 'landmark_xy_valid'):
            seq = hand.get(key)
            if seq is not None and len(seq) == 21:
                swapped = list(seq)
                for i, j in _FINGER_MIRROR_PAIRS:
                    swapped[i], swapped[j] = swapped[j], swapped[i]
                hand[key] = swapped
        hand['landmarks_unflipped'] = True

    def _disambiguate_roles(self, hands, now):
        """Resolve back-of-hand handedness flips using recent tracks and clear spatial separation."""
        if not self.disambiguate_roles or not hands:
            return
        previous = {role: track for role, track in self.tracks.items() if 0 < now-track[2] < .5}
        if len(hands) == 2:
            a, b = hands
            if a['handedness'] != b['handedness'] or same_image_palm(a, b):
                return
            pa, pb = palm_points(a, 'landmarks_normalized'), palm_points(b, 'landmarks_normalized')
            ca, cb = pa.mean(axis=0), pb.mean(axis=0)
            if float(np.linalg.norm(ca - cb)) < .12:
                return
            left_idx = None
            if previous:
                cost_ab = ((float(np.sqrt(np.mean(np.sum((pa - previous['Left'][1])**2, axis=1)))) if 'Left' in previous else 0.) +
                           (float(np.sqrt(np.mean(np.sum((pb - previous['Right'][1])**2, axis=1)))) if 'Right' in previous else 0.))
                cost_ba = ((float(np.sqrt(np.mean(np.sum((pb - previous['Left'][1])**2, axis=1)))) if 'Left' in previous else 0.) +
                           (float(np.sqrt(np.mean(np.sum((pa - previous['Right'][1])**2, axis=1)))) if 'Right' in previous else 0.))
                if cost_ab + .03 < cost_ba:
                    left_idx = 0
                elif cost_ba + .03 < cost_ab:
                    left_idx = 1
            if left_idx is None:
                if abs(float(ca[0] - cb[0])) < .12:
                    return
                # Facing camera: mirrored display puts anatomical Left on the left (smaller x).
                left_idx = 0 if (ca[0] < cb[0]) == self.mirror else 1
            for idx, role in ((left_idx, 'Left'), (1 - left_idx, 'Right')):
                if hands[idx]['handedness'] != role:
                    hands[idx]['handedness'] = role
                    hands[idx]['handedness_score'] = max(float(hands[idx]['handedness_score']), self.handedness_min)
                    hands[idx]['handedness_disambiguated'] = True
                    if role == 'Left':
                        self._unflip_left_fingers(hands[idx], previous.get('Left'))
        elif len(hands) == 1 and previous:
            hand = hands[0]
            role = hand['handedness']
            other = 'Right' if role == 'Left' else 'Left'
            if other not in previous:
                return
            points = palm_points(hand, 'landmarks_normalized')
            d_other = min(
                float(np.sqrt(np.mean(np.sum((points - previous[other][1])**2, axis=1)))),
                float(np.sqrt(np.mean(np.sum((points[[0, 3, 2, 1]] - previous[other][1])**2, axis=1)))),
            )
            d_own = float(np.sqrt(np.mean(np.sum((points - previous[role][1])**2, axis=1)))) if role in previous else float('inf')
            if d_other < .07 and d_own > .18:
                hand['handedness'] = other
                hand['handedness_score'] = max(float(hand['handedness_score']), self.handedness_min)
                hand['handedness_disambiguated'] = True
                if other == 'Left':
                    self._unflip_left_fingers(hand, previous.get('Left'))

    def _assign_track_ids(self, hands, now):
        # Anatomical role and palm geometry must agree. Retire the ID on an ambiguous crossing.
        previous = {role: track for role, track in self.tracks.items() if 0 < now-track[2] < .5}
        updated = previous.copy()
        roles = [h['handedness'] for h in hands]
        conflicts = self.continuity.conflicted_roles if self.continuity is not None else set()
        blocked = conflicts.union(role for role in roles if roles.count(role) > 1)
        observations, reliable_roles, opposite_matches = [], set(), set()
        for hand in hands:
            role = hand['handedness']
            points = palm_points(hand, 'landmarks_normalized')
            distances = {key: np.sqrt(np.mean(np.sum((points-track[1])**2, axis=1)))
                         for key, track in previous.items()}
            own = distances.get(role, float('inf'))
            other = min((d for key, d in distances.items() if key != role), default=float('inf'))
            trusted = reliable(hand, self.confidence_min, self.handedness_min)
            observations.append((hand, role, points, own, other, trusted))
            if trusted:
                reliable_roles.add(role)
                if hand.get('tracking_method') != 'optical_flow' and other < .05 and other+.01 < own:
                    opposite_matches.add(role)
        # A lone relabelled palm or a reciprocal swap invalidates the gesture. Two distinct hands
        # moving close together can put one palm near the other's old position without a swap.
        if opposite_matches and opposite_matches == reliable_roles:
            blocked.update(('Left', 'Right'))
            if self.continuity is not None:
                self.continuity.conflicted_roles.update(blocked)
                self.continuity.previous.clear()
        for role in blocked:
            updated.pop(role, None)
        for hand, role, points, own, other, trusted in observations:
            if role in blocked:
                hand['tracking_identity_conflict'] = True
            if role not in blocked and own < .2 and own+.01 < other:
                track_id = previous[role][0]
            else:
                track_id = self.next_id
                self.next_id += 1
            hand['track_id'] = track_id
            if role not in blocked and trusted:
                updated[role] = (track_id, points, now)
        self.tracks = updated

    def process(self, bgr, timestamp=None, timestamp_monotonic_s=None):
        """Return the display image and a packet timed at capture, before inference."""
        started = time.perf_counter()
        captured = time.time() if timestamp is None else timestamp
        now = monotonic_s() if timestamp_monotonic_s is None else timestamp_monotonic_s
        frame = cv.flip(bgr, 1) if self.mirror else bgr.copy()
        height, width = frame.shape[:2]
        hands = []
        palms = self.palm.infer(frame)
        for palm in sorted(palms, key=lambda p: -p[-1]):
            if len(hands) >= self.max_hands:
                break
            # Ignore boxes with no area in the actual image (invalid crop).
            x1, y1, x2, y2 = palm[:4]
            if min(x2, width) <= max(0, x1) or min(y2, height) <= max(0, y1):
                continue
            result = self.pose.infer(frame, palm)
            if result is None or not np.isfinite(result).all():
                continue
            screen = result[4:67].reshape(21, 3)
            world = result[67:130].reshape(21, 3)
            right = float(result[130])
            # This bundled OpenCV Zoo ONNX model labels unmirrored camera input.
            # Inference runs on `frame`, so undo its horizontal reflection for
            # anatomical roles. The MediaPipe Solutions API uses a different
            # convention; applying its non-mirrored correction reverses both hands.
            if self.mirror:
                right = 1.0 - right
            hands.append({
                'handedness': 'Right' if right > 0.5 else 'Left',
                'handedness_score': max(right, 1.0 - right),
                'confidence': float(result[131]), 'palm_confidence': float(palm[-1]),
                'bbox_px': result[:4].tolist(),
                'landmarks_px': screen.tolist(),
                'landmarks_normalized': (screen / [width, height, width]).tolist(),
                'landmarks_world_m': world.tolist(),
            })
        self._disambiguate_roles(hands, now)
        if self.continuity is not None:
            hands = self.continuity.update(frame, hands, now)[:self.max_hands]
        self._assign_track_ids(hands, now)
        self.frame_id += 1
        packet = {'schema_version': 1, 'frame_id': self.frame_id,
                  'timestamp_unix_s': captured, 'timestamp_monotonic_s': now,
                  'frame_width': width, 'frame_height': height,
                  'mirrored': self.mirror, 'inference_ms': round((time.perf_counter()-started)*1000, 2),
                  'landmark_names': NAMES, 'connections': EDGES, 'hands': hands}
        return frame, packet


def annotate(frame, packet):
    canvas = frame.copy()
    for hand in packet['hands']:
        color = (200, 224, 72) if hand['handedness'] == 'Left' else (90, 172, 255)
        points = np.rint(np.array(hand['landmarks_px'])[:, :2]).astype(int)
        for a, b in EDGES:
            cv.line(canvas, tuple(points[a]), tuple(points[b]), color, 2, cv.LINE_AA)
        for i, point in enumerate(points):
            xy = tuple(point)
            cv.circle(canvas, xy, 4, color, -1, cv.LINE_AA)
            cv.putText(canvas, str(i), (xy[0]+5, xy[1]-5), cv.FONT_HERSHEY_SIMPLEX, .35, (15, 15, 15), 3, cv.LINE_AA)
            cv.putText(canvas, str(i), (xy[0]+5, xy[1]-5), cv.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1, cv.LINE_AA)
        x, y = points[0]
        label = f"{hand['handedness']} #{hand['track_id']} {hand['confidence']:.0%}"
        cv.putText(canvas, label, (max(0, x-30), max(20, min(canvas.shape[0]-10, y+28))),
                   cv.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv.LINE_AA)
    return canvas
