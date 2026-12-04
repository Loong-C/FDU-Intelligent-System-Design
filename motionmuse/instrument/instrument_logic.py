"""Time-based chord selection and strum events. No camera, drawing or audio I/O.

Four-chord/strum concept references SMF-an/MotionMuse; implementation is new.
"""
from collections import deque
from dataclasses import dataclass
import math
from statistics import median
import numpy as np
from motionmuse.instrument.instrument_geometry import InstrumentLayout, display_to_raw_xy, instrument_to_display_xy, project
from motionmuse.audio.music import Performance, LEGACY_DEGREES, LEGACY_NOTES
from motionmuse.timing import monotonic_s


@dataclass(frozen=True)
class InteractionConfig:
    chord_dwell_s: float = .10
    selection_grace_s: float = 0.
    strum_gap_s: float = 0.
    chord_margin: float = .015
    confidence_min: float = .8
    handedness_min: float = .6
    above_v: float = .45
    below_v: float = .55
    min_speed_uv_s: float = .6
    full_velocity_speed: float = 3.0
    cooldown_s: float = .18
    max_gap_s: float = .25
    max_age_s: float = .35
    max_jump_uv: float = .45
    max_speed_uv_s: float = 12.
    chord_nodes: tuple = (8,)
    strum_node: int = 4
    downstroke_only: bool = False
    strum_path_enabled: bool = True
    strum_tracking_margin: float = .35
    selection_margin_fraction: float | None = .05
    adaptive_grace: bool = False
    min_velocity: int = 48
    selection_reacquire_s: float = 0.
    selection_latch: bool = False
    strum_motion_space: str = 'board'
    max_jump_image_diag: float = .15
    max_speed_image_diag_s: float = 1.5
    max_board_shift_image_diag: float = .06
    selection_release_s: float | None = None
    board_latch_hold_s: float = 0.
    strum_detection_mode: str = 'axis'
    relative_trigger_amp: float = .28
    relative_rearm_amp: float = .18
    relative_min_speed: float = 1.0
    relative_full_speed: float = 6.0
    relative_smoothing: float = .65
    selection_smoothing: float = 1.0

    def __post_init__(self):
        values = [v for v in vars(self).values() if isinstance(v, (float, int))]
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Thresholds must be finite')
        if not (0 < self.above_v < .5 < self.below_v < 1):
            raise ValueError('Strum thresholds must surround v=.5')
        if (min(self.chord_dwell_s, self.min_speed_uv_s, self.max_gap_s, self.max_age_s,
                self.max_jump_uv, self.max_speed_uv_s) <= 0 or self.cooldown_s < 0 or
                not 0 <= self.chord_margin < .07 or not 0 <= self.confidence_min <= 1 or
                not 0 <= self.handedness_min <= 1 or self.full_velocity_speed <= self.min_speed_uv_s):
            raise ValueError('Invalid interaction thresholds')
        if (not 0 <= self.selection_grace_s <= .3 or not 0 <= self.strum_gap_s <= .3 or
                not 0 <= self.selection_reacquire_s <= .5):
            raise ValueError('Invalid temporal grace')
        if (self.selection_release_s is not None and
                (type(self.selection_release_s) not in (int, float) or not 0 < self.selection_release_s <= 2.)):
            raise ValueError('Invalid selection_release_s')
        if type(self.board_latch_hold_s) not in (int, float) or not 0 <= self.board_latch_hold_s <= 2.:
            raise ValueError('Invalid board_latch_hold_s')
        if type(self.adaptive_grace) is not bool or type(self.min_velocity) is not int or not 1 <= self.min_velocity <= 127:
            raise ValueError('Invalid adaptive grace or MIDI velocity floor')
        if type(self.downstroke_only) is not bool:
            raise ValueError('downstroke_only must be boolean')
        if type(self.selection_latch) is not bool:
            raise ValueError('selection_latch must be boolean')
        if (self.strum_motion_space not in ('board', 'image') or
                any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                    for value in (self.max_jump_image_diag, self.max_speed_image_diag_s, self.max_board_shift_image_diag))):
            raise ValueError('Invalid strum motion space or image thresholds')
        if (self.strum_detection_mode not in ('axis', 'relative', 'hybrid') or
                any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                    for value in (self.relative_trigger_amp, self.relative_rearm_amp,
                                  self.relative_min_speed, self.relative_full_speed, self.relative_smoothing)) or
                self.relative_full_speed <= self.relative_min_speed or self.relative_smoothing > 1.):
            raise ValueError('Invalid relative strum detection settings')
        if (type(self.selection_smoothing) not in (int, float) or
                not math.isfinite(self.selection_smoothing) or not 0 < self.selection_smoothing <= 1.):
            raise ValueError('Invalid selection_smoothing')
        if not isinstance(self.chord_nodes, (tuple, list)):
            raise ValueError('Landmark indices must be in 0..20')
        object.__setattr__(self, 'chord_nodes', tuple(self.chord_nodes))
        if (not self.chord_nodes or any(type(i) is not int or i not in range(21) for i in self.chord_nodes) or
                type(self.strum_node) is not int or self.strum_node not in range(21)):
            raise ValueError('Landmark indices must be in 0..20')
        if (type(self.strum_path_enabled) is not bool or not 0 <= self.strum_tracking_margin <= .5 or
                (self.selection_margin_fraction is not None and
                 (not isinstance(self.selection_margin_fraction, (int, float)) or not 0 <= self.selection_margin_fraction <= .25))):
            raise ValueError('Invalid region/trajectory settings')


@dataclass(frozen=True)
class SelectionObservation:
    track_id: int
    region: str
    dwell_start: float
    seen_at: float
    confirmed: bool


@dataclass(frozen=True)
class AxisCrossing:
    time: float
    selection: str | None


class InstrumentLogic:
    def __init__(self, layout=None, config=None, clock=monotonic_s, performance=None, *, legacy_strum=False):
        self.layout, self.config, self.clock = layout or InstrumentLayout(), config or InteractionConfig(), clock
        self.legacy_strum = legacy_strum
        self.performance = performance or Performance()
        self.event_id = 0
        self.last_frame = self.last_time = None
        self.frame_intervals = deque(maxlen=10)
        self.frame_interval_s = None
        self.last_event_time = -math.inf
        self.last_board_valid_time = None
        self.current_chord = None
        self.roles = {}
        self._reset()

    def _reset_axis_strum(self):
        self.previous = self.anchor = None
        self.axis_side = None
        self.axis_contact = None
        self.crossing = None
        self.strum_missing = False
        self.strum_state = 'unarmed'

    def _reset_strum(self):
        self._reset_axis_strum()
        self.rel_state = 'armed'
        self.rel_smoothed = self.rel_trough = self.rel_peak = None
        self.rel_prev_time = self.rel_tid = None

    def _reset(self, *, selection_memory=None, suspended_latch=None):
        if self.config.selection_latch:
            self.current_chord = None
        self.selection_memory = selection_memory
        self.suspended_latch = suspended_latch
        self.selection_changes = deque()
        self.candidate = self.candidate_since = self.left_track = None
        self.chord_valid = False
        self.last_selection_time = self.selection_ready_at = None
        self.chord_point_uv = self.chord_reason = None
        self.smoothed_chord_uv = None
        self.chord_dwell_progress = 0.
        self.strum_point_uv = self.strum_point_local = self.strum_reason = None
        self.strum_in_region = False
        self._reset_strum()

    def selection(self, key):
        if key is None:
            return dict(degree=None, label=None, chord=None, notes_midi=[])
        legacy = key in LEGACY_DEGREES
        voice = self.performance.voice(LEGACY_DEGREES[key] if legacy else int(key))
        if legacy and self.performance.mode == 'chord' and self.performance.tonic == 'C':
            voice['notes_midi'] = list(LEGACY_NOTES[key])
        return voice

    def set_performance(self, performance):
        if performance == self.performance:
            return
        self.performance = performance
        self.current_chord = None
        self.last_event_time = -math.inf
        self.invalidate('performance_changed')

    def _state(self, reason=None, speed=None):
        selected, candidate = self.selection(self.current_chord), self.selection(self.candidate)
        chord_mode = self.performance.mode == 'chord'
        return {'current_chord': selected['chord'], 'chord_valid': self.chord_valid and chord_mode,
                'chord_stale': selected['chord'] is not None and not self.chord_valid,
                'candidate_chord': candidate['chord'], 'candidate_since_monotonic_s': self.candidate_since,
                'selected_degree': selected['degree'], 'selected_label': selected['label'],
                'selection_valid': self.chord_valid, 'candidate_degree': candidate['degree'],
                'selection_latched': self.chord_reason == 'selection_latched',
                'candidate_label': candidate['label'], 'selection_point_uv': self.chord_point_uv,
                'selection_reason': self.chord_reason or reason,
                'selection_dwell_progress': self.chord_dwell_progress,
                'chord_point_uv': self.chord_point_uv, 'chord_nodes': list(self.config.chord_nodes),
                'chord_reason': self.chord_reason or reason,
                'chord_dwell_progress': self.chord_dwell_progress,
                'strum_point_uv': self.strum_point_uv, 'strum_point_local': self.strum_point_local,
                'strum_in_region': self.strum_in_region, 'downstroke_only': self.config.downstroke_only,
                'frame_interval_s': self.frame_interval_s,
                'effective_selection_grace_s': self._grace(self.config.selection_grace_s),
                'effective_strum_gap_s': self._grace(self.config.strum_gap_s),
                'strum_reason': self.strum_reason or reason or (
                    'strum_waiting_crossing' if (self.anchor or (self.config.strum_detection_mode != 'axis' and self.rel_smoothed is not None))
                    else 'strum_waiting_start_side'),
                'strum_state': self.strum_state, 'strum_detection_mode': self.config.strum_detection_mode,
                'last_event_id': self.event_id,
                'reason': reason, 'strum_speed_uv_s': speed}

    def invalidate(self, reason='camera_unavailable'):
        self._reset()
        self.roles = {}
        return self._state(reason)

    def _grace(self, base):
        if not base or not self.config.adaptive_grace or self.frame_interval_s is None:
            return base
        return min(.30, max(base, 2.5 * self.frame_interval_s))

    def _point(self, hand, nodes):
        if hand is None:
            return None
        if hand.get('interaction_eligible') is False:
            return None
        try:
            confidence = float(hand['confidence'])
            handedness = float(hand.get('handedness_score', 1.))
            uv = np.asarray(hand['landmarks_instrument_uv'], dtype=np.float64)
            selected_nodes = list(nodes)
            if 'landmark_xy_valid' in hand:
                valid = np.asarray(hand['landmark_xy_valid'])
                if valid.shape != (21,) or valid.dtype != np.bool_:
                    return None
                if len(selected_nodes) == 1:
                    if not valid[selected_nodes[0]]:
                        return None
                else:
                    selected_nodes = [n for n in selected_nodes if valid[n]]
                    min_valid = len(nodes) if len(nodes) <= 2 else (len(nodes) + 2) // 2
                    if len(selected_nodes) < min_valid:
                        return None
            if (not math.isfinite(confidence) or confidence < self.config.confidence_min or
                    not math.isfinite(handedness) or handedness < self.config.handedness_min or
                    uv.shape != (21, 2) or not np.isfinite(uv).all()):
                return None
            return uv[selected_nodes].mean(axis=0)
        except (KeyError, ValueError, TypeError):
            return None

    def _strum_image_point(self, right, frame_size):
        try:
            points = np.asarray(right['landmarks_px'], dtype=np.float64)
            if points.shape not in ((21, 2), (21, 3)):
                return None
            xy = points[self.config.strum_node, :2]
            if not np.isfinite(xy).all() or np.any(xy < 0) or np.any(xy >= frame_size):
                return None
            return xy / math.hypot(*frame_size)
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    def _chord(self, hand, now):
        point = self._point(hand, self.config.chord_nodes)
        self.chord_dwell_progress = 0.
        if point is None:
            self.smoothed_chord_uv = None
            self.chord_point_uv = None
            if self.config.selection_latch and self.chord_valid:
                # The performer keeps the confirmed note until a usable left-hand observation changes it.
                self.candidate = self.candidate_since = None
                self.chord_reason, self.chord_dwell_progress = 'selection_latched', 1.
                return
            self.candidate = self.candidate_since = self.left_track = None
            self.chord_valid = False
            self.chord_reason = ('left_hand_missing' if hand is None else
                                 'left_hand_projection_unavailable' if hand.get('interaction_eligible') is False else
                                 'left_hand_unreliable')
            memory = self.selection_memory
            if memory is not None:
                wrong_hand = hand is not None and hand.get('track_id') != memory.track_id
                if (wrong_hand or self.chord_reason == 'left_hand_projection_unavailable' or
                        now - memory.seen_at > self._reacquire_window(memory) + 1e-9):
                    self.selection_memory = None
            return
        memory, self.selection_memory = self.selection_memory, None
        track = hand.get('track_id')
        if track is None or track != self.left_track:
            self.smoothed_chord_uv = None
            if not self.config.selection_latch:
                self.chord_valid = False
            self.candidate = self.candidate_since = None
        self.left_track = track
        alpha = self.config.selection_smoothing
        if alpha < 1. and self.smoothed_chord_uv is not None:
            point = alpha * point + (1. - alpha) * self.smoothed_chord_uv
        self.smoothed_chord_uv = point
        self.chord_point_uv = point.tolist()
        raw_chord = self.layout.chord_at(point)
        margin = lambda key: self.layout.selection_margin(key, self.config.chord_margin, self.config.selection_margin_fraction)
        # A fresh hand may stay in the previous cell's margin; stale cached chords may not.
        if self.chord_valid and raw_chord is not None:
            if self.layout.contains_chord(self.current_chord, point, -margin(self.current_chord)):
                self.candidate = self.current_chord
                if self.config.selection_latch:
                    self.candidate_since = None
                self.chord_reason, self.chord_dwell_progress = 'selected', 1.
                if raw_chord == self.current_chord:
                    self._remember_selection(now)
                return
        detected = self.layout.chord_at(point, margin(raw_chord))
        if self.config.selection_latch and self.chord_valid:
            self._update_latched_selection(raw_chord, detected, now)
            return
        self.chord_valid = False
        if self.config.selection_latch:
            self.current_chord = None
        if detected is None:
            self.candidate = self.candidate_since = None
            self.chord_reason = 'chord_boundary' if raw_chord is not None else 'outside_chord_regions'
            return
        resume = (memory is not None and self.candidate is None and
                  track == memory.track_id and detected == memory.region and
                  now - memory.seen_at <= self._reacquire_window(memory) + 1e-9)
        if resume:
            self.candidate, self.candidate_since = detected, memory.dwell_start
        elif detected != self.candidate:
            self.candidate, self.candidate_since = detected, now
        self.chord_reason = 'dwelling'
        self.chord_dwell_progress = min(1., max(0., (now - self.candidate_since) / self.config.chord_dwell_s))
        if self.candidate_since is not None and now - self.candidate_since >= self.config.chord_dwell_s - 1e-9:
            self._confirm_selection(detected, now if resume else self.candidate_since + self.config.chord_dwell_s)
            self.chord_reason, self.chord_dwell_progress = 'selected', 1.
        self._remember_selection(now)

    def _update_latched_selection(self, raw_chord, detected, now):
        if raw_chord is not None and detected is None:
            # The finger is still on the instrument, but too close to an edge to confirm a new cell.
            self.candidate = self.candidate_since = None
            self.chord_reason, self.chord_dwell_progress = 'selection_latched', 1.
            return
        if self.candidate_since is None or self.candidate != detected:
            self.candidate, self.candidate_since = detected, now
        dwell = (self.config.selection_release_s
                 if detected is None and self.config.selection_release_s is not None
                 else self.config.chord_dwell_s)
        elapsed = now - self.candidate_since
        self.chord_dwell_progress = min(1., elapsed / dwell)
        if elapsed < dwell - 1e-9:
            self.chord_reason = 'selection_releasing' if detected is None else 'selection_changing'
            return
        self._confirm_selection(detected, self.candidate_since + dwell)
        self.chord_reason = 'selected' if self.chord_valid else 'outside_chord_regions'
        self.chord_dwell_progress = 1. if self.chord_valid else 0.
        self.candidate_since = None

    def _confirm_selection(self, key, effective_time):
        self.current_chord = key
        self.chord_valid = key is not None
        self.selection_ready_at = effective_time if self.chord_valid else None
        if self.config.selection_latch:
            self.selection_changes.append((effective_time, key))

    def _reacquire_window(self, observation):
        if self.config.selection_latch:
            return self._grace(self.config.selection_grace_s)
        if observation.confirmed:
            return self.config.selection_reacquire_s
        return min(self.config.selection_reacquire_s, self._grace(self.config.selection_grace_s))

    def _remember_selection(self, now):
        # A confirmed latched note needs no reacquisition timer. Partial dwell still needs fresh support.
        remember = (not self.chord_valid and self.config.selection_grace_s > 0 if self.config.selection_latch
                    else self.config.selection_reacquire_s > 0)
        if remember:
            start = self.candidate_since
            if start is None:
                start = self.selection_ready_at - self.config.chord_dwell_s
            self.selection_memory = SelectionObservation(self.left_track, self.candidate, start, now, self.chord_valid)

    def _side(self, v):
        return 'above' if v <= self.config.above_v else 'below' if v >= self.config.below_v else 'crossing'

    def _observe_strum_axis(self, coordinate, crossing_time):
        crossing = None
        if crossing_time is not None:
            key = next((key for since, key in reversed(self.selection_changes)
                        if since <= crossing_time + 1e-9), None)
            crossing = AxisCrossing(crossing_time, key)
        if coordinate == .5:
            if self.axis_contact is None:
                self.axis_contact = crossing
            return
        side = coordinate > .5
        if self.axis_side is not None and side != self.axis_side:
            # The latest change of side must cross the finite axis. A return across
            # the axis before reaching the opposite threshold undoes an earlier sweep.
            self.crossing = self.axis_contact or crossing
        self.axis_side = side
        self.axis_contact = None

    def _relative_thumb_value(self, right, packet):
        """Hand-normalized thumb projection along the board's display-space downward strum normal."""
        if right is None or right.get('interaction_eligible') is False:
            return None
        frame_size = (packet.get('frame_width'), packet.get('frame_height'))
        mirrored = packet.get('mirrored')
        if not all(type(n) is int and n > 0 for n in frame_size) or type(mirrored) is not bool:
            return None
        try:
            points = np.asarray(right['landmarks_px'], dtype=np.float64)
            if points.shape not in ((21, 2), (21, 3)):
                return None
            if 'landmark_xy_valid' in right:
                valid = np.asarray(right['landmark_xy_valid'])
                if valid.shape != (21,) or valid.dtype != np.bool_ or not valid[[0, 5, 9, self.config.strum_node]].all():
                    return None
            wrist, mcp5, mcp9, tip = points[0, :2], points[5, :2], points[9, :2], points[self.config.strum_node, :2]
            if not np.isfinite([wrist, mcp5, mcp9, tip]).all():
                return None
            palm_span = max(float(np.linalg.norm(mcp5 - wrist)), float(np.linalg.norm(mcp9 - wrist)))
            if palm_span < 12.:
                return None
            pair_uv = self.layout.strum_normal_board_points()
            if pair_uv is None:
                return None
            pair_px = instrument_to_display_xy(
                pair_uv, packet.get('instrument', {}).get('homography_instrument_to_camera'),
                frame_size[0], mirrored)
            if pair_px is None or not np.isfinite(pair_px).all():
                return None
            axis_vec = pair_px[1] - pair_px[0]
            norm = float(np.linalg.norm(axis_vec))
            if norm < 1e-6:
                return None
            down_dir = axis_vec / norm
            return float(np.dot(tip - wrist, down_dir)) / palm_span
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    def _update_relative_strum(self, rel_val, now, tid, in_zone, max_segment_s):
        """Causal wrist-relative downstroke detector; returns (triggered_speed, rearmed)."""
        c = self.config
        if rel_val is None:
            self.rel_smoothed = self.rel_trough = self.rel_peak = None
            self.rel_prev_time = self.rel_tid = None
            return None, False
        if (self.rel_smoothed is None or self.rel_prev_time is None or
                self.rel_tid != tid or now - self.rel_prev_time > max_segment_s + 1e-9):
            self.rel_smoothed = self.rel_trough = self.rel_peak = rel_val
            self.rel_state = 'armed'
            self.rel_prev_time = now
            self.rel_tid = tid
            return None, False
        dt = now - self.rel_prev_time
        if dt <= 0:
            return None, False
        prev_smoothed = self.rel_smoothed
        smoothed = c.relative_smoothing * rel_val + (1. - c.relative_smoothing) * prev_smoothed
        vel = (smoothed - prev_smoothed) / dt
        self.rel_smoothed = smoothed
        self.rel_prev_time = now
        if not in_zone:
            self.rel_trough = self.rel_peak = smoothed
            return None, False
        if self.rel_state == 'armed':
            if smoothed < self.rel_trough:
                self.rel_trough = smoothed
            elif (smoothed - self.rel_trough >= c.relative_trigger_amp and
                  vel >= c.relative_min_speed):
                return vel, False
        else:
            if smoothed > self.rel_peak:
                self.rel_peak = smoothed
            elif self.rel_peak - smoothed >= c.relative_rearm_amp:
                self.rel_state = 'armed'
                self.rel_trough = smoothed
                return None, True
        return None, False

    def _emit_strum(self, frame, now, key, direction, velocity, crossing_time=None):
        self.event_id += 1
        self.last_event_time = now
        self.strum_reason = 'strum_triggered'
        event = {'event_id': self.event_id, 'source_frame_id': frame, 'timestamp_monotonic_s': self.clock(),
                 'source_timestamp_monotonic_s': now,
                 'direction': direction, 'velocity': velocity,
                 **self.selection(key), 'mode': self.performance.mode,
                 'tonic': self.performance.tonic, 'duration_ms': 900,
                 'performance_revision': self.performance.revision}
        if crossing_time is not None:
            event['crossing_timestamp_monotonic_s'] = crossing_time
        return event

    def _try_relative_event(self, frame, now, rel_speed, rel_rearmed, coordinate, board_point, image_point):
        c = self.config
        if rel_speed is not None:
            key = self.current_chord if self.chord_valid else None
            if key is None:
                self.strum_reason = 'selection_not_ready'
                return self._state(), []
            if now - self.last_event_time < c.cooldown_s - 1e-9:
                self.rel_state = 'down'
                self.rel_peak = self.rel_smoothed
                self.strum_reason = 'strum_cooldown'
                return self._state('slow_crossing_or_cooldown', rel_speed), []
            velocity = int(np.clip(round(c.min_velocity + (127 - c.min_velocity) *
                                         (rel_speed - c.relative_min_speed) /
                                         (c.relative_full_speed - c.relative_min_speed)), 1, 127))
            self.rel_state = 'down'
            self.rel_peak = self.rel_smoothed
            # Interlock with axis detector so the tail of the same downstroke never fires a second note.
            self.anchor = ('below', max(coordinate, c.below_v), now, board_point, image_point)
            self.crossing = None
            self.strum_state = 'below'
            event = self._emit_strum(frame, now, key, 'down', velocity)
            return self._state(speed=rel_speed), [event]
        if rel_rearmed and self.strum_reason is None:
            self.strum_reason = 'strum_upstroke_rearmed'
        return self._state(), []

    def process(self, perception_packet):
        p, c = perception_packet, self.config
        self.strum_point_uv = self.strum_point_local = self.strum_reason = None
        self.strum_in_region = False
        try:
            now, frame, received = float(p['timestamp_monotonic_s']), p['frame_id'], self.clock()
            valid_time = (math.isfinite(now) and isinstance(frame, int) and
                          -.01 <= received - now <= c.max_age_s and
                          (self.last_time is None or now > self.last_time) and
                          (self.last_frame is None or frame > self.last_frame))
        except (KeyError, TypeError, ValueError):
            valid_time = False
        if not valid_time:
            self._reset()
            return self._state('stale_or_out_of_order_frame'), []
        if self.last_time is not None:
            interval = now - self.last_time
            if interval > c.max_gap_s:
                self._reset()
                self.frame_intervals.clear()
                self.frame_interval_s = None
            else:
                self.frame_intervals.append(interval)
                self.frame_interval_s = median(self.frame_intervals)
        self.last_frame, self.last_time = frame, now
        if p.get('status') != 'running':
            self._reset()
            return self._state('board_or_service_unavailable'), []
        if p.get('instrument', {}).get('status') not in ('valid', 'predicted'):
            suspended = self.suspended_latch
            if (suspended is None and c.selection_latch and c.board_latch_hold_s > 0 and
                    self.chord_valid and self.last_board_valid_time is not None):
                suspended = (self.current_chord, self.selection_ready_at, self.last_board_valid_time)
            if suspended is not None and now - suspended[2] > c.board_latch_hold_s + 1e-9:
                suspended = None
            self._reset(suspended_latch=suspended)
            return self._state('board_or_service_unavailable'), []
        self.last_board_valid_time = now
        hands = p.get('hands', [])
        roles = [h.get('handedness') for h in hands]
        ids = [h.get('track_id') for h in hands]
        if (any(hand.get('tracking_identity_conflict') for hand in hands) or
                any(role not in ('Left', 'Right') for role in roles) or len(set(roles)) != len(roles) or
                any(not isinstance(tid, int) for tid in ids) or len(set(ids)) != len(ids)):
            self._reset()
            self.roles = {}
            return self._state('ambiguous_hand_identity'), []
        new_roles = dict(zip(ids, roles))
        if any(tid in self.roles and self.roles[tid] != role for tid, role in new_roles.items()):
            self._reset()
            self.roles = new_roles
            return self._state('hand_identity_changed'), []
        self.roles = new_roles
        by_role = dict(zip(roles, hands))
        selection_grace = self._grace(c.selection_grace_s)
        strum_gap = self._grace(c.strum_gap_s)
        if (self.chord_reason == 'selection_temporarily_held' and
                now - self.last_selection_time > selection_grace + 1e-9):
            self._reset(selection_memory=self.selection_memory)
        if self.suspended_latch is not None:
            key, ready_at, held_from = self.suspended_latch
            self.suspended_latch = None
            if c.selection_latch and now - held_from <= c.board_latch_hold_s + 1e-9 and key is not None:
                self.current_chord = key
                self.chord_valid = True
                self.selection_ready_at = ready_at
                self.selection_changes.append((ready_at if ready_at is not None else now, key))
        previous_selection = self.chord_valid
        previous_track = self.left_track
        self._chord(by_role.get('Left'), now)
        # The next right-hand segment may straddle several left-hand observations.
        # Keep its starting selection and any changes since that sample.
        segment_start = self.previous[1] if self.previous is not None else now
        while len(self.selection_changes) > 1 and self.selection_changes[1][0] <= segment_start:
            self.selection_changes.popleft()
        if self.chord_reason == 'selected':
            self.last_selection_time = now
        elif (not c.selection_latch and previous_selection and self.last_selection_time is not None and selection_grace > 0 and
              now-self.last_selection_time <= selection_grace + 1e-9 and
              self.chord_reason in ('left_hand_missing', 'left_hand_unreliable', 'chord_boundary') and
              (by_role.get('Left') is None or by_role['Left'].get('track_id') == previous_track)):
            self.chord_valid = True
            self.left_track = previous_track
            self.chord_reason = 'selection_temporarily_held'
        right = by_role.get('Right')
        frame_size = image_point = previous_in_current_pose = None
        if c.strum_motion_space == 'image':
            frame_size = (p.get('frame_width'), p.get('frame_height'))
            mirrored = p.get('mirrored')
            if not all(type(n) is int and n > 0 for n in frame_size) or type(mirrored) is not bool:
                self._reset_strum()
                self.strum_reason = 'strum_image_unavailable'
                return self._state(), []
            if self.previous is not None and (frame_size, mirrored) != self.previous[4]:
                self._reset_strum()
                self.strum_reason = 'strum_frame_size_changed'
                return self._state(), []
            if right is not None:
                image_point = self._strum_image_point(right, frame_size)
                if image_point is None:
                    self._reset_strum()
                    self.strum_reason = 'strum_image_unavailable'
                    return self._state(), []
            start_image = self.previous[0] if self.previous is not None else image_point
            if start_image is not None:
                raw = display_to_raw_xy([start_image * math.hypot(*frame_size)], frame_size[0], mirrored)
                mapped = project(raw, p['instrument'].get('homography_camera_to_instrument'))
                if mapped is None:
                    self._reset_strum()
                    self.strum_reason = 'invalid_region_projection'
                    return self._state(), []
                previous_in_current_pose = mapped[0]
                if self.previous is not None:
                    # Where would the old board point appear in this frame if the thumb had stayed on it?
                    moved = project([self.previous[3]], p['instrument'].get('homography_instrument_to_camera'))
                    if moved is None:
                        self._reset_strum()
                        self.strum_reason = 'invalid_region_projection'
                        return self._state(), []
                    if np.linalg.norm(moved[0] - raw[0]) > c.max_board_shift_image_diag * math.hypot(*frame_size):
                        if c.strum_detection_mode == 'axis':
                            self._reset_strum()
                            self.strum_reason = 'strum_board_shift'
                            return self._state(), []
                        # Reset board-relative axis history, but keep wrist-relative thumb continuity.
                        self._reset_axis_strum()
                        previous_in_current_pose = None
        point = self._point(right, (c.strum_node,))
        if point is not None:
            self.strum_point_uv = point.tolist()
            local_point = self.layout.strum_motion_point(point)
            self.strum_point_local = local_point.tolist() if np.isfinite(local_point).all() else None
            self.strum_in_region = self.layout.in_strum_band(point)
        # Earlier recordings measured motion in the strum region and armed only
        # after selection, with both endpoints inside the tracking zone.
        expanded_path = c.strum_path_enabled and not self.legacy_strum
        observe_during_dwell = expanded_path and self.chord_reason == 'dwelling'
        finishing_latched_strum = c.selection_latch and self.previous is not None and (
            self.axis_contact is not None or self.crossing is not None or
            any(key is not None for _, key in self.selection_changes))
        can_track = self.chord_valid or observe_during_dwell or finishing_latched_strum
        if not self.chord_valid:
            self.strum_reason = 'selection_not_ready'
        if not can_track or point is None:
            self.strum_reason = ('selection_not_ready' if not self.chord_valid else
                                 'right_hand_missing' if right is None else 'right_hand_unreliable')
            if (not self.legacy_strum and point is None and right is not None and
                    self.previous is not None and right['track_id'] != self.previous[2]):
                self._reset_strum()
                self.strum_reason = 'strum_identity_changed'
                return self._state('strum_track_changed_or_jump'), []
            if (can_track and point is None and self.previous is not None and
                    strum_gap > 0 and now-self.previous[1] <= strum_gap + 1e-9):
                self.strum_missing = True
                self.strum_reason = 'strum_waiting_reacquisition'
                return self._state(), []
            self._reset_strum()
            return self._state('fresh_chord_and_strum_hand_required'), []
        if self.strum_missing and self.previous is not None and now-self.previous[1] > strum_gap + 1e-9:
            self._reset_strum()
        # Only an observed dropout may span multiple otherwise fresh frame intervals.
        max_segment_s = strum_gap if self.strum_missing and not self.legacy_strum else c.max_gap_s
        self.strum_missing = False
        in_zone = (self.layout.in_strum_tracking_zone(point, c.strum_tracking_margin) if c.strum_path_enabled
                   else self.strum_in_region)
        if not in_zone:
            self.strum_reason = 'outside_strum_zone'
            if not expanded_path:
                self._reset_strum()
                return self._state('fresh_chord_and_strum_hand_required'), []
        coordinate = self.layout.strum_coordinate(point)
        board_point = point.copy()
        point = self.layout.strum_motion_point(point)
        if not np.isfinite(point).all() or not math.isfinite(coordinate):
            self._reset_strum()
            return self._state('invalid_region_projection'), []
        tid, side = right['track_id'], self._side(coordinate)
        previous = self.previous
        if image_point is not None:
            motion_point = image_point
            max_jump, max_speed = c.max_jump_image_diag, c.max_speed_image_diag_s
        else:
            motion_point = board_point if expanded_path else point
            max_jump, max_speed = c.max_jump_uv, c.max_speed_uv_s
        self.previous = (motion_point, now, tid, board_point, (frame_size, p.get('mirrored')))
        use_relative = c.strum_detection_mode in ('relative', 'hybrid') and not self.legacy_strum
        if previous is None:
            self._observe_strum_axis(coordinate, None)
            if side != 'crossing':
                self.anchor = (side, coordinate, now, board_point, image_point)
            self.strum_state = side if self.anchor else 'unarmed'
            if use_relative:
                rel_val = self._relative_thumb_value(right, p)
                rel_speed, rel_rearmed = self._update_relative_strum(rel_val, now, tid, in_zone, max(max_segment_s, strum_gap))
                return self._try_relative_event(frame, now, rel_speed, rel_rearmed, coordinate, board_point, image_point)
            return self._state(), []
        distance = float(np.linalg.norm(motion_point - previous[0]))
        dt = now - previous[1]
        # Image mode needs an observed crossing even when both samples must stay inside the strum band.
        require_crossing = c.strum_path_enabled or image_point is not None
        fraction = self.layout.strum_crossing_fraction(previous[3], board_point) if require_crossing else None
        if fraction is not None and previous_in_current_pose is not None:
            # Hold the board pose fixed to measure how much of the crossing came from the observed thumb motion.
            relative_motion = coordinate - self.layout.strum_coordinate(previous[3])
            hand_motion = coordinate - self.layout.strum_coordinate(previous_in_current_pose)
            if (not math.isfinite(hand_motion) or hand_motion * relative_motion <= 0 or
                    abs(hand_motion) < .5 * abs(relative_motion)):
                fraction = None
                self.axis_contact = self.crossing = None
        if (tid != previous[2] or dt > max_segment_s + 1e-9 or
                (distance > max_jump and fraction is None) or distance / dt > max_speed):
            if tid != previous[2]:
                self.strum_reason = 'strum_identity_changed'
            elif in_zone or fraction is not None:
                self.strum_reason = 'strum_motion_outlier'
            self._reset_strum()
            return self._state('strum_track_changed_or_jump'), []
        rel_speed, rel_rearmed = (self._update_relative_strum(
            self._relative_thumb_value(right, p), now, tid, in_zone, max(max_segment_s, strum_gap))
            if use_relative else (None, False))
        self._observe_strum_axis(coordinate, previous[1] + dt*fraction if fraction is not None else None)
        self.strum_state = side
        if c.strum_detection_mode == 'relative' and not self.legacy_strum:
            return self._try_relative_event(frame, now, rel_speed, rel_rearmed, coordinate, board_point, image_point)
        if side == 'crossing':
            if use_relative:
                return self._try_relative_event(frame, now, rel_speed, rel_rearmed, coordinate, board_point, image_point)
            return self._state(), []
        anchor = self.anchor
        self.anchor = (side, coordinate, now, board_point, image_point)
        if anchor is None or side == anchor[0]:
            self.crossing = None
            if use_relative:
                return self._try_relative_event(frame, now, rel_speed, rel_rearmed, coordinate, board_point, image_point)
            return self._state(), []
        crossing, self.crossing = self.crossing, None
        if require_crossing and crossing is None:
            if use_relative and rel_speed is not None:
                return self._try_relative_event(frame, now, rel_speed, rel_rearmed, coordinate, board_point, image_point)
            self.strum_reason = 'strum_missed_axis' if in_zone else 'outside_strum_zone'
            return self._state(), []
        key = self.current_chord if self.chord_valid else None
        if crossing is not None:
            if c.selection_latch:
                key = crossing.selection
            elif key is not None and crossing.time < self.selection_ready_at - 1e-9:
                key = None
        if key is None:
            self.strum_reason = 'selection_not_ready'
            return self._state(), []
        if c.downstroke_only and side == 'above':
            self.strum_reason = 'strum_upstroke_rearmed'
            return self._state(), []
        # In hybrid mode, reject tiny image-space axis jitter on small strum boxes so jitter cannot burst.
        if (use_relative and image_point is not None and len(anchor) > 4 and anchor[4] is not None and
                float(np.linalg.norm(image_point - anchor[4])) < .025):
            return self._try_relative_event(frame, now, rel_speed, rel_rearmed, coordinate, board_point, image_point)
        speed = abs(coordinate - anchor[1]) / (now - anchor[2])
        if speed < c.min_speed_uv_s or now - self.last_event_time < c.cooldown_s - 1e-9:
            if speed < c.min_speed_uv_s and use_relative and rel_speed is not None:
                return self._try_relative_event(frame, now, rel_speed, rel_rearmed, coordinate, board_point, image_point)
            self.strum_reason = 'strum_too_slow' if speed < c.min_speed_uv_s else 'strum_cooldown'
            return self._state('slow_crossing_or_cooldown', speed), []
        velocity = int(np.clip(round(c.min_velocity + (127-c.min_velocity) * (speed - c.min_speed_uv_s) /
                                     (c.full_velocity_speed - c.min_speed_uv_s)), 1, 127))
        if use_relative and self.rel_smoothed is not None:
            self.rel_state = 'down'
            self.rel_peak = self.rel_smoothed
        event = self._emit_strum(frame, now, key, 'down' if side == 'below' else 'up', velocity,
                                 crossing.time if crossing is not None else None)
        return self._state(speed=speed), [event]
