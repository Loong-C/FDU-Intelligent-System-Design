"""Bounded per-frame evidence for live performance and deterministic replay."""
from collections import Counter, deque


class InteractionDiagnostics:
    def __init__(self):
        self.reason_frames = Counter()
        self.generated_events = 0
        self.recent_results = deque(maxlen=12)
        self.last_reason = None

    def update(self, packet):
        state = packet['interaction']
        reason = state.get('strum_reason') or state.get('reason') or 'strum_waiting_start_side'
        self.reason_frames[reason] += 1
        self.generated_events += len(packet['events'])
        quiet = ('strum_waiting_start_side', 'strum_waiting_crossing', 'strum_upstroke_rearmed')
        if reason not in quiet and (reason != self.last_reason or packet['events']):
            self.recent_results.append(dict(
                frame_id=packet['frame_id'], timestamp_monotonic_s=packet['timestamp_monotonic_s'],
                reason=reason, selection_reason=state.get('selection_reason'),
                board_reason=packet['instrument'].get('reason'),
                event_id=packet['events'][-1]['event_id'] if packet['events'] else None,
                hand_tracking={h['handedness']: h.get('tracking_method', 'model') for h in packet['hands']}))
        self.last_reason = reason
        return dict(generated_events=self.generated_events, reason_frames=dict(self.reason_frames),
                    recent_results=list(self.recent_results),
                    frame_interval_s=state.get('frame_interval_s'),
                    effective_selection_grace_s=state.get('effective_selection_grace_s'),
                    effective_strum_gap_s=state.get('effective_strum_gap_s'))
