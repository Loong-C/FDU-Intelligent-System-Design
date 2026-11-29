import unittest
from instrument_logic import InstrumentLogic
from tests.helpers import packet


class ThumbStrumTests(unittest.TestCase):
    def run_motion(self, moving_node):
        now = [0.]
        logic = InstrumentLogic(clock=lambda: now[0])
        events = []
        for t, y in ((0., .3), (.11, .3), (.21, .7)):
            now[0] = t
            p = packet(t, right=(.78, .3))
            right = p['hands'][1]
            right['landmarks_instrument_uv'][moving_node] = [.78, y]
            state, emitted = logic.process(p)
            events.extend(emitted)
        return state, events

    def test_thumb_crossing_triggers_with_stationary_index(self):
        state, events = self.run_motion(4)
        self.assertEqual(state['strum_point_uv'], [.78, .7])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['direction'], 'down')
        self.assertEqual(events[0]['chord'], 'C')

    def test_index_crossing_does_not_trigger_with_stationary_thumb(self):
        state, events = self.run_motion(8)
        self.assertEqual(state['strum_point_uv'], [.78, .3])
        self.assertEqual(events, [])
