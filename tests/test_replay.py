import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cv2 as cv
import numpy as np
from motionmuse.vision.aruco_tracking import ArucoBoardTracker
from motionmuse.instrument.board_calibration import region_preset
from motionmuse.instrument.instrument_geometry import InstrumentLayout
from motionmuse.instrument.instrument_logic import InstrumentLogic, InteractionConfig
from motionmuse.pipeline import PerceptionPipeline
from motionmuse.recording import Recorder
from motionmuse.replay import replay_recording, json_lines, analyze_packets
from motionmuse.synthetic_input import SyntheticHandTracker, board_image
from tests.helpers import packet


def remove_new_interaction_settings(settings):
    for key in ('min_velocity', 'adaptive_grace', 'selection_latch', 'selection_reacquire_s',
                'strum_motion_space', 'max_jump_image_diag', 'max_speed_image_diag_s', 'max_board_shift_image_diag'):
        del settings['interaction'][key]


class RecordingReplayTests(unittest.TestCase):
    def replay_downstroke(self, config, *, legacy=False, miss_right=False, miss_left=False):
        tracker = SyntheticHandTracker()
        track = tracker.process

        def scripted_hands(raw, timestamp):
            display, packet = track(raw, timestamp)
            if miss_right and packet['frame_id'] == 6:
                packet['hands'] = [h for h in packet['hands'] if h['handedness'] != 'Right']
            if miss_left and packet['frame_id'] >= 4:
                packet['hands'] = [h for h in packet['hands'] if h['handedness'] != 'Left']
            return display, packet

        now = [1.]
        logic = InstrumentLogic(config=config, clock=lambda: now[0])
        pipeline = PerceptionPipeline(hands=tracker, logic=logic)
        raw = board_image()
        original = []
        with tempfile.TemporaryDirectory() as root:
            recorder = Recorder(root, raw_frames=True)
            try:
                with patch.object(tracker, 'process', side_effect=scripted_hands):
                    for i in range(8):
                        now[0] = 1 + i*.125
                        _, packet = pipeline.process(raw, 1000 + i*.085, now[0])
                        original.extend(packet['events'])
                        settings = pipeline.configuration()
                        if legacy:
                            remove_new_interaction_settings(settings)
                        self.assertTrue(recorder.submit(packet, raw, settings))
            finally:
                recorder.close()
            self.assertIsNone(recorder.error)
            output = Path(root)/'replay.jsonl'
            report = replay_recording(recorder.folder, output)
            self.assertEqual(report['audio']['played_events'], 1)
            replayed = [event for p in json_lines(output) for event in p['events']]
        self.assertEqual(replayed, original)
        self.assertEqual([event['direction'] for event in replayed], ['down'])
        return replayed[0]

    def test_old_recording_keeps_velocity_mapping_without_a_floor_setting(self):
        event = self.replay_downstroke(InteractionConfig(min_velocity=1, full_velocity_speed=12.),
                                       legacy=True)
        self.assertLess(event['velocity'], InteractionConfig().min_velocity)

    def test_recorded_legacy_trajectory_rules_and_explicit_preset_override(self):
        selection = np.array([[0., 0.], [.2, 0.], [.2, .2], [0., .2]])
        preset = region_preset('narrow', selection, selection + [.4, 0.])
        settings = PerceptionPipeline(hands=SyntheticHandTracker(), layout=InstrumentLayout(preset=preset)).configuration()
        remove_new_interaction_settings(settings)
        # Three sweeps: too fast in region units, started outside the zone,
        # and started before the left-hand dwell completed.
        samples = [(0., .15), (.11, .15), (.13, .85),
                   (1., -.4), (1.11, -.4), (1.23, .8),
                   (2., .2), (2.08, .24), (2.15, .8)]
        raw = board_image()

        def camera_point(u, v):
            return ((89.5 + 460*u)/640, (89.5 + 300*v)/480)

        with tempfile.TemporaryDirectory() as root:
            recorder = Recorder(root, raw_frames=True)
            try:
                for i, (t, y) in enumerate(samples, 1):
                    p = packet(1.+t, frame_id=i, left=camera_point(.014, .1), right=camera_point(.5, .2*y))
                    self.assertTrue(recorder.submit(p, raw, settings))
            finally:
                recorder.close()
            self.assertIsNone(recorder.error)
            for name, override, expected in [('historical', None, []), ('override', preset, [3, 6, 9])]:
                with self.subTest(name=name):
                    output = Path(root) / (name+'.jsonl')
                    replay_recording(recorder.folder, output, preset_override=override)
                    actual = [p['frame_id'] for p in json_lines(output) if p['events']]
                    self.assertEqual(actual, expected)

    def test_recorded_adaptive_grace_bridges_one_low_fps_dropout_on_replay(self):
        config = InteractionConfig(adaptive_grace=True, downstroke_only=True, strum_gap_s=.15,
                                   selection_grace_s=.18, min_velocity=57, full_velocity_speed=12.)
        event = self.replay_downstroke(config, miss_right=True)
        self.assertEqual(event['source_frame_id'], 7)
        self.assertGreaterEqual(event['velocity'], config.min_velocity)

    def test_replay_preserves_latched_note_through_long_left_dropout(self):
        config = InteractionConfig(downstroke_only=True, adaptive_grace=True, selection_latch=True,
                                   selection_grace_s=.18, selection_reacquire_s=.5)
        self.replay_downstroke(config, miss_left=True)

    def test_lossless_alignment_replay_states_clock_and_mock_audio(self):
        with tempfile.TemporaryDirectory() as root:
            now = [100000.]
            pipeline = PerceptionPipeline(hands=SyntheticHandTracker(), logic=InstrumentLogic(clock=lambda: now[0]))
            recorder = Recorder(root, capacity=16, raw_frames=True)
            expected = []
            # Time is historical for the current process, but valid against controlled clocks.
            for i in range(18):
                now[0] = 100000+i*.08
                raw = board_image()
                if i in (8, 9):
                    raw[45:435, 45:595] = 255
                if i in (10, 11, 12, 13, 14):
                    raw[:] = 255
                _, p = pipeline.process(raw, 1000+i*.08, now[0])
                self.assertTrue(recorder.submit(p, raw, pipeline.configuration()))
                expected.append(p['instrument']['status'])
            recorder.close()
            self.assertIsNone(recorder.error)
            manifest = json.loads((recorder.folder/'manifest.json').read_text())
            self.assertTrue(manifest['complete'])
            output = Path(root)/'replay.jsonl'
            with patch('motionmuse.audio.audio_engine.SoundDeviceBackend.start', side_effect=AssertionError('Real sound forbidden')):
                report = replay_recording(recorder.folder, output)
            replayed = list(json_lines(output))
            self.assertEqual([p['instrument']['status'] for p in replayed], expected)
            self.assertEqual([p['frame_id'] for p in replayed], list(range(1, 19)))
            self.assertEqual(replayed[0]['timestamp_monotonic_s'], 1.)
            self.assertTrue(all(p['interaction']['reason'] != 'stale_or_out_of_order_frame' for p in replayed))
            self.assertEqual(report['audio']['status'], 'mock')
            self.assertGreater(report['generated_events'], 0)
            summary = analyze_packets(replayed)
            self.assertTrue(summary['recovery_durations_s'])
            self.assertIn('held', summary['state_counts'])
            with self.assertRaises(FileExistsError):
                replay_recording(recorder.folder, output)
            index = list(json_lines(recorder.folder/'frames.jsonl'))
            index[0]['frame_id'] = 99
            (recorder.folder/'frames.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in index))
            with self.assertRaisesRegex(ValueError, 'not aligned'):
                replay_recording(recorder.folder, Path(root)/'bad.jsonl')

    def test_recording_started_while_held_preserves_pose_age(self):
        with tempfile.TemporaryDirectory() as root:
            pipeline = PerceptionPipeline(hands=SyntheticHandTracker())
            raw = board_image()
            pipeline.process(raw, 1000., 100000.)
            raw[:] = 255
            _, p = pipeline.process(raw, 1000.1, 100000.1)
            recorder = Recorder(root, raw_frames=True)
            recorder.submit(p, raw, pipeline.configuration())
            recorder.close()
            output = Path(root)/'held.jsonl'
            replay_recording(recorder.folder, output)
            result = list(json_lines(output))[0]
            self.assertEqual(result['instrument']['status'], 'held')
            self.assertAlmostEqual(result['instrument']['homography_age_s'], .1)

    def test_mutable_frames_are_copied_and_default_is_data_only(self):
        with tempfile.TemporaryDirectory() as root:
            raw = board_image()
            original = raw.copy()
            p = packet(1)
            recorder = Recorder(root, raw_frames=True)
            self.assertTrue(recorder.submit(p, raw))
            raw[:] = 0
            p['frame_id'] = 9999
            recorder.close()
            index = list(json_lines(recorder.folder/'frames.jsonl'))[0]
            saved = cv.imdecode(np.fromfile(recorder.folder/index['path'], np.uint8), cv.IMREAD_COLOR)
            np.testing.assert_array_equal(saved, original)
            self.assertEqual(index['frame_id'], 1001)
            plain = Recorder(root)
            plain.submit(packet(1))
            plain.close()
            self.assertFalse((plain.folder/'frames').exists())

    def test_encoding_failure_and_queue_overflow_are_not_complete(self):
        with tempfile.TemporaryDirectory() as root:
            with patch('motionmuse.recording.cv.imencode', return_value=(False, None)):
                recorder = Recorder(root, raw_frames=True)
                recorder.submit(packet(1), board_image())
                recorder.close()
            manifest = json.loads((recorder.folder/'manifest.json').read_text())
            self.assertFalse(manifest['complete'])
            self.assertIn('encoding', manifest['error'])
            self.assertEqual(list(json_lines(recorder.folder/'frames.jsonl'))[0]['status'], 'failed')
            with patch('motionmuse.recording.threading.Thread.start'):
                full = Recorder(root, capacity=1, raw_frames=True)
            self.assertTrue(full.submit(packet(1), board_image()))
            self.assertFalse(full.submit(packet(2), board_image()))
            full._run()  # Deterministic drain after deliberately preventing the worker start.
            manifest = json.loads((full.folder/'manifest.json').read_text())
            self.assertFalse(manifest['complete'])
            self.assertEqual(manifest['dropped_frames'], [{'frame_id': 2001, 'reason': 'queue_full'}])

    def test_optional_real_hand_inference_on_replay(self):
        with tempfile.TemporaryDirectory() as root:
            pipeline = PerceptionPipeline(hands=SyntheticHandTracker())
            raw = board_image()
            _, p = pipeline.process(raw, 1000., 100000.)
            recorder = Recorder(root, raw_frames=True)
            recorder.submit(p, raw, pipeline.configuration())
            recorder.close()
            output = Path(root)/'onnx.jsonl'
            report = replay_recording(recorder.folder, output, rerun_hands=True)
            replayed = list(json_lines(output))[0]
            self.assertEqual(replayed['hands'], [])  # Printed markers are not hands.
            self.assertEqual(replayed['replay_hands'], 'rerun_onnx')
            self.assertEqual(report['audio']['status'], 'mock')

    def test_service_can_restart_after_a_recording_failure(self):
        from app import Service, build_parser
        with tempfile.TemporaryDirectory() as root, patch('app.ROOT', Path(root)):
            service = Service(build_parser().parse_args(['--demo']))
            service.set_recording(True)
            old = service.recording
            old.error = 'simulated failure'
            old.stop.set()
            service.set_recording(True, raw_frames=True)
            self.assertIsNot(service.recording, old)
            self.assertTrue(service.recording.raw_frames)
            self.assertTrue(service.latest()['recording'])
            service.set_recording(False)
            self.assertFalse(json.loads((old.folder/'manifest.json').read_text())['complete'])
