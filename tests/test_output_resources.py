import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from viewbeyond.mouth_training_job import MouthTrainingJob
from viewbeyond.osc_output import OscOutput


class OutputResourcesTests(unittest.TestCase):
    def test_stop_during_bridge_startup_closes_pipes_without_reporting_error(self):
        output = OscOutput({}, None, None)
        bridge = Mock(stdin=io.StringIO(), stdout=io.StringIO())
        bridge.poll.side_effect = [None, 0]

        def spawn(*args, **kwargs):
            output.stop_event.set()
            return bridge

        with patch.object(Path, 'is_file', return_value=True), patch(
            'viewbeyond.osc_output.subprocess.Popen', side_effect=spawn
        ), patch(
            'viewbeyond.osc_output.socket.socket'
        ) as make_socket:
            output.run()
        make_socket.assert_not_called()
        self.assertTrue(bridge.stdin.closed)
        self.assertTrue(bridge.stdout.closed)
        self.assertIsNone(output.process)
        self.assertFalse(output.reader.is_alive())
        self.assertIsNone(output.error)
        self.assertEqual(output.state, 'Stopped')

    def test_trainer_cancel_keeps_ownership_after_termination_timeout(self):
        job = MouthTrainingJob(None, None, None, Mock(), None)
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = subprocess.TimeoutExpired('trainer', 2)
        job.process = process
        with self.assertRaises(subprocess.TimeoutExpired):
            job.cancel()
        process.kill.assert_called_once()
        self.assertEqual(process.wait.call_count, 2)
        process.wait.assert_called_with(timeout=2)
        self.assertIs(job.process, process)

    def test_progress_reads_the_latest_line(self):
        job = MouthTrainingJob(None, None, None, Mock(), None)
        with tempfile.TemporaryDirectory() as directory:
            job.log = Path(directory) / 'training.log'
            job.log.write_text('a' * 10000 + '\nTraining complete.\n', encoding='utf-8')
            self.assertEqual(job.last_log_line(), 'Training complete.')

    def test_trainer_temp_model_is_removed_after_worker_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            capture=Path(directory)
            (capture/'samples.jsonl').touch()
            job=MouthTrainingJob(capture, lambda:capture/'stock.onnx', Mock(), Mock(), None)
            process=Mock()
            process.poll.return_value=0

            def spawn(*args, env, **kwargs):
                self.assertEqual(env['TEMP'], env['TMPDIR'])
                (Path(env['TEMP'])/'feature.onnx').touch()
                return process

            with patch.object(job, 'check_trainer', return_value=capture/'stock.onnx'), patch(
                'viewbeyond.mouth_training_job.subprocess.Popen', side_effect=spawn
            ):
                # The profile folder normally lives below the capture parent.
                job.profile_folder=capture/'profile'
                job.train(capture)
            workspace=Path(job.training_workspace.name)
            self.assertTrue((workspace/'feature.onnx').exists())
            job.tick(None)
            self.assertFalse(workspace.exists())
            job.install_model.assert_called_once_with(job.candidate)

    def test_trainer_temp_directory_is_removed_after_failed_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            capture=Path(directory)
            (capture/'samples.jsonl').touch()
            job=MouthTrainingJob(capture/'profile', None, Mock(), Mock(), None)
            workspace=None

            def fail(*args, env, **kwargs):
                nonlocal workspace
                workspace=Path(env['TEMP'])
                raise OSError('Could not launch')

            with patch.object(job, 'check_trainer', return_value=capture/'stock.onnx'), patch(
                'viewbeyond.mouth_training_job.subprocess.Popen', side_effect=fail
            ):
                with self.assertRaises(OSError):
                    job.train(capture)
            self.assertIsNotNone(workspace)
            self.assertFalse(workspace.exists())
            self.assertFalse(job.busy)
