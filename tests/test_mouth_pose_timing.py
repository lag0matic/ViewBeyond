import json
from collections import Counter
from unittest.mock import Mock, patch

import numpy as np

from viewbeyond.mouth_training import DONE_CUE, MIN_FRAMES, POSES, RECORD_SECONDS, SETTLE_SECONDS
from viewbeyond.mouth_training_job import MouthTrainingJob


def test_one_cue_per_pose_and_only_settled_frames_enter_training(tmp_path):
    durations = {instruction: 2.25 + i / 8 for i, (_, _, instruction) in enumerate(POSES)}
    speak = Mock(side_effect=durations.get)
    job = MouthTrainingJob(tmp_path/'profile', None, None, Mock(), speak)
    job.check_trainer = Mock()
    job.train = Mock()
    frame = np.zeros((8, 8), dtype=np.uint8)
    with patch('viewbeyond.mouth_training_job.time.perf_counter') as clock:
        now = 100.
        clock.return_value = now
        job.start_capture({'timestamp': now})
        for i, (_, _, instruction) in enumerate(POSES):
            before = job.saved
            clock.return_value = now
            job.tick({'timestamp': now, 'preview': frame})
            assert speak.call_args.args == (instruction,)
            assert instruction in job.status.call_args.args[0]
            start = now + durations[instruction] + SETTLE_SECONDS
            clock.return_value = start
            job.tick({'timestamp': start - .02, 'preview': frame})
            assert job.saved == before
            for sample in range(RECORD_SECONDS * 8):
                clock.return_value = start + sample / 8
                job.tick({'timestamp': clock.return_value, 'preview': frame})
            assert speak.call_count == i + 1
            now = start + RECORD_SECONDS + .15  # Next pose starts when the UI can deliver its cue.
        clock.return_value = now
        job.tick(None)
    assert [c.args[0] for c in speak.call_args_list] == [p[2] for p in POSES] + [DONE_CUE]
    counts = Counter(json.loads(line)['Prompt'] for line in (job.session/'samples.jsonl').read_text().splitlines())
    assert counts == {key: RECORD_SECONDS * 8 for key, _, _ in POSES}
    assert min(counts.values()) >= MIN_FRAMES
    job.train.assert_called_once_with(job.session)
