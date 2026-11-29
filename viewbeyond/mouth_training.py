"""Capture contract and worker for the eight-pose personal mouth model."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from .common import ROOT


POSES = (
    ('smile', 'Smile', 'Make a comfortable smile with your lips together.'),
    ('frown', 'Frown', 'Pull both mouth corners down gently.'),
    ('pucker', 'Pucker', 'Bring your lips together and push them forward.'),
    ('pucker_left', 'Pucker left', 'Pucker, then move your lips left with your jaw still.'),
    ('pucker_right', 'Pucker right', 'Pucker, then move your lips right with your jaw still.'),
    ('jaw_open', 'Open', 'Open partway and keep your tongue inside your mouth.'),
    ('wide_mouth_tongue_in', 'Fully open', 'Open as wide as is comfortable. Keep your tongue inside.'),
    ('tongue_out_open', 'Tongue out', 'Open comfortably and stick your tongue straight out.'),
)
PREPARE_SECONDS = 6
RECORD_SECONDS = 8
HOLD_CUE = 'Hold that pose.'
DONE_CUE = 'Capture complete. Relax your face.'
MIN_FRAMES = 45
TRAINER_PATH = ROOT/'third_party/baballonia_face/finetune_personal_face_model.py'


def selected_samples(session):
    expected = {key for key, _, _ in POSES}
    rows = []
    with (session/'samples.jsonl').open(encoding='utf-8-sig') as manifest:
        for line in manifest:
            if not line.strip():
                continue
            row = json.loads(line)
            if row['Prompt'] in expected:
                frame = (session/row['Frame']).resolve()
                if not frame.is_relative_to(session) or not frame.is_file():
                    raise ValueError(f'Missing or invalid frame in the {row["Prompt"]} pose.')
                rows.append((row['Prompt'], frame))
    counts = {key: 0 for key in expected}
    for key, _ in rows:
        counts[key] += 1
    missing = [f'{label} ({counts[key]}/{MIN_FRAMES})'
               for key, label, _ in POSES if counts[key] < MIN_FRAMES]
    if missing:
        raise ValueError('Capture needs more frames for ' + ', '.join(missing) + '.')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=400)
    args = parser.parse_args()
    samples = selected_samples(args.session.resolve())
    spec = importlib.util.spec_from_file_location('baballonia_face_trainer', TRAINER_PATH)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.TARGETS['jaw_open'] = {'/jawOpen': .65, '/tongueOut': 0.}
    trainer.TARGETS['wide_mouth_tongue_in']['/jawOpen'] = .95
    trainer.TARGETS['pucker'].update({'/mouthLeft': 0., '/mouthRight': 0.})
    trainer.TARGETS['pucker_left']['/mouthRight'] = 0.
    trainer.TARGETS['pucker_right']['/mouthLeft'] = 0.
    print(f'Capture verified. Reading {len(samples)} frames for training.', flush=True)
    feature_model, feature_name = trainer.make_feature_model(args.base_model)
    try:
        features, predictions = trainer.extract_features(feature_model, feature_name, samples)
        model, classifier = trainer.train(features, predictions, samples, args.base_model, args.epochs, .00015)
        trainer.write_model(model, classifier, args.output)
    finally:
        feature_model.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
