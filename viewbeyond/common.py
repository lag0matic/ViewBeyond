from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    path = Path(path)
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def config_hash(path):
    path = Path(path)
    # Frozen modules report a virtual .pyc path. Model provenance hashes the shipped source.
    if getattr(sys, 'frozen', False) and path.suffix == '.pyc' and not path.exists():
        path = path.with_suffix('.py')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transform34(matrix):
    result = np.eye(4, dtype=float)
    result[:3] = np.asarray(matrix, dtype=float)
    return result


def target_vector(yaw_deg, pitch_deg, distance):
    # OpenVR: +x right, +y up, -z forward.
    return np.array([np.tan(np.radians(yaw_deg)) * distance,
                     np.tan(np.radians(pitch_deg)) * distance, -distance, 1.0])


def eye_target(head_world, eye_to_head, target_world):
    point = np.linalg.inv(head_world @ eye_to_head) @ target_world
    if point[2] >= -0.01:
        return point, None
    return point, {"yaw_deg": float(np.degrees(np.arctan2(point[0], -point[2]))),
                   "pitch_deg": float(np.degrees(np.arctan2(point[1], -point[2])))}


def project(point, projection, width, height):
    clip = projection @ point
    if clip[3] <= 0:
        return None
    ndc = clip[:2] / clip[3]
    if not np.all(np.isfinite(ndc)):
        return None
    return [float((ndc[0] + 1) * width / 2), float((1 - ndc[1]) * height / 2)]

