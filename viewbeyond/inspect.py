"""Create a local frame/timeline viewer with independent pupil measurements."""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .common import ROOT, config_hash, json_write, load_config, utc_stamp
from .pupil import detect
from .quality import add_quality


def json_lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def input_records(folder, stride):
    meta_path = folder / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        records = json_lines(folder / "frames.jsonl")[::stride]
        stimuli = json_lines(folder / "stimulus.jsonl")
        return meta, records, stimuli
    # Probe recordings saved only a few PNGs. Recover exact saved-frame host timestamps by decoded hash.
    frame_log = folder / "frames.jsonl"
    if not frame_log.exists():
        raise ValueError("Expected a session or camera-probe folder")
    log = json_lines(frame_log)
    times = {row["sha256"]: round(row["arrival_perf_seconds"] * 1e9) for row in log}
    records = []
    for image_file in sorted(folder.glob("sample_*.png")):
        image = cv2.imread(str(image_file))
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest not in times:
            raise ValueError(f"Saved probe image has no matching frame timestamp: {image_file}")
        records.append({"frame_id": len(records), "arrival_perf_ns": times[digest], "file": image_file.name})
    return {"synthetic": False, "status": "probe", "labels_warning": "No stimulus labels in camera probe"}, records, []


def summarize(rows, config):
    summaries = {}
    for side in ("left", "right"):
        valid = [r for r in rows if r[side]["valid"]]
        bright, dark = [], []
        pupil_rows = [r for r in valid if r.get("routine") == "pupil" and r.get("active")
                      and abs(r.get("yaw_deg", 999)) < 1 and r.get("kind") == "fixation"
                      and r.get("segment_elapsed", 0) >= config["normalization_settle_seconds"]]
        if pupil_rows:
            low, high = min(r["gray"] for r in pupil_rows), max(r["gray"] for r in pupil_rows)
            if low != high:
                dark = [r[side]["major_px"] for r in pupil_rows if r["gray"] == low]
                bright = [r[side]["major_px"] for r in pupil_rows if r["gray"] == high]
        minimum = config["normalization_minimum_samples"]
        reference = None
        if len(bright) >= minimum and len(dark) >= minimum:
            b, d = float(np.median(bright)), float(np.median(dark))
            if d > b * config["normalization_minimum_response_ratio"]:
                reference = {"bright_px": b, "dim_px": d, "source": "this-session central pupil steps"}
        for row in rows:
            reading = row[side]
            reading["relative_dilation"] = (float(np.clip((reading["major_px"] - reference["bright_px"]) /
                                            (reference["dim_px"] - reference["bright_px"]), 0, 1))
                                            if reference and reading["valid"] else None)
        # Diagnostic correlation at explicitly reported lags. No claim of physical luminance calibration.
        responses = []
        central = [r for r in rows if r.get("routine") == "pupil" and abs(r.get("yaw_deg", 999)) < 1
                   and r.get("active")]
        if len(central) >= minimum:
            ts = np.array([r["t"] for r in central])
            levels = np.array([r["gray"] for r in central])
            for lag in np.arange(0, 3.01, 0.25):
                pupil_values, stimulus_values = [], []
                for row in central:
                    if not row[side]["valid"]:
                        continue
                    idx = int(np.searchsorted(ts, row["t"] - lag, side="right")) - 1
                    if idx >= 0:
                        pupil_values.append(row[side]["major_px"])
                        stimulus_values.append(float(levels[idx]))
                if len(pupil_values) >= minimum and np.std(pupil_values) > 1e-6 and np.std(stimulus_values) > 1e-6:
                    responses.append({"lag_seconds": float(lag),
                                      "pearson_r": float(np.corrcoef(pupil_values, stimulus_values)[0, 1]),
                                      "samples": len(pupil_values)})
        summaries[side] = {"valid": len(valid), "total": len(rows), "reference": reference,
                           "reference_status": "available_for_diagnostic_only" if reference else "insufficient_or_inconsistent_response",
                           "brightness_correlations": responses}
    return summaries


def analyze(folder, output, pupil_config, stride=3):
    meta, records, stimuli = input_records(folder, stride)
    feedback_path = folder / "wearer-feedback.json"
    feedback = json.loads(feedback_path.read_text(encoding="utf-8-sig")) if feedback_path.exists() else {}
    gaze_reason = "withheld_reported_double_target" if feedback.get("gaze_label_review_required") else None
    if not records:
        raise ValueError("No recorded image files")
    output.mkdir(parents=True, exist_ok=False)
    stimulus_times = [s["stimulus_perf_ns"] for s in stimuli]
    if stimulus_times != sorted(stimulus_times):
        raise ValueError("Stimulus timestamps are not sorted")
    start_ns = records[0]["arrival_perf_ns"]
    rows = []
    for record in records:
        image_path = (folder / record["file"]).resolve()
        if not image_path.is_relative_to(folder.resolve()):
            raise ValueError("Frame path escapes session")
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot read frame: {image_path}")
        h, w = image.shape
        if w != 2 * h:
            raise ValueError(f"Expected two square eyes side-by-side, received {w}x{h}")
        timestamp = record["arrival_perf_ns"]
        idx = bisect.bisect_right(stimulus_times, timestamp) - 1
        stimulus = stimuli[idx] if idx >= 0 else {}
        active = stimulus.get("active", False)
        # A stale state is invalid; scene stalls must not manufacture valid labels.
        age = (timestamp - stimulus.get("stimulus_perf_ns", timestamp)) / 1e9
        active = bool(active and age <= 0.1)
        try:
            relative_image = Path(os.path.relpath(image_path, output)).as_posix()
        except ValueError:
            relative_image = image_path.as_uri()
        row = dict(frame_id=record["frame_id"], t=(timestamp - start_ns) / 1e9, image=relative_image,
                   width=w, height=h, stimulus_age_seconds=age, active=active,
                   routine=stimulus.get("routine", "unlabeled"), kind=stimulus.get("kind"),
                   segment_id=stimulus.get("segment_id"), segment_elapsed=stimulus.get("segment_elapsed", 0),
                   prompt=stimulus.get("prompt", "Camera diagnostic; no stimulus labels"),
                   pose=stimulus.get("pose"), intensity=stimulus.get("intensity"),
                   gray=stimulus.get("gray"), yaw_deg=stimulus.get("yaw_deg"),
                   pitch_deg=stimulus.get("pitch_deg"),
                   per_eye_target=stimulus.get("per_eye_target"),
                   fixation_eligible=bool(active and stimulus.get("fixation_eligible", False)),
                   left=detect(image[:, :h], pupil_config), right=detect(image[:, h:], pupil_config))
        rows.append(add_quality(row, gaze_reason))
    summary = summarize(rows, pupil_config)
    payload = {"session": folder.name, "synthetic": meta.get("synthetic", False),
               "session_status": meta.get("status"), "summary": summary, "rows": rows,
               "warning": "Raw apparent pixel size. Prompted poses are weak labels. Frame timestamps are host arrival times; display/exposure alignment is uncalibrated."}
    json_write(output / "measurements.json", payload)
    with (output / "measurements.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["frame_id", "t", "routine", "gray", "left_valid", "left_major_px", "left_reason",
                  "right_valid", "right_major_px", "right_reason"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(frame_id=r["frame_id"], t=r["t"], routine=r["routine"], gray=r["gray"],
                                 **{f"{s}_{k}": r[s].get(k) for s in ("left", "right") for k in ("valid", "major_px", "reason")}))
    template = (ROOT / "viewbeyond/inspection.html").read_text(encoding="utf-8")
    # JSON is data, never executable HTML, even when session notes are untrusted.
    embedded = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    (output / "index.html").write_text(template.replace("/*SESSION_DATA*/null", embedded), encoding="utf-8")
    # Contact sheet overlays for a quick review without opening the interactive viewer.
    picks = np.linspace(0, len(rows) - 1, min(12, len(rows)), dtype=int)
    tiles = []
    for index in picks:
        row = rows[int(index)]
        image = cv2.imread(str(folder / records[int(index)]["file"]))
        for eye, offset in (("left", 0), ("right", row["height"])):
            detection = row[eye]
            if detection["valid"]:
                center = (detection["center"][0] + offset, detection["center"][1])
                cv2.ellipse(image, (center, tuple(detection["axes"]), detection["angle_deg"]), (80, 220, 160), 2)
        image = cv2.resize(image, (600, 300))
        image = cv2.copyMakeBorder(image, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(image, f"{row['t']:.2f}s | {row['routine']} | L:{row['left']['valid']} R:{row['right']['valid']}",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .48, (230, 230, 230), 1, cv2.LINE_AA)
        tiles.append(image)
    cv2.imwrite(str(output / "contact_sheet.png"), np.concatenate(tiles, axis=0))
    json_write(output / "analysis.json", {"source": str(folder), "stride": stride,
                                        "rows": len(rows), "summary": summary})
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pupil.yaml")
    parser.add_argument("--stride", type=int, default=3, help="Analyze every Nth saved frame")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be >=1")
    folder = args.session.resolve()
    output = args.output or ROOT / "outputs" / ("inspection-" + folder.name + "-" + utc_stamp())
    start = time.perf_counter()
    result = analyze(folder, output, load_config(args.config), args.stride)
    json_write(output / "provenance.json", {"pupil_config_sha256": config_hash(args.config),
                                           "seconds": time.perf_counter() - start,
                                           "normalization": "diagnostic, this session only; not a training transform"})
    print(json.dumps({"viewer": str(output / "index.html"), "frames": len(result["rows"]),
                      "left_valid": result["summary"]["left"]["valid"],
                      "right_valid": result["summary"]["right"]["valid"]}, indent=2))


if __name__ == "__main__":
    main()

