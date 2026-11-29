"""Task-specific candidates. Prompts and geometry never become verified labels."""


def add_quality(row, gaze_review_reason=None):
    active = bool(row.get("active"))
    targets = row.get("per_eye_target") or [None, None]
    row["quality"] = {
        "gaze_target_available": {s: bool(active and len(targets) > i and targets[i] is not None)
                                  for i, s in enumerate(("left", "right"))},
        "fixation_timing_candidate": bool(active and row.get("fixation_eligible")),
        "openness_values": {"left": None, "right": None},
        "openness_status": "unlabeled_requires_visual_annotation",
        "prompt_is_ground_truth": False,
        "gaze_training_approved": False,
        "gaze_label_status": gaze_review_reason or "target_only_fixation_unverified",
    }
    for eye in ("left", "right"):
        detection = row[eye]
        candidate = bool(active and row.get("routine") == "pupil" and detection.get("valid"))
        if not active:
            reason = "inactive_or_stale_stimulus"
        elif row.get("routine") != "pupil":
            reason = "outside_pupil_routine"
        elif not detection.get("valid"):
            reason = detection.get("reason", "geometry_rejected")
        else:
            reason = "visual_review_required"
        detection["pupil_label_candidate"] = candidate
        detection["pupil_label_status"] = reason
        detection["training_approved"] = False
    return row

