"""Image-only threshold/ellipse detector, implemented for ViewBeyond.

No model openness gate; each eye is measured independently. A valid result is a
geometric hypothesis, not ground truth. Occlusion or a dark non-pupil structure
can still fool this method; inspect overlays before accepting pseudo-labels.
"""
from __future__ import annotations

import cv2
import numpy as np


def detect(gray, config):
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected a uint8 grayscale eye image")
    h, w = gray.shape
    if min(h, w) < 64:
        return {"valid": False, "reason": "image_too_small"}
    work = cv2.GaussianBlur(gray, (config["blur_kernel"],) * 2, config["blur_sigma"])
    x0, y0, x1, y1 = config["roi_fraction"]
    x0, y0, x1, y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
    roi = work[y0:y1, x0:x1]
    levels = set(config["thresholds"])
    levels.update(int(v) for v in np.quantile(roi, config["quantiles"]))
    low, high = (v * min(h, w) for v in config["diameter_range_fraction"])
    count = config["boundary_samples"]
    theta = np.arange(count) * 2 * np.pi / count
    candidates = []
    for threshold in sorted(levels):
        mask = np.zeros_like(gray)
        mask[y0:y1, x0:x1] = np.where(roi < threshold, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour) < 12:
                continue
            (cx, cy), (a, b), angle = cv2.fitEllipse(contour)
            major, minor = max(a, b), min(a, b)
            if not low < minor <= major < high or minor / major < config["minimum_axis_ratio"]:
                continue
            fill = cv2.contourArea(contour) / (np.pi * a * b / 4)
            if not config["fill_range"][0] <= fill <= config["fill_range"][1]:
                continue
            radians = np.radians(angle)
            # A clipped pupil can fit a smaller ellipse. Check the actual contour,
            # including a lid's straight chord, against the fitted boundary.
            points = contour[:, 0, :].astype(float) - [cx, cy]
            ux = points[:, 0] * np.cos(radians) + points[:, 1] * np.sin(radians)
            uy = -points[:, 0] * np.sin(radians) + points[:, 1] * np.cos(radians)
            radial = np.sqrt((ux / (a / 2)) ** 2 + (uy / (b / 2)) ** 2)
            radial_error = float(np.quantile(np.abs(radial - 1), 0.9))
            if radial_error > config["maximum_ellipse_radial_p90_error"]:
                continue
            dx, dy = a / 2 * np.cos(theta), b / 2 * np.sin(theta)
            rx = dx * np.cos(radians) - dy * np.sin(radians)
            ry = dx * np.sin(radians) + dy * np.cos(radians)
            def ring(radius):
                px, py = cx + rx * radius, cy + ry * radius
                # Reject truncated boundaries rather than sampling artificial black padding.
                if np.any(px < 1) or np.any(px >= w - 2) or np.any(py < 1) or np.any(py >= h - 2):
                    return None
                return cv2.remap(work, px.astype(np.float32).reshape(1, -1),
                                 py.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR).ravel().astype(float)
            inside = ring(config["inside_radius"])
            outside = ring(config["outside_radius"])
            if inside is None or outside is None:
                continue
            contrasts = outside - inside
            supported = contrasts > config["minimum_contrast"]
            support = float(supported.mean())
            quadrants = [float(q.mean()) for q in np.array_split(supported, 4)]
            if support < config["minimum_boundary_support"] or min(quadrants) < config["minimum_quadrant_support"]:
                continue
            if float((inside > config["bright_pixel_threshold"]).mean()) > config["maximum_bright_interior_fraction"]:
                continue
            score = float(np.median(contrasts) * support * min(fill, 1))
            if score < config["minimum_score"]:
                continue
            candidates.append({"valid": True, "reason": "supported_boundary",
                               "center": [float(cx), float(cy)], "axes": [float(a), float(b)],
                               "angle_deg": float(angle), "major_px": float(major),
                               "minor_px": float(minor), "score": score,
                               "boundary_support": support, "threshold": int(threshold)})
    if not candidates:
        return {"valid": False, "reason": "no_supported_boundary"}
    best = max(candidates, key=lambda c: c["score"])
    for other in candidates:
        if np.linalg.norm(np.array(other["center"]) - best["center"]) > config["ambiguity_distance_fraction"] * w:
            if other["score"] >= config["ambiguity_score_ratio"] * best["score"]:
                return {"valid": False, "reason": "ambiguous_candidates",
                        "candidate_count": len(candidates)}
    return best

