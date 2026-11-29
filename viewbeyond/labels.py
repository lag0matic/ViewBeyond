"""Auditable label proposals and exact-frame review application."""
from __future__ import annotations
import math

NAMES = ["left_yaw_deg","left_pitch_deg","right_yaw_deg","right_pitch_deg",
         "left_openness","right_openness","left_pupil","right_pupil","brow_raise_wide","brow_lower"]


def unit_value(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be null or a finite number in [0,1]")
    return float(value)


def make_labels(row, session, meta, config, observation=None, excluded_eyes=()):
    values=[None]*10; sources=[""]*10; weights=[0.]*10
    reviewed=[None]*10; reviewed_sources=[""]*10; reviewed_weights=[0.]*10
    active=bool(row.get("active") and row.get("stimulus_age_seconds",1) <= config["maximum_stimulus_age_seconds"])
    weights_cfg=config["proposal_weights"]
    protocol_segments=meta["protocol"]["segments"]
    segment_id=row.get("segment_id")
    segment=(protocol_segments[segment_id] if isinstance(segment_id,int) and 0<=segment_id<len(protocol_segments) else {})
    local=row.get("segment_elapsed",0)
    duration=segment.get("duration",0)
    gaze_ok=(session.get("gaze_allowed",False) and active and row.get("routine")=="gaze"
             and row.get("fixation_eligible") and local >= config["fixation_start_margin_seconds"]
             and local <= duration-config["fixation_end_margin_seconds"])
    def proposal(index,value,source,weight):
        if value is not None:
            values[index]=float(value);sources[index]=source;weights[index]=weight
    targets=row.get("per_eye_target") or [None,None]
    if gaze_ok:
        for eye in range(2):
            if len(targets)>eye and targets[eye]:
                proposal(eye*2,targets[eye]["yaw_deg"],"prompted_target_fixation_unverified",weights_cfg["gaze"])
                proposal(eye*2+1,targets[eye]["pitch_deg"],"prompted_target_fixation_unverified",weights_cfg["gaze"])
    if active and row.get("routine")=="lids":
        pose,intensity=row.get("pose"),row.get("intensity")
        if pose=="neutral":
            for i in (4,5):proposal(i,1,"weak_relax_prompt",weights_cfg["openness"])
        elif intensity is not None:
            if pose=="close_both":
                for i in (4,5):proposal(i,1-intensity,"weak_closure_ramp",weights_cfg["openness"])
            elif pose=="close_left":
                proposal(4,1-intensity,"weak_left_closure_ramp",weights_cfg["openness"])
            elif pose=="close_right":
                proposal(5,1-intensity,"weak_right_closure_ramp",weights_cfg["openness"])
            elif pose=="half_close":
                for i in (4,5):proposal(i,1-.5*intensity,"weak_half_closure_prompt",weights_cfg["openness"])
    calibration_only=(row.get("routine")=="pupil" and row.get("kind")=="fixation"
                      and abs(row.get("yaw_deg",999))<1)
    if active and row.get("routine")=="pupil":
        for offset,eye in enumerate(("left","right")):
            d=row[eye]
            if d.get("valid") and eye not in excluded_eyes and d.get("relative_dilation") is not None:
                proposal(6+offset,unit_value(d["relative_dilation"],eye+"_pupil"),
                         "session_calibrated_image_pseudo_label_unreviewed",weights_cfg["pupil"])
    if active and row.get("routine")=="brows":
        pose,intensity=row.get("pose"),row.get("intensity")
        if pose=="neutral":
            brow=[0.,0.]
        elif pose in ("raise","wide") and intensity is not None:
            brow=[intensity,0.]
        elif pose=="lower" and intensity is not None:
            brow=[0.,intensity]
        elif pose=="squint":
            brow=[0.,0.]  # Explicitly weak: coactivation must be reviewed.
        else:brow=[None,None]
        for i,value in enumerate(brow):
            proposal(8+i,value,"weak_prompt_requires_brow_squint_review",weights_cfg["brow"])
    if observation:
        confidence=observation.get("confidence",{})
        if not set(confidence).issubset(NAMES):
            raise ValueError("Unknown confidence output name")
        def approve(i,value,source,default):
            value=float(value)
            weight=unit_value(confidence.get(NAMES[i],default),NAMES[i]+" confidence")
            if weight is None:
                raise ValueError("Annotation confidence must be a finite number")
            reviewed[i]=value;reviewed_sources[i]=source;reviewed_weights[i]=weight
        for offset,eye in enumerate(("left","right")):
            val=unit_value(observation.get("openness",{}).get(eye),eye+"_openness")
            if val is not None:approve(4+offset,val,"visual_openness_anchor",.6)
            if observation.get("gaze_reviewed",{}).get(eye) is True:
                if values[2*offset] is None:
                    raise ValueError("Gaze review cannot override a withheld/transition/missing target")
                for i in (2*offset,2*offset+1):
                    approve(i,values[i],"visually_checked_prompted_target",.6)
            if observation.get("pupil_boundary_reviewed",{}).get(eye) is True and eye not in excluded_eyes:
                if values[6+offset] is None:
                    raise ValueError("Pupil boundary review requires a calibrated pupil-routine candidate")
                approve(6+offset,values[6+offset],"visually_reviewed_image_pseudo_label",.8)
        for i,name in ((8,"brow_raise_wide"),(9,"brow_lower")):
            val=unit_value(observation.get(name),name)
            if val is not None:approve(i,val,"visual_coarse_brow_annotation",.4)
    # Explicit exclusions always win over boundary approval or future source changes.
    for eye in excluded_eyes:
        i=6+(eye=="right")
        values[i]=reviewed[i]=None;weights[i]=reviewed_weights[i]=0.
        sources[i]=reviewed_sources[i]="manual_pupil_exclusion"
    reviewed_mask=[v is not None and w>0 for v,w in zip(reviewed,reviewed_weights)]
    evaluation_mask=reviewed_mask.copy()
    if calibration_only:
        evaluation_mask[6]=evaluation_mask[7]=False
    return {"proposal_labels":values,"proposal_mask":[v is not None for v in values],
            "proposal_weights":weights,"proposal_sources":sources,
            "reviewed_labels":reviewed,"reviewed_mask":reviewed_mask,
            "reviewed_weights":reviewed_weights,"reviewed_sources":reviewed_sources,
            "evaluation_mask":evaluation_mask,"pupil_calibration_only":calibration_only}

