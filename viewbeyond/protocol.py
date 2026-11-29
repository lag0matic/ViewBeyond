"""Deterministic prompts. Pose targets are weak labels, not measured expressions."""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

SUPPORTED_ROUTINES=frozenset({'gaze','pursuit','saccades','vor','lids','quick_lids','lid_disambiguation','brows','social_brows','cross_intent','pupil','freeform','eye_acquisition'})


@dataclass
class Segment:
    routine: str
    prompt: str
    duration: float
    kind: str = "fixation"
    yaw: float = 0
    pitch: float = 0
    gray: int = 48
    end_gray: int | None = None
    pose: str = "neutral"
    intensity: float = 0
    world_locked: bool = False
    speed: float = 1
    speech_prompt: str | None = None
    capture_block: str | None = None
    cue: dict | None = None
    target_distance_m: float | None = None
    end_target_distance_m: float | None = None
    hide_text: bool = False


class Protocol:
    def __init__(self, config, routines=None, time_scale=1.0, acquisition_blocks=None):
        if not math.isfinite(time_scale) or time_scale <= 0:
            raise ValueError("time_scale must be positive")
        self.config = config
        p = config["protocol"]
        gray = config["render"]["neutral_gray"]
        rng = random.Random(config["seed"])
        self.segments = []
        selected = set(routines or ["gaze", "pursuit", "saccades", "vor", "lids", "brows", "pupil", "freeform"])

        def add(routine, prompt, duration, **kwargs):
            self.segments.append(Segment(routine, prompt, duration * time_scale,
                                         gray=kwargs.pop("gray", gray), **kwargs))

        add("prepare", "Get comfortable. Look at the dot.", p["prepare_seconds"])
        self.acquisition_blocks=None
        if 'eye_acquisition' in selected:
            from .eye_acquisition import add_exercises
            self.acquisition_blocks=add_exercises(add,config,acquisition_blocks)
        if "gaze" in selected:
            grid = [(y, x) for y in p["grid_yaw_deg"] for x in p["grid_pitch_deg"]]
            rng.shuffle(grid)
            add("transition", "Gaze grid: follow each dot; keep your head comfortable.", p["transition_seconds"])
            for yaw, pitch in grid:
                add("gaze", "Look at the dot", p["fixation_hold_seconds"], yaw=yaw, pitch=pitch)
        if "pursuit" in selected:
            for kind, speed in [("line", 0.5), ("circle", 0.5), ("lissajous", 0.5),
                                ("line", 1.0), ("circle", 1.0), ("lissajous", 1.0)]:
                add("pursuit", "Follow the moving dot", p["pursuit_seconds"], kind=kind, speed=speed)
        if "saccades" in selected:
            add("transition", "Jumping targets: follow the dot with your eyes.", p["transition_seconds"])
            for i in range(p["saccade_repeats"]):
                add("saccades", "Look at the dot", p["saccade_hold_seconds"],
                    yaw=(-18 if i % 2 else 18), pitch=(-10 if i % 3 else 10))
        if "vor" in selected:
            add("transition", "Next: turn your head gently while looking at the fixed dot.", p["transition_seconds"])
            add("vor", "Keep looking at the dot. Turn your head gently.", p["vor_seconds"], world_locked=True)
        if "lids" in selected:
            poses = [("close_both", "Close both eyes"), ("close_left", "Close LEFT eye; keep RIGHT eye open"),
                     ("close_right", "Close RIGHT eye; keep LEFT eye open"),
                     ("half_close", "Half-close both eyes"), ("natural_blink", "Relax and blink naturally")]
            for _ in range(p["pose_repeats"]):
                for pose, prompt in poses:
                    add("lids", "Relax both eyes", p["transition_seconds"])
                    add("lids", prompt, p["pose_hold_seconds"], kind="pose", pose=pose, intensity=1)
        if "quick_lids" in selected:
            quick = p["quick_events"]
            for pose, action in [("wink_left_brief", "left wink"), ("wink_right_brief", "right wink"),
                                 ("blink_bilateral_brief", "blink with both eyes")]:
                add("quick_lids", f"Make one quick {action} when you hear now, then relax.",
                    quick["instruction_seconds"], kind="instruction")
                for _ in range(quick["repeats_per_type"]):
                    add("quick_lids", f"One quick {action}, then relax",
                        quick["event_window_seconds"], kind="brief_event", pose=pose,
                        speech_prompt="Now.")
                    add("quick_lids", "Relax naturally", quick["recovery_seconds"],
                        kind="recovery", speech_prompt="")
            add("quick_lids", "Relax and blink naturally", quick["natural_blink_seconds"],
                kind="observation", pose="natural_blink")
        if "brows" in selected:
            for _ in range(p["pose_repeats"]):
                for pose, prompt in [("raise", "Raise your brows"), ("wide", "Widen your eyes"),
                                     ("lower", "Lower / furrow your brows"), ("squint", "Squint")]:
                    for intensity in (0.5, 1.0):
                        add("brows", "Relax your face", p["transition_seconds"])
                        add("brows", prompt + (" gently" if intensity == 0.5 else " comfortably"),
                            p["pose_hold_seconds"], kind="pose", pose=pose, intensity=intensity)
        if 'lid_disambiguation' in selected:
            routine='lid_disambiguation'
            add(routine,'We will compare smiles, squints, quick winks and blinks.',7,kind='instruction')
            add(routine,'Relax your face',4,kind='pose',pose='neutral_expression')
            for pose,prompt in [('smile_gentle','Smile gently'),('smile_broad','Give a comfortable broad smile'),('squint_only_intent','Squint gently')]:
                add(routine,'Relax your face',3,kind='recovery')
                add(routine,prompt,5,kind='pose',pose=pose,intensity=1.)
            for smiling in [False,True]:
                if smiling:add(routine,'Keep a comfortable smile during the next winks and blinks.',7,kind='instruction')
                for action,pose in [('left wink','wink_left_brief'),('right wink','wink_right_brief'),('blink with both eyes','blink_bilateral_brief')]:
                    add(routine,f'One quick {action} at each now. Relax between cues.',7,kind='instruction')
                    for _ in range(2 if smiling else 3):
                        add(routine,f'One quick {action}'+(' while smiling' if smiling else ''),1.5,
                            kind='brief_event',pose=('smiling_' if smiling else '')+pose,speech_prompt='Now.')
                        add(routine,'Keep smiling' if smiling else 'Relax naturally',2.5,kind='recovery',speech_prompt='')
            add(routine,'Relax your whole face',5,kind='recovery')
        if "social_brows" in selected:
            social=p['social_expressions']
            add('transition','Keep following the dot. Use only the expression I name.',social['instruction_seconds'])
            for pose,prompt in [('brow_lower_intent','Lower your brows'),('brow_raise_intent','Lift your brows')]:
                for yaw,intensity in [(0,.5),(0,1.),(-15,1.),(15,1.)]:
                    add('social_brows','Relax your face',social['neutral_seconds'],kind='pose',pose='neutral_expression',yaw=yaw)
                    add('social_brows',prompt+(' gently' if intensity==.5 else ' comfortably'),social['hold_seconds'],
                        kind='pose',pose=pose,yaw=yaw,intensity=intensity)
            for pose,prompt in [('wide_only_intent','Widen eyes. Relax your brows.'),('squint_only_intent','Squint. Relax your brows.')]:
                add('social_brows','Relax your face',social['neutral_seconds'],kind='pose',pose='neutral_expression')
                add('social_brows',prompt,social['hold_seconds'],kind='pose',pose=pose,intensity=1.)
        if 'cross_intent' in selected:
            social=p['social_expressions']
            add('transition','Next: cross your eyes on command, then relax them.',social['instruction_seconds'])
            for intensity in [.5,1.,1.]:
                add('cross_intent','Relax. Look at the dot normally.',social['cross_neutral_seconds'],kind='pose',pose='neutral_expression')
                add('cross_intent','Cross your eyes '+('gently' if intensity==.5 else 'comfortably'),social['cross_hold_seconds'],kind='pose',pose='cross_intent',intensity=intensity)
            add('cross_intent','Relax. Follow the dot normally.',5.,kind='pose',pose='neutral_expression')
        if "pupil" in selected:
            add("transition", "Pupil routine: look at the dot; brightness changes gradually.", p["transition_seconds"])
            add("pupil", "Look at the dot. Let your eyes adapt to the dim scene.",
                p["dark_adaptation_seconds"], gray=p["pupil_levels"][0], kind="adaptation")
            for yaw in p["pupil_yaws_deg"]:
                for level in p["pupil_levels"]:
                    add("pupil", "Keep looking at the dot", p["pupil_step_seconds"], yaw=yaw, gray=level)
                add("pupil", "Keep looking at the dot", p["pupil_ramp_seconds"], yaw=yaw,
                    gray=p["pupil_levels"][0], end_gray=p["pupil_levels"][-2], kind="ramp")
                add("pupil", "Keep looking at the dot", p["pupil_ramp_seconds"], yaw=yaw,
                    gray=p["pupil_levels"][-2], end_gray=p["pupil_levels"][0], kind="ramp")
        if "freeform" in selected:
            add("freeform", "Look around, blink and move naturally", p["freeform_seconds"], kind="freeform")
        self.starts = []
        total = 0.0
        for segment in self.segments:
            self.starts.append(total)
            total += segment.duration
        self.duration = total

    def sample(self, elapsed):
        for i, (start, segment) in enumerate(zip(self.starts, self.segments)):
            local = elapsed - start
            if 0 <= local < segment.duration:
                state = asdict(segment)
                progress = local / segment.duration
                yaw, pitch = segment.yaw, segment.pitch
                phase = progress * 2 * math.pi * 2 * segment.speed
                if segment.kind == "line":
                    yaw = 20 * math.sin(phase)
                elif segment.kind == "circle":
                    yaw, pitch = 18 * math.cos(phase), 12 * math.sin(phase)
                elif segment.kind == "lissajous":
                    yaw, pitch = 20 * math.sin(phase), 12 * math.sin(phase * 1.5)
                elif segment.kind == 'gaze_sweep':
                    yaw=segment.yaw*math.sin(phase)
                    pitch=segment.pitch*math.sin(phase+(math.pi/2 if segment.yaw and segment.pitch else 0))
                brightness = segment.gray if segment.end_gray is None else round(
                    segment.gray + progress * (segment.end_gray - segment.gray))
                ramp_time = min(self.config["protocol"]["pose_ramp_seconds"], segment.duration / 3)
                ramp = min(1.0, local / ramp_time, (segment.duration - local) / ramp_time)
                state.update(segment_id=i, elapsed=elapsed, segment_elapsed=local,
                             yaw_deg=yaw, pitch_deg=pitch, gray=brightness,
                             intensity=segment.intensity * ramp,
                             fixation_eligible=segment.routine in ("gaze", "saccades") and
                             local >= self.config["protocol"]["fixation_exclude_seconds"],
                             gaze_prompted=segment.kind not in ("freeform", "pose") and segment.routine not in ("transition", "quick_lids", "lid_disambiguation"))
                if segment.kind=='near_far':
                    # Same smooth near/far exercise as upstream convergence,
                    # projected through each real HMD eye rather than faked eyes.
                    blend=(1-math.cos(phase))/2
                    state['target_distance_m']=segment.target_distance_m+(segment.end_target_distance_m-segment.target_distance_m)*blend
                if segment.routine=='eye_acquisition':
                    from .eye_acquisition import observation_template
                    state['gaze_prompted']=bool(segment.cue['gaze_supervision'])
                    state['fixation_eligible']=bool(segment.capture_block=='gaze' and segment.kind=='fixation'
                                                   and local>=self.config['protocol']['fixation_exclude_seconds'])
                    state['intensity']=None
                    state['observed_expression']=observation_template()
                if segment.pose == "natural_blink" or segment.kind == "freeform" or segment.routine in ("quick_lids", "lid_disambiguation"):
                    state["intensity"] = None
                return state
        return None

    def manifest(self):
        result={"duration_seconds": self.duration, "segments": [asdict(s) for s in self.segments],
                "seed": self.config["seed"], "pose_label_quality": "weak prompted targets",
                "gaze_label_quality": "target direction, not measured gaze",
                "pupil_labels": "image measurements only; scene brightness is a stimulus"}
        if self.acquisition_blocks is not None:
            from .eye_acquisition import LABEL_CONTRACT
            result.update(acquisition_blocks=self.acquisition_blocks,label_contract=LABEL_CONTRACT)
        return result

