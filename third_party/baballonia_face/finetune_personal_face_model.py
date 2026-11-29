#!/usr/bin/env python3
"""Create a *real but deliberately narrow* personal Babble face-model fine-tune.

This does not train a correction layer after the model.  It freezes the original
EfficientNet visual backbone and updates the original 45-output classifier head
inside faceModel.onnx, then writes a separate personal_face_model.onnx.  The
stock model remains untouched and is always the fallback.

Run it once without --train after a guided capture.  That report is a required
sanity check.  Use more than one --session to combine repeatable captures made
with the same camera placement.
"""

import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
from torch import nn


EXPRESSIONS = [
    "/cheekPuffLeft", "/cheekPuffRight", "/cheekSuckLeft", "/cheekSuckRight",
    "/jawOpen", "/jawForward", "/jawLeft", "/jawRight", "/noseSneerLeft",
    "/noseSneerRight", "/mouthFunnel", "/mouthPucker", "/mouthLeft",
    "/mouthRight", "/mouthRollUpper", "/mouthRollLower", "/mouthShrugUpper",
    "/mouthShrugLower", "/mouthClose", "/mouthSmileLeft", "/mouthSmileRight",
    "/mouthFrownLeft", "/mouthFrownRight", "/mouthDimpleLeft", "/mouthDimpleRight",
    "/mouthUpperUpLeft", "/mouthUpperUpRight", "/mouthLowerDownLeft",
    "/mouthLowerDownRight", "/mouthPressLeft", "/mouthPressRight",
    "/mouthStretchLeft", "/mouthStretchRight", "/tongueOut", "/tongueUp",
    "/tongueDown", "/tongueLeft", "/tongueRight", "/tongueRoll", "/tongueBendDown",
    "/tongueCurlUp", "/tongueSquish", "/tongueFlat", "/tongueTwistLeft",
    "/tongueTwistRight",
]
INDEX = {name: index for index, name in enumerate(EXPRESSIONS)}

# Targets are intentionally only normal, repeatable human poses.  Each pose
# supervises its own channels; every other output is anchored to the stock
# model's prediction so it does not get accidentally redefined.
TARGETS = {
    "neutral": {},
    "smile": {"/mouthSmileLeft": 0.85, "/mouthSmileRight": 0.85,
              "/mouthFrownLeft": 0.0, "/mouthFrownRight": 0.0},
    "frown": {"/mouthFrownLeft": 0.80, "/mouthFrownRight": 0.80,
              "/mouthSmileLeft": 0.0, "/mouthSmileRight": 0.0},
    "jaw_open": {"/jawOpen": 0.85},
    # New labels only: old jaw_open captures did not instruct tongue position.
    "wide_mouth_tongue_in": {"/jawOpen": 0.90, "/tongueOut": 0.0, "/mouthPucker": 0.0},
    "tongue_out_open": {"/tongueOut": 0.85, "/mouthPucker": 0.0},
    "tongue_out_lips": {"/tongueOut": 0.85, "/mouthPucker": 0.0},
    "jaw_left": {"/jawLeft": 0.75, "/jawRight": 0.0},
    "jaw_right": {"/jawRight": 0.75, "/jawLeft": 0.0},
    "pucker": {"/mouthPucker": 0.85, "/mouthFunnel": 0.35},
    "pucker_left": {"/mouthPucker": 0.75, "/mouthLeft": 0.65},
    "pucker_right": {"/mouthPucker": 0.75, "/mouthRight": 0.65},
    "mouth_left": {"/mouthLeft": 0.70},
    "mouth_right": {"/mouthRight": 0.70},
    "lip_roll": {"/mouthRollUpper": 0.80, "/mouthRollLower": 0.80},
    "cheek_puff": {"/cheekPuffLeft": 0.80, "/cheekPuffRight": 0.80},
}

# A sensible first personal model needs these.  The optional side poses improve
# the user's specific pucker / jaw issue but are not a precondition for a basic run.
REQUIRED = ("neutral", "smile", "frown", "jaw_open", "pucker", "lip_roll", "cheek_puff")
TONGUE_POSES = ("wide_mouth_tongue_in", "tongue_out_open", "tongue_out_lips")


def default_capture_root():
    return Path.home() / "Documents" / "ProjectBabble" / "FaceProfileCaptures"


def default_base_model():
    return Path(__file__).resolve().parents[1] / "src" / "Baballonia" / "faceModel.onnx"


def default_output():
    return Path.home() / "Documents" / "ProjectBabble" / "Models" / "personal_face_model.onnx"


def sessions_from_args(args):
    if args.session:
        return args.session
    candidates = sorted((path for path in args.capture_root.glob("capture-*")
                         if (path / "samples.jsonl").exists()), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise SystemExit(f"No capture sessions found in {args.capture_root}")
    return candidates


def load_samples(sessions):
    rows = []
    for session in sessions:
        path = session / "samples.jsonl"
        if not path.exists():
            raise SystemExit(f"No samples.jsonl in {session}")
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            prompt = row.get("Prompt", "")
            frame = session / row.get("Frame", "")
            if prompt in TARGETS and frame.is_file():
                rows.append((prompt, frame))
    return rows


def report(samples, sessions):
    counts = Counter(prompt for prompt, _ in samples)
    print("Capture sessions:")
    for session in sessions:
        print(f"  {session}")
    print(f"Usable labelled frames: {len(samples)}")
    for prompt in TARGETS:
        if counts[prompt]:
            print(f"  {prompt:14} {counts[prompt]:4} frames")
    missing = [prompt for prompt in REQUIRED if counts[prompt] < 45]
    # Preserve legacy captures, but never silently train half a tongue contrast set.
    if any(counts[prompt] for prompt in TONGUE_POSES):
        missing.extend(prompt for prompt in TONGUE_POSES if counts[prompt] < 45)
    else:
        print("No tongue contrast captures: this run does not personalize tongue behavior.")
    if missing:
        print("Not trainable yet; record at least 45 stable frames for: " + ", ".join(missing))
        return False
    if len(samples) < 350:
        print("Warning: fewer than 350 usable frames. A second pass per pose is recommended.")
    return True


def make_feature_model(base_model):
    """Expose the stock model's 1280-value pooled feature vector as a second output."""
    model = onnx.load(base_model)
    # The released model was exported with a literal batch size of one even though
    # every convolution in it is batch-safe.  Relax only that input annotation so
    # feature extraction can process a capture in small batches.
    batch_dimension = model.graph.input[0].type.tensor_type.shape.dim[0]
    batch_dimension.ClearField("dim_value")
    batch_dimension.dim_param = "batch"
    feature_name = "/model/global_pool/flatten/Flatten_output_0"
    if not any(output.name == feature_name for output in model.graph.output):
        model.graph.output.append(helper.make_tensor_value_info(feature_name, TensorProto.FLOAT, [None, 1280]))
    temp = tempfile.NamedTemporaryFile(prefix="babble-face-features-", suffix=".onnx", delete=False)
    temp.close()
    onnx.save(model, temp.name)
    return Path(temp.name), feature_name


def images_to_tensor(paths):
    pixels = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Could not read frame: {path}")
        image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR)
        pixels.append(image.astype(np.float32) / 255.0)
    return np.asarray(pixels, dtype=np.float32)[:, None, :, :]


def extract_features(feature_model, feature_name, samples, batch_size=32):
    session = ort.InferenceSession(str(feature_model), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    features, base_outputs = [], []
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        pixels = images_to_tensor([frame for _, frame in batch])
        outputs = session.run(None, {input_name: pixels})
        # Output ordering is stock 45 expressions, then appended flattened features.
        base_outputs.append(outputs[0])
        features.append(outputs[1])
    return np.concatenate(features), np.concatenate(base_outputs)


def targets_for(samples, base_outputs):
    target = base_outputs.copy()
    mask = np.zeros_like(target, dtype=np.float32)
    for row, (prompt, _) in enumerate(samples):
        if prompt == "neutral":
            # Neutral is the one safe case where all facial-expression outputs should rest at zero.
            target[row, :] = 0.0
            mask[row, :] = 0.30
        for expression, value in TARGETS[prompt].items():
            col = INDEX[expression]
            target[row, col] = value
            mask[row, col] = 1.0
    return target, mask


class Classifier(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        self.linear = nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            self.linear.weight.copy_(torch.from_numpy(weight.copy()))
            self.linear.bias.copy_(torch.from_numpy(bias.copy()))

    def forward(self, value):
        return self.linear(value)


def get_classifier_weights(base_model):
    model = onnx.load(base_model)
    initializers = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    return model, initializers["model.classifier.weight"], initializers["model.classifier.bias"]


def train(features, base_outputs, samples, base_model, epochs, learning_rate):
    model, initial_weight, initial_bias = get_classifier_weights(base_model)
    targets, mask = targets_for(samples, base_outputs)
    # Captures are deliberately written pose-by-pose. A chronological split would
    # therefore hold out entire late poses (rather than unseen frames of every pose)
    # and make validation meaningless. Keep every seventh stable frame from *each*
    # pose for validation; the remaining frames stay in training.
    by_prompt = defaultdict(list)
    for index, (prompt, _) in enumerate(samples):
        by_prompt[prompt].append(index)
    validation_indices = []
    training_indices = []
    for indices in by_prompt.values():
        validation_indices.extend(indices[6::7])
        training_indices.extend(index for index in indices if index not in set(indices[6::7]))
    train_x, valid_x = features[training_indices], features[validation_indices]
    train_y, valid_y = targets[training_indices], targets[validation_indices]
    train_mask, valid_mask = mask[training_indices], mask[validation_indices]
    classifier = Classifier(initial_weight, initial_bias)
    # Eager Adam with zero weight decay, matching the former AdamW settings.
    # Only two CPU tensors are trained, so this does not need Torch's compiler runtime.
    parameters = tuple(classifier.parameters())
    moments = [(torch.zeros_like(param), torch.zeros_like(param)) for param in parameters]
    beta1, beta2 = .9, .999
    base_weight = torch.from_numpy(initial_weight.copy())
    base_bias = torch.from_numpy(initial_bias.copy())
    tx = torch.from_numpy(train_x); ty = torch.from_numpy(train_y); tm = torch.from_numpy(train_mask)
    vx = torch.from_numpy(valid_x); vy = torch.from_numpy(valid_y); vm = torch.from_numpy(valid_mask)
    classifier.eval()
    with torch.no_grad():
        initial_pred = classifier(vx)
        best_validation = (((initial_pred - vy).square() * vm).sum() / vm.sum().clamp_min(1)).item()
    best_epoch = 0
    best_state = {key: value.detach().clone() for key, value in classifier.state_dict().items()}
    for epoch in range(epochs):
        classifier.train()
        pred = classifier(tx)
        supervised = ((pred - ty).square() * tm).sum() / tm.sum().clamp_min(1)
        # Strongly discourage the small personal data set from moving the whole head.
        drift = (classifier.linear.weight - base_weight).square().mean() + (classifier.linear.bias - base_bias).square().mean()
        loss = supervised + drift * 8.0
        classifier.zero_grad(set_to_none=True)
        loss.backward()
        step = epoch + 1
        with torch.no_grad():
            for param, (first, second) in zip(parameters, moments):
                grad = param.grad
                first.lerp_(grad, 1 - beta1)
                second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denominator = second.sqrt().div_((1 - beta2**step)**.5).add_(1e-8)
                param.addcdiv_(first, denominator, value=-learning_rate / (1 - beta1**step))
        if epoch in (0, epochs - 1) or (epoch + 1) % 100 == 0:
            classifier.eval()
            with torch.no_grad():
                vpred = classifier(vx)
                valid = ((vpred - vy).square() * vm).sum() / vm.sum().clamp_min(1)
            if valid.item() < best_validation:
                best_validation = valid.item()
                best_epoch = epoch + 1
                best_state = {key: value.detach().clone() for key, value in classifier.state_dict().items()}
            print(f"epoch {epoch + 1:4}/{epochs}: train={loss.item():.5f} validation={valid.item():.5f}")
        else:
            classifier.eval()
            with torch.no_grad():
                vpred = classifier(vx)
                valid = ((vpred - vy).square() * vm).sum() / vm.sum().clamp_min(1)
            if valid.item() < best_validation:
                best_validation = valid.item()
                best_epoch = epoch + 1
                best_state = {key: value.detach().clone() for key, value in classifier.state_dict().items()}
    classifier.load_state_dict(best_state)
    print(f"Selected best validation checkpoint: epoch {best_epoch} (validation={best_validation:.5f})")
    return model, classifier


def write_model(model, classifier, output):
    updated = {
        "model.classifier.weight": classifier.linear.weight.detach().cpu().numpy(),
        "model.classifier.bias": classifier.linear.bias.detach().cpu().numpy(),
    }
    for index, initializer in enumerate(model.graph.initializer):
        if initializer.name in updated:
            model.graph.initializer[index].CopyFrom(numpy_helper.from_array(updated[initializer.name], initializer.name))
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    # Run a load test before ever presenting it as usable.
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    result = session.run(None, {session.get_inputs()[0].name: np.zeros((1, 1, 224, 224), dtype=np.float32)})[0]
    if result.shape != (1, 45) or not np.isfinite(result).all():
        raise RuntimeError(f"Personal model validation failed: got output shape {result.shape}")
    print(f"Wrote and verified personal face model: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, action="append", help="capture folder; repeat to choose exact sessions")
    parser.add_argument("--capture-root", type=Path, default=default_capture_root())
    parser.add_argument("--base-model", type=Path, default=default_base_model())
    parser.add_argument("--output", type=Path, default=default_output())
    parser.add_argument("--train", action="store_true", help="write the separate personal model after the report")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.00015)
    args = parser.parse_args()
    if not args.base_model.is_file():
        raise SystemExit(f"Base model not found: {args.base_model}")
    sessions = sessions_from_args(args)
    samples = load_samples(sessions)
    ready = report(samples, sessions)
    if not args.train:
        if not ready:
            counts = Counter(prompt for prompt, _ in samples)
            missing = ", ".join(f"{prompt.replace('_', ' ')} ({counts[prompt]}/45 frames)"
                                for prompt in REQUIRED if counts[prompt] < 45)
            raise SystemExit(f"Capture incomplete: not enough saved frames for {missing}. "
                             "This capture and your previous model are kept. "
                             "Check that the face camera is tracking, then record a new capture. "
                             f"Checked: {', '.join(str(s) for s in sessions)}")
        return
    if not ready:
        raise SystemExit("Refusing to train from an incomplete capture.")
    feature_model = None
    try:
        feature_model, feature_name = make_feature_model(args.base_model)
        features, base_outputs = extract_features(feature_model, feature_name, samples)
        model, classifier = train(features, base_outputs, samples, args.base_model, args.epochs, args.learning_rate)
        write_model(model, classifier, args.output)
    finally:
        if feature_model:
            try:
                os.unlink(feature_model)
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    main()
