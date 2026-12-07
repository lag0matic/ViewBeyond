"""Record guided mouth poses and manage the local trainer process."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import cv2

from .common import ROOT, json_write, utc_stamp
from .mouth_training import DONE_CUE, POSES, RECORD_SECONDS, SETTLE_SECONDS, TEXT_PREPARE_SECONDS, TRAINER_PATH


class MouthTrainingJob:
    def __init__(self, profile_folder, stock_model, install_model, status, speak):
        self.profile_folder = profile_folder
        self.stock_model = stock_model
        self.install_model = install_model
        self.status = status
        self.speak = speak
        self.capture_started = None
        self.process = None
        self.training_workspace = None

    @property
    def busy(self):
        return self.capture_started is not None or self.process is not None

    def check_trainer(self):
        if not TRAINER_PATH.is_file() or importlib.util.find_spec('onnx') is None:
            raise ValueError('Mouth training needs the Baballonia trainer and the onnx Python package.')
        return self.stock_model()

    def start_capture(self, packet):
        if self.busy:
            raise ValueError('A mouth training job is already running.')
        if packet is None or time.perf_counter() - packet['timestamp'] > .5:
            raise ValueError('Start mouth tracking before capturing training poses.')
        self.check_trainer()
        self.session = self.profile_folder.parent/'captures'/('capture-' + utc_stamp())
        (self.session/'frames').mkdir(parents=True)
        json_write(self.session/'session.json', {
            'FormatVersion': 1, 'StartedAtUtc': utc_stamp(),
            'Notes': 'Local 224 × 224 grayscale mouth model inputs from ViewBeyond.'})
        self.last_sample = None
        self.saved = 0
        self.pose_index = 0
        self.record_start = None
        self.capture_started = time.perf_counter()

    def train(self, session):
        if self.busy:
            raise ValueError('A mouth training job is already running.')
        stock = self.check_trainer()
        if not (session/'samples.jsonl').is_file():
            raise ValueError('Choose a saved mouth capture folder containing samples.jsonl.')
        self.session = session
        stamp = utc_stamp()
        self.candidate = self.profile_folder/f'personal-face-{stamp}.onnx'
        self.log = self.profile_folder.parent/'training-logs'/f'{stamp}.log'
        self.log.parent.mkdir(parents=True, exist_ok=True)
        python = sys.executable
        if python.lower().endswith('pythonw.exe'):
            python = python[:-len('pythonw.exe')] + 'python.exe'
        command = [python, '--workspace', str(ROOT), '--log', str(self.log), '--train-mouth'] if getattr(sys, 'frozen', False) else [
            python, '-u', '-m', 'viewbeyond.mouth_training']
        command.extend(['--session', str(session), '--base-model', str(stock), '--output', str(self.candidate)])
        # The trainer creates a temporary ONNX model. Keep it in a directory
        # the parent can clean up even if the trainer is terminated mid-run.
        self.training_workspace = tempfile.TemporaryDirectory(prefix='viewbeyond-mouth-')
        directory = self.training_workspace.name
        env = dict(os.environ, TMPDIR=directory, TEMP=directory, TMP=directory)
        try:
            with self.log.open('xb') as log:
                self.process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except OSError:
            if self.process is None:
                self.clean_training_workspace()
            raise
        self.last_progress = time.perf_counter()
        self.status('Training your personal model. You can keep tracking while it runs.')

    def tick(self, packet):
        if self.capture_started is not None:
            try:
                self.capture_frame(packet)
            except (OSError, ValueError, RuntimeError, cv2.error) as error:
                self.capture_started = None
                self.status(f'Capture stopped. {error}')
        if self.process is None:
            return
        code = self.process.poll()
        if code is None:
            now = time.perf_counter()
            if now - self.last_progress >= 1.:
                self.last_progress = now
                line = self.last_log_line()
                if line:
                    self.status(line)
        else:
            self.process = None
            cleanup_error = self.clean_training_workspace()
            try:
                if code:
                    self.candidate.unlink(missing_ok=True)
                    raise ValueError(self.last_log_line() or f'Trainer exited with code {code}.')
                self.install_model(self.candidate)
                self.status('Personal model trained and selected.' + cleanup_error)
            except Exception as error:
                self.status(f'Mouth training failed. {error} Log {self.log.name}' + cleanup_error)

    def clean_training_workspace(self):
        if self.training_workspace is None:
            return ''
        try:
            self.training_workspace.cleanup()
        except OSError as error:
            return f' Could not remove temporary training files. {error}'
        finally:
            self.training_workspace = None
        return ''

    def last_log_line(self):
        try:
            with self.log.open('rb') as stream:
                end = stream.seek(0, 2)
                stream.seek(max(0, end-8192))
                lines = stream.read(8192).decode('utf-8', errors='replace').rstrip().splitlines()
        except OSError:
            return None
        return lines[-1] if lines else None

    def capture_frame(self, packet):
        now = time.perf_counter()
        if self.record_start is not None and now >= self.record_start + RECORD_SECONDS:
            self.pose_index += 1
            self.record_start = None
            if self.pose_index == len(POSES):
                self.capture_started = None
                self.speak(DONE_CUE)
                self.train(self.session)
                return
        if packet is None or now - packet['timestamp'] > .5:
            raise ValueError('The mouth camera stopped delivering frames.')
        key, label, instruction = POSES[self.pose_index]
        if self.record_start is None:
            clip_seconds = self.speak(instruction)
            prepare = TEXT_PREPARE_SECONDS if clip_seconds is None else clip_seconds + SETTLE_SECONDS
            now = time.perf_counter()
            self.record_start = now + prepare
        remaining = self.record_start - now
        if remaining > 0:
            self.status(f'{self.pose_index + 1}/{len(POSES)}  {label} · Get ready ({math.ceil(remaining)} s)\n{instruction}')
            return
        self.status(f'{self.pose_index + 1}/{len(POSES)}  {label} · Recording ({math.ceil(remaining + RECORD_SECONDS)} s)\n{instruction}')
        timestamp = packet['timestamp']
        if timestamp < self.record_start or (self.last_sample is not None and timestamp - self.last_sample < .115):
            return
        path = f'frames/{self.saved:05d}.png'
        ok, encoded = cv2.imencode('.png', packet['preview'])
        if not ok:
            raise ValueError('Could not encode a mouth frame.')
        (self.session/path).write_bytes(encoded.tobytes())
        with (self.session/'samples.jsonl').open('a', encoding='utf-8') as manifest:
            manifest.write(json.dumps({'Frame': path, 'Prompt': key}) + '\n')
        self.last_sample = timestamp
        self.saved += 1

    def cancel(self):
        if not self.busy:
            return
        self.capture_started = None
        cleanup_error = ''
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=2)
            self.process = None
            cleanup_error = self.clean_training_workspace()
            self.candidate.unlink(missing_ok=True)
        self.status('Mouth training cancelled. Saved capture frames are available for later.' + cleanup_error)
