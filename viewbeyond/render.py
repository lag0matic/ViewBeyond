"""CPU stimulus drawing and Windows OpenGL texture submission, no extra GL package."""
from __future__ import annotations

import ctypes as ct
import math
from functools import lru_cache

import cv2
import numpy as np

from .common import eye_target, project, target_vector


@lru_cache(maxsize=64)
def prompt_mask(prompt):
    lines = [prompt[i:i + 42] for i in range(0, len(prompt), 42)]
    mask = np.zeros((max(1, len(lines)) * 32 + 16, 640), dtype=np.uint8)
    for i, line in enumerate(lines):
        size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, .65, 1)[0]
        cv2.putText(mask, line, ((640 - size[0]) // 2, 30 + i * 32),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, 255, 1, cv2.LINE_AA)
    return mask


def prompt_corners(eye_to_head, projection, width, height, mask_height):
    # Shared head-relative plane, rather than identical pixels in asymmetric eyes.
    distance = 2.0
    # Keep instructions below the +/-16 degree target grid.
    center_y = distance * math.tan(math.radians(-28))
    half_width = .8
    half_height = half_width * mask_height / 640
    corners = []
    inverse_eye = np.linalg.inv(eye_to_head)
    for x, y in [(-half_width, center_y + half_height), (half_width, center_y + half_height),
                 (half_width, center_y - half_height), (-half_width, center_y - half_height)]:
        pixel = project(inverse_eye @ np.array([x, y, -distance, 1.]), projection, width, height)
        if pixel is None:
            return None
        corners.append(pixel)
    return np.asarray(corners, dtype=np.float32)


def render_eye(state, head, eye_to_head, projection, config, anchor, banner=None):
    r = config["render"]
    w, h = r["eye_width"], r["eye_height"]
    gray = state["gray"] if state else r["neutral_gray"]
    image = np.full((h, w, 3), gray, dtype=np.uint8)
    labels = None
    pixel = None
    if state and state["kind"] != "freeform":
        point = target_vector(state["yaw_deg"], state["pitch_deg"], state.get('target_distance_m') or r["target_distance_m"])
        world = (anchor if state["world_locked"] else head) @ point
        eye_point, labels = eye_target(head, eye_to_head, world)
        pixel = project(eye_point, projection, w, h)
        if pixel and 0 <= pixel[0] < w and 0 <= pixel[1] < h:
            radius = max(2., abs(projection[0, 0]) * math.tan(math.radians(r["dot_radius_deg"])) * w / 2)
            cv2.circle(image, (round(pixel[0] * 256), round(pixel[1] * 256)), round(radius * 256),
                       tuple(r["target_bgr"]), -1, cv2.LINE_AA, shift=8)
        else:
            labels = None
    prompt = banner or (state["prompt"] if state else "ViewBeyond | SPACE to begin")
    # Small fixed prompt area; pupil routine suppresses text to keep brightness controlled.
    if banner or not state or (state["routine"] != "pupil" and not state.get('hide_text',False)):
        mask = prompt_mask(prompt)
        corners = prompt_corners(eye_to_head, projection, w, h, mask.shape[0])
        if corners is not None:
            source = np.float32([[0, 0], [mask.shape[1] - 1, 0],
                                 [mask.shape[1] - 1, mask.shape[0] - 1], [0, mask.shape[0] - 1]])
            warp = cv2.getPerspectiveTransform(source, corners)
            x0, y0 = np.maximum(0, np.floor(corners.min(axis=0)).astype(int))
            x1, y1 = np.minimum([w, h], np.ceil(corners.max(axis=0)).astype(int) + 1)
            if x1 > x0 and y1 > y0:
                shift = np.array([[1., 0, -x0], [0, 1., -y0], [0, 0, 1.]])
                alpha = cv2.warpPerspective(mask, shift @ warp, (x1 - x0, y1 - y0)).astype(np.float32) / 255
                roi = image[y0:y1, x0:x1]
                roi[:] = np.clip(roi * (1 - alpha[:, :, None]) + r["text_gray"] * alpha[:, :, None],
                                 0, 255).astype(np.uint8)
    return image, labels, pixel


class GLMirror:
    def __init__(self, config):
        import pygame
        pygame.init()
        r = config["render"]
        pygame.display.set_caption("ViewBeyond capture | SPACE start | P pause | ESC stop")
        pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
        pygame.display.set_mode((r["mirror_width"], r["mirror_height"]), pygame.OPENGL | pygame.DOUBLEBUF)
        self.pygame = pygame
        self.gl = ct.WinDLL("opengl32.dll")
        signatures = {
            "glGenTextures": ([ct.c_int, ct.POINTER(ct.c_uint)], None),
            "glDeleteTextures": ([ct.c_int, ct.POINTER(ct.c_uint)], None),
            "glBindTexture": ([ct.c_uint, ct.c_uint], None),
            "glTexParameteri": ([ct.c_uint, ct.c_uint, ct.c_int], None),
            "glPixelStorei": ([ct.c_uint, ct.c_int], None),
            "glTexImage2D": ([ct.c_uint, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                              ct.c_uint, ct.c_uint, ct.c_void_p], None),
            "glTexSubImage2D": ([ct.c_uint, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                                 ct.c_uint, ct.c_uint, ct.c_void_p], None),
            "glEnable": ([ct.c_uint], None), "glClear": ([ct.c_uint], None),
            "glViewport": ([ct.c_int] * 4, None), "glBegin": ([ct.c_uint], None),
            "glEnd": ([], None), "glTexCoord2f": ([ct.c_float] * 2, None),
            "glVertex2f": ([ct.c_float] * 2, None), "glFlush": ([], None),
            "glGetError": ([], ct.c_uint),
            "glReadPixels": ([ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_uint, ct.c_uint, ct.c_void_p], None),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.gl, name)
            fn.argtypes, fn.restype = args, result
        self.ids = (ct.c_uint * 2)()
        self.gl.glGenTextures(2, self.ids)
        self.gl.glPixelStorei(0x0CF5, 1)  # GL_UNPACK_ALIGNMENT
        for texture in self.ids:
            self.gl.glBindTexture(0x0DE1, texture)
            for param in (0x2801, 0x2800):
                self.gl.glTexParameteri(0x0DE1, param, 0x2601)  # linear filtering
            self.gl.glTexImage2D(0x0DE1, 0, 0x8058, r["eye_width"], r["eye_height"],
                                 0, 0x1908, 0x1401, None)  # RGBA8 sharing-compatible texture
        self.gl.glEnable(0x0DE1)

    def upload(self, images):
        for texture, image in zip(self.ids, images):
            rgba = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)[::-1])
            self.gl.glBindTexture(0x0DE1, texture)
            self.gl.glTexSubImage2D(0x0DE1, 0, 0, 0, image.shape[1], image.shape[0],
                                   0x1908, 0x1401, rgba.ctypes.data)
        self.gl.glFlush()

    def mirror(self, snapshot=None):
        w, h = self.pygame.display.get_window_size()
        self.gl.glClear(0x4000)
        for eye, texture in enumerate(self.ids):
            self.gl.glViewport(eye * w // 2, 0, w // 2, h)
            self.gl.glBindTexture(0x0DE1, texture)
            self.gl.glBegin(7)  # GL_QUADS
            for u, v, x, y in [(0, 0, -1, -1), (1, 0, 1, -1), (1, 1, 1, 1), (0, 1, -1, 1)]:
                self.gl.glTexCoord2f(u, v)
                self.gl.glVertex2f(x, y)
            self.gl.glEnd()
        if snapshot:
            self.gl.glPixelStorei(0x0D05, 1)  # GL_PACK_ALIGNMENT
            pixels = np.empty((h, w, 3), dtype=np.uint8)
            self.gl.glReadPixels(0, 0, w, h, 0x1907, 0x1401, pixels.ctypes.data)
            cv2.imwrite(str(snapshot), cv2.cvtColor(pixels[::-1], cv2.COLOR_RGB2BGR))
        error = self.gl.glGetError()
        if error:
            raise RuntimeError(f"OpenGL error: {error}")
        self.pygame.display.flip()

    def close(self):
        self.gl.glDeleteTextures(2, self.ids)
        self.pygame.quit()

