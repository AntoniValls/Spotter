"""Minimal OpenGL texture for showing numpy images in ImGui (needs the GL context of the UI thread)."""
from __future__ import annotations

import cv2
import numpy as np
from imgui_bundle import imgui
from OpenGL import GL


class Texture:
    def __init__(self):
        self.id = None
        self.size = (0, 0)                       # (w, h) of the uploaded image

    def update(self, bgr: np.ndarray) -> None:
        """Upload a BGR uint8 image (converted to RGB: GL_BGR does not exist on GLES)."""
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        if self.id is None:
            self.id = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.id)
            for p, v in ((GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR), (GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR),
                         (GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE), (GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, p, v)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.id)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        if (w, h) != self.size:
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB, w, h, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, rgb)
            self.size = (w, h)
        else:
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, rgb)

    def show(self, width: float, height: float) -> None:
        imgui.image(self.id, imgui.ImVec2(width, height))

    def release(self) -> None:
        if self.id is not None:
            GL.glDeleteTextures([self.id])
            self.id = None
