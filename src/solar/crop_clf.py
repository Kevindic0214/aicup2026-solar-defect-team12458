"""6-channel single-module 2D CNN classifier (patch RGB + signed diff from frame median).

Designed for both EO crack and IR hotspot second-stage classification:
- Warps every detected module quad to canonical portrait (128x256).
- For IR, converts images to 3-channel grayscale luminance first so Ironbow false-color
  test frames match grayscale training frames.
- Stacks [patch_norm (3ch), (patch - frame_median) / 64.0 (3ch)] into a 6-channel tensor,
  giving the CNN both fine surface texture (cracks, circular hotspots, hot diode strings)
  and within-frame relative contrast (cancelling out session exposure, altitude, and lighting).
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

PATCH_W, PATCH_H = 128, 256
DST = np.array([[0, 0], [PATCH_W - 1, 0], [PATCH_W - 1, PATCH_H - 1], [0, PATCH_H - 1]], dtype=np.float32)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def order_quad(pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(diff)], pts[np.argmax(diff)]
    quad = np.array([tl, tr, br, bl], dtype=np.float32)
    if np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl):
        quad = np.array([tr, br, bl, tl], dtype=np.float32)
    return quad


def read_frame(path, mod: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if mod == "IR":
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return img


def warp_module(img: np.ndarray, pts) -> np.ndarray:
    M = cv2.getPerspectiveTransform(order_quad(pts), DST)
    return cv2.warpPerspective(img, M, (PATCH_W, PATCH_H), flags=cv2.INTER_LINEAR)


def to_6ch_tensor(patch_bgr: np.ndarray, med_bgr: np.ndarray, augment: bool = False) -> torch.Tensor:
    """Convert BGR uint8 patch + frame-median BGR uint8 patch -> (6, H, W) float32 tensor."""
    if augment:
        if np.random.rand() < 0.5:
            patch_bgr = patch_bgr[:, ::-1].copy()
            med_bgr = med_bgr[:, ::-1].copy()
        if np.random.rand() < 0.5:
            patch_bgr = patch_bgr[::-1, :].copy()
            med_bgr = med_bgr[::-1, :].copy()
        # Small random translation / zoom jitter (~4%) to simulate imperfect YOLO polygons
        if np.random.rand() < 0.5:
            h, w = patch_bgr.shape[:2]
            dx = int(np.random.uniform(-0.04, 0.04) * w)
            dy = int(np.random.uniform(-0.04, 0.04) * h)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            patch_bgr = cv2.warpAffine(patch_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            med_bgr = cv2.warpAffine(med_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    p_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    m_rgb = cv2.cvtColor(med_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    if augment:
        # Global gain/bias applied equally to patch and frame median (preserves relative diff)
        gain = np.random.uniform(0.85, 1.15)
        bias = np.random.uniform(-12.0, 12.0)
        p_rgb = np.clip(p_rgb * gain + bias, 0.0, 255.0)
        m_rgb = np.clip(m_rgb * gain + bias, 0.0, 255.0)

    diff = np.clip((p_rgb - m_rgb) / 64.0, -4.0, 4.0).transpose(2, 0, 1)
    p_norm = (p_rgb.transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.concatenate([p_norm, diff], axis=0).astype(np.float32)
    return torch.from_numpy(arr)


def build_model(arch: str = "convnext_tiny", pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    if arch == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        net = models.convnext_tiny(weights=weights)
        old_conv = net.features[0][0]
        new_conv = nn.Conv2d(
            6, old_conv.out_channels,
            kernel_size=old_conv.kernel_size, stride=old_conv.stride,
            padding=old_conv.padding, bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight
            new_conv.weight[:, 3:] = old_conv.weight * 0.5
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        net.features[0][0] = new_conv
        in_f = net.classifier[2].in_features
        net.classifier[2] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 1))
        return net

    if arch == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        net = models.resnet34(weights=weights)
        old_conv = net.conv1
        new_conv = nn.Conv2d(
            6, old_conv.out_channels,
            kernel_size=old_conv.kernel_size, stride=old_conv.stride,
            padding=old_conv.padding, bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight
            new_conv.weight[:, 3:] = old_conv.weight * 0.5
        net.conv1 = new_conv
        in_f = net.fc.in_features
        net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 1))
        return net

    raise ValueError(f"Unknown arch: {arch}")
