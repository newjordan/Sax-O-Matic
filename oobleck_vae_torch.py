#!/usr/bin/env python3
"""Exact PyTorch Oobleck Audio VAE Encoder & Decoder loaded directly from `yue2-vae-f16.gguf`.

Used to encode clean isolated solo-instrument WAVs (48 kHz stereo) into exact 25 Hz 64-dim
Oobleck latents `z_0` matching YuE2's NAR flow-matching target space, and to verify round-trip
reconstruction & latent alignment against YuE2 NAR ODE16 outputs.
"""

from __future__ import annotations

from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _read_f32(t) -> np.ndarray:
    tt = t.tensor_type
    if tt == gguf.GGMLQuantizationType.F32:
        return np.frombuffer(t.data, dtype=np.float32).reshape(t.shape[::-1]).copy()
    if tt == gguf.GGMLQuantizationType.F16:
        return (
            np.frombuffer(t.data, dtype=np.float16)
            .astype(np.float32)
            .reshape(t.shape[::-1])
            .copy()
        )
    if tt == gguf.GGMLQuantizationType.BF16:
        u16 = np.frombuffer(t.data, dtype=np.uint16).astype(np.uint32) << 16
        return u16.view(np.float32).reshape(t.shape[::-1]).copy()
    raise ValueError(f"Unsupported VAE tensor type {tt} on {t.name}")


class SnakeBeta(nn.Module):
    def __init__(self, alpha: torch.Tensor, beta: torch.Tensor):
        super().__init__()
        self.register_buffer("alpha", alpha.view(1, -1, 1))
        self.register_buffer("beta", beta.view(1, -1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.exp(self.alpha)
        b = torch.exp(self.beta)
        s = torch.sin(a * x)
        return x + (s * s) / (b + 1e-9)


def _conv1d_pad(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    stride: int = 1,
    dilation: int = 1,
) -> torch.Tensor:
    k = w.shape[2]
    eff_k = (k - 1) * dilation + 1
    if stride == 1:
        pad = (eff_k - 1) // 2
        return F.conv1d(x, w, b, stride=1, padding=pad, dilation=dilation)
    # Standard Oobleck downsampling conv: k = 2 * stride, pad = ceil((k - stride) / 2) = stride // 2
    pad = (k - stride + 1) // 2
    return F.conv1d(x, w, b, stride=stride, padding=pad)


def _conv_transpose1d(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, stride: int
) -> torch.Tensor:
    k = w.shape[2]
    pad = (k - stride + 1) // 2
    out_pad = k - 2 * pad - stride
    return F.conv_transpose1d(
        x, w, b, stride=stride, padding=pad, output_padding=max(0, out_pad)
    )


class OobleckVAEGGUF(nn.Module):
    """Exact YuE2 Oobleck Encoder + Decoder from `yue2-vae-f16.gguf` (48 kHz <-> 25 Hz x 64)."""

    STRIDES = (2, 2, 4, 4, 5, 6)
    DILATIONS = (1, 3, 9)

    def __init__(self, vae_gguf: Path, device: str = "cuda"):
        super().__init__()
        reader = gguf.GGUFReader(str(vae_gguf))
        raw = {
            t.name: torch.from_numpy(_read_f32(t)).to(device) for t in reader.tensors
        }
        self.device = device
        # Store as Parameter/buffer dicts for clean GPU execution
        self.t: dict[str, torch.Tensor] = raw

    def _snake(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        a = torch.exp(self.t[f"{prefix}.alpha"]).view(1, -1, 1)
        b = torch.exp(self.t[f"{prefix}.beta"]).view(1, -1, 1)
        s = torch.sin(a * x)
        return x + (s * s) / (b + 1e-9)

    def _conv(
        self, x: torch.Tensor, prefix: str, stride: int = 1, dilation: int = 1
    ) -> torch.Tensor:
        return _conv1d_pad(
            x,
            self.t[f"{prefix}.weight"],
            self.t.get(f"{prefix}.bias"),
            stride=stride,
            dilation=dilation,
        )

    def _res_unit(self, x: torch.Tensor, prefix: str, dilation: int) -> torch.Tensor:
        h = self._snake(x, f"{prefix}.layers.0")
        h = self._conv(h, f"{prefix}.layers.1", stride=1, dilation=dilation)
        h = self._snake(h, f"{prefix}.layers.2")
        h = self._conv(h, f"{prefix}.layers.3", stride=1, dilation=1)
        return x + h

    @torch.no_grad()
    def encode(self, wav_stereo: torch.Tensor) -> torch.Tensor:
        """wav_stereo: [B, 2, N_samples] @ 48 kHz -> z_mean: [B, T_frames, 64] @ 25 Hz."""
        x = wav_stereo.to(self.device, dtype=torch.float32)
        # Pad to exact multiple of 1920 samples (25 Hz frame stride)
        rem = x.shape[-1] % 1920
        if rem != 0:
            x = F.pad(x, (0, 1920 - rem))
        p = "vae_weights/encoder.layers"
        x = self._conv(x, f"{p}.0", stride=1)
        for bi, stride in enumerate(self.STRIDES, start=1):
            bp = f"{p}.{bi}.layers"
            for ui, dil in enumerate(self.DILATIONS):
                x = self._res_unit(x, f"{bp}.{ui}", dilation=dil)
            x = self._snake(x, f"{bp}.3")
            x = self._conv(x, f"{bp}.4", stride=stride)
        x = self._snake(x, f"{p}.7")
        x = self._conv(x, f"{p}.8", stride=1)  # [B, 128, T]
        mean, _logvar = x.chunk(2, dim=1)  # [B, 64, T]
        return mean.transpose(1, 2).contiguous()  # [B, T, 64]

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: [B, T_frames, 64] @ 25 Hz -> wav_stereo: [B, 2, T_frames * 1920] @ 48 kHz."""
        return self.decode_tail(self.decode_features(z))

    def decode_features(self, z: torch.Tensor) -> torch.Tensor:
        """Frozen decoder prefix, 25 Hz latent to 12 kHz hidden activation."""
        x = z.to(self.device, dtype=torch.float32).transpose(1, 2).contiguous()
        x = self._conv(x, "vae_weights/decoder.layers.0", stride=1)
        return self._decode_blocks(x, 1, 4)

    def decode_tail(self, x: torch.Tensor) -> torch.Tensor:
        """Differentiable path to train optional adapters; weights remain frozen."""
        x = self._decode_blocks(x, 5, 6)
        x = self._snake(x, "vae_weights/decoder.layers.7")
        return self._conv(x, "vae_weights/decoder.layers.8", stride=1)

    def _decode_blocks(self, x, first, last):
        p = "vae_weights/decoder.layers"
        for bi in range(first, last + 1):
            stride = self.STRIDES[-bi]
            bp = f"{p}.{bi}.layers"
            x = self._snake(x, f"{bp}.0")
            # Decoder ConvTranspose1d weight shape in GGUF: check orientation dynamically!
            w = self.t[f"{bp}.1.weight"]
            b = self.t[f"{bp}.1.bias"]
            if w.shape[0] != x.shape[1] and w.shape[1] == x.shape[1]:
                w = w.transpose(0, 1).contiguous()
            x = _conv_transpose1d(x, w, b, stride=stride)
            for ui, dil in enumerate(self.DILATIONS, start=2):
                x = self._res_unit(x, f"{bp}.{ui}", dilation=dil)
        return x
