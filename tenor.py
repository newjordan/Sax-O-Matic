from __future__ import annotations

import base64
import json
import math
import re
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F

from oobleck_vae_torch import OobleckVAEGGUF

SPEC_EOD = 7373
SPEC_ABC_START = 7374
SPEC_ABC_END = 7375
SPEC_MUSIC_START = 7376
SPEC_MUSIC_END = 7377
SPEC_CODEC_OFFSET = 7378


def read_tensor_f32(t) -> np.ndarray:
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
    return gguf.quants.dequantize(t.data, tt).astype(np.float32).reshape(t.shape[::-1])


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()
    ).to(x.dtype)


def logit_clamped(t: float) -> float:
    safe = min(max(float(t), 1.0e-7), 1.0 - 1.0e-7)
    return min(max(math.log(safe / (1.0 - safe)), -20.0), 20.0)


def shifted_t_value(raw_t: float, shift: float = 1.0) -> float:
    sig = 1.0 / (1.0 + math.exp(-float(raw_t)))
    return float(shift * sig / (1.0 + (shift - 1.0) * sig))


def timestep_features(
    shifted_t: float, dim: int = 256, device: str = "cuda"
) -> torch.Tensor:
    half = dim // 2
    idx = torch.arange(half, device=device, dtype=torch.float32)
    freqs = torch.exp(-math.log(10000.0) * idx / float(half))
    val = float(shifted_t) * freqs
    return torch.cat([torch.cos(val), torch.sin(val)], dim=0)


class _V19Compat:
    SPEC_EOD = SPEC_EOD
    SPEC_ABC_START = SPEC_ABC_START
    SPEC_ABC_END = SPEC_ABC_END
    SPEC_MUSIC_START = SPEC_MUSIC_START
    SPEC_MUSIC_END = SPEC_MUSIC_END
    SPEC_CODEC_OFFSET = SPEC_CODEC_OFFSET
    read_tensor_f32 = staticmethod(read_tensor_f32)
    rms_norm = staticmethod(rms_norm)
    logit_clamped = staticmethod(logit_clamped)
    shifted_t_value = staticmethod(shifted_t_value)
    timestep_features = staticmethod(timestep_features)


v19 = _V19Compat()


class PureSpecTokenizer:
    """Byte-level BPE for the compact vocabulary."""

    _PAT = re.compile(
        r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )

    def __init__(self, sidecars_dir: Path):
        self.ranks: dict[bytes, int] = {}
        with (sidecars_dir / "yue2-qwen.tiktoken").open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                b64, r = line.split()
                self.ranks[base64.b64decode(b64)] = int(r)
        self.orig_to_spec: dict[int, int] | None = None
        # Pruned spec tokenizers have <= 8192 entries whose ranks ARE already exact spec IDs;
        # only full Qwen2 (~151,643 entries) needs mapping through spec_vocab_map.json!
        if len(self.ranks) > 8192:
            smap = json.loads((sidecars_dir / "spec_vocab_map.json").read_text())
            self.orig_to_spec = {
                int(orig): i for i, orig in enumerate(smap["kept_orig_text_ids"])
            }

    def _bpe(self, piece: bytes) -> list[int]:
        if piece in self.ranks:
            ids = [self.ranks[piece]]
        else:
            parts = [bytes([b]) for b in piece]
            while len(parts) > 1:
                best_r = 10**9
                best_i = -1
                for i in range(len(parts) - 1):
                    r = self.ranks.get(parts[i] + parts[i + 1])
                    if r is not None and r < best_r:
                        best_r = r
                        best_i = i
                if best_i < 0:
                    break
                parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
            ids = [self.ranks[p] for p in parts]
        if self.orig_to_spec is not None:
            return [self.orig_to_spec.get(t, 0) for t in ids]
        return ids

    def encode_text(self, s: str) -> list[int]:
        out: list[int] = []
        for m in self._PAT.finditer(s):
            out.extend(self._bpe(m.group(0).encode("utf-8")))
        return out

    def encode_prompt(self, style: str, lyrics: str, cot: str = "melody") -> list[int]:
        instr = (
            "Generate music with codec tokens from the given conditions."
            if cot == "off"
            else "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions."
        )
        text = f"{instr}\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n"
        ids = [v19.SPEC_EOD] + self.encode_text(text) + [v19.SPEC_ABC_START]
        if cot == "off":
            ids += [v19.SPEC_ABC_END, v19.SPEC_MUSIC_START]
        return ids


class UniversalYuE2Player:
    """PyTorch inference for the supplied compact checkpoint."""

    def __init__(self, model_dir: Path, device: str = "cuda"):
        self.model_dir = Path(model_dir)
        self.device = device
        gguf_path = self.model_dir / "yue2-3b-q8_0.gguf"
        vae_path = self.model_dir / "yue2-vae-f16.gguf"
        self.tok = PureSpecTokenizer(self.model_dir / "sidecars")

        r = gguf.GGUFReader(str(gguf_path))
        tm = {t.name: t for t in r.tensors}

        def rd(name: str, dt=torch.bfloat16) -> torch.Tensor:
            return torch.from_numpy(v19.read_tensor_f32(tm[name])).to(
                device=device, dtype=dt
            )

        self.embed = rd("model_weights/model.embed_tokens.weight")
        self.norm = rd("model_weights/model.norm.weight")
        self.lm_head = rd("model_weights/lm_head.weight")
        self.vocab_size, self.d_model = (
            int(self.embed.shape[0]),
            int(self.embed.shape[1]),
        )

        self.n_layers = sum(1 for k in tm if k.endswith(".self_attn.q_proj.weight"))
        self.head_dim = int(
            rd("model_weights/model.layers.0.self_attn.q_norm.weight").shape[0]
        )
        self.q_dim = int(
            rd("model_weights/model.layers.0.self_attn.q_proj.weight").shape[0]
        )
        self.kv_dim = int(
            rd("model_weights/model.layers.0.self_attn.k_proj.weight").shape[0]
        )
        self.q_heads = self.q_dim // self.head_dim
        self.kv_heads = self.kv_dim // self.head_dim

        self.ar_layers = []
        self.nar_layers = []
        for il in range(self.n_layers):
            p = f"model_weights/model.layers.{il}"
            self.ar_layers.append(
                {
                    "input_ln": rd(f"{p}.input_layernorm.weight"),
                    "post_ln": rd(f"{p}.post_attention_layernorm.weight"),
                    "q_norm": rd(f"{p}.self_attn.q_norm.weight"),
                    "k_norm": rd(f"{p}.self_attn.k_norm.weight"),
                    "q_proj": rd(f"{p}.self_attn.q_proj.weight"),
                    "k_proj": rd(f"{p}.self_attn.k_proj.weight"),
                    "v_proj": rd(f"{p}.self_attn.v_proj.weight"),
                    "o_proj": rd(f"{p}.self_attn.o_proj.weight"),
                    "gate_proj": rd(f"{p}.mlp.gate_proj.weight"),
                    "up_proj": rd(f"{p}.mlp.up_proj.weight"),
                    "down_proj": rd(f"{p}.mlp.down_proj.weight"),
                }
            )
            self.nar_layers.append(
                {
                    "input_ln": rd(f"{p}.nar_input_layernorm.weight"),
                    "pre_mlp_ln": rd(f"{p}.nar_pre_mlp_layernorm.weight"),
                    "q_norm": rd(f"{p}.nar_self_attn.q_norm.weight"),
                    "k_norm": rd(f"{p}.nar_self_attn.k_norm.weight"),
                    "q_proj": rd(f"{p}.nar_self_attn.q_proj.weight"),
                    "k_proj": rd(f"{p}.nar_self_attn.k_proj.weight"),
                    "v_proj": rd(f"{p}.nar_self_attn.v_proj.weight"),
                    "o_proj": rd(f"{p}.nar_self_attn.o_proj.weight"),
                    "gate_proj": rd(f"{p}.nar_mlp.gate_proj.weight"),
                    "up_proj": rd(f"{p}.nar_mlp.up_proj.weight"),
                    "down_proj": rd(f"{p}.nar_mlp.down_proj.weight"),
                }
            )
        self.vae2llm_w = rd("model_weights/vae2llm.weight")
        self.vae2llm_b = rd("model_weights/vae2llm.bias")
        self.llm2vae_w = rd("model_weights/llm2vae.weight")
        self.llm2vae_b = rd("model_weights/llm2vae.bias")
        self.pos_emb = rd("model_weights/latent_pos_embed.pe")
        self.time0_w = rd("model_weights/time_embedder.mlp.0.weight")
        self.time0_b = rd("model_weights/time_embedder.mlp.0.bias")
        self.time2_w = rd("model_weights/time_embedder.mlp.2.weight")
        self.time2_b = rd("model_weights/time_embedder.mlp.2.bias")

        self.vae = OobleckVAEGGUF(vae_path, device=device)

        # Precompute RoPE table up to 4096
        inv_f = 1.0 / (
            1_000_000.0
            ** (
                torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32)
                / self.head_dim
            )
        )
        ang = torch.outer(torch.arange(4096, device=device, dtype=torch.float32), inv_f)
        self.rc, self.rs = torch.cos(ang), torch.sin(ang)

        # Load backing denied_mask if available locally
        self.denied_mask = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)

    def _rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        c, s = self.rc[pos][:, None], self.rs[pos][:, None]
        xf = x.float()
        h = self.head_dim // 2
        return torch.cat(
            [xf[..., :h] * c - xf[..., h:] * s, xf[..., h:] * c + xf[..., :h] * s],
            dim=-1,
        ).to(x.dtype)

    @torch.no_grad()
    def ar_kv_full(
        self, ids: torch.Tensor, return_pre_rope: bool = False
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        B, T = ids.shape
        pos = torch.arange(T, device=self.device)[None, :]
        x = self.embed[ids]
        kv_all = []
        for l in self.ar_layers:
            h = v19.rms_norm(x, l["input_ln"])
            q = self._rope(
                v19.rms_norm(
                    F.linear(h, l["q_proj"]).view(B, T, self.q_heads, self.head_dim),
                    l["q_norm"],
                ).transpose(1, 2),
                pos,
            )
            k_pre = v19.rms_norm(
                F.linear(h, l["k_proj"]).view(B, T, self.kv_heads, self.head_dim),
                l["k_norm"],
            ).transpose(1, 2)
            k = self._rope(k_pre, pos)
            v = (
                F.linear(h, l["v_proj"])
                .view(B, T, self.kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            kv_all.append((k_pre if return_pre_rope else k, v))
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True
            )
            x = x + F.linear(
                out.transpose(1, 2).contiguous().view(B, T, self.q_dim), l["o_proj"]
            )
            h2 = v19.rms_norm(x, l["post_ln"])
            x = x + F.linear(
                F.silu(F.linear(h2, l["gate_proj"])) * F.linear(h2, l["up_proj"]),
                l["down_proj"],
            )
        return kv_all

    @torch.no_grad()
    def nar_decode_rk2(
        self,
        ar_kv: list[tuple[torch.Tensor, torch.Tensor]],
        n_frames: int,
        seed: int,
        ode_steps: int = 16,
        z_prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Flow-matching RK2 with optional RePaint latent prefix conditioning for seamless same-horn room continuity!"""
        ov = 0 if z_prefix is None else int(z_prefix.shape[1])
        tot = n_frames + ov
        ar_len = ar_kv[0][0].shape[2]
        nar_len = tot + 2
        zpad = torch.zeros((1, 1, 64), device=self.device, dtype=torch.bfloat16)
        pos_n = torch.arange(ar_len, ar_len + nar_len, device=self.device)[None, :]

        def vel(st: torch.Tensor, raw_t: float) -> torch.Tensor:
            tf = v19.timestep_features(
                v19.shifted_t_value(raw_t, 1.0), 256, self.device
            ).to(torch.bfloat16)
            th = F.linear(
                F.silu(F.linear(tf, self.time0_w, self.time0_b)),
                self.time2_w,
                self.time2_b,
            )[None, None, :]
            x = (
                F.linear(
                    torch.cat([zpad, st.to(torch.bfloat16), zpad], dim=1),
                    self.vae2llm_w,
                    self.vae2llm_b,
                )
                + th
                + self.pos_emb[:nar_len][None]
            )
            for il, l in enumerate(self.nar_layers):
                ak, av = ar_kv[il]
                h = v19.rms_norm(x, l["input_ln"])
                q = self._rope(
                    v19.rms_norm(
                        F.linear(h, l["q_proj"]).view(
                            1, nar_len, self.q_heads, self.head_dim
                        ),
                        l["q_norm"],
                    ).transpose(1, 2),
                    pos_n,
                )
                kn = self._rope(
                    v19.rms_norm(
                        F.linear(h, l["k_proj"]).view(
                            1, nar_len, self.kv_heads, self.head_dim
                        ),
                        l["k_norm"],
                    ).transpose(1, 2),
                    pos_n,
                )
                vn = (
                    F.linear(h, l["v_proj"])
                    .view(1, nar_len, self.kv_heads, self.head_dim)
                    .transpose(1, 2)
                )
                out = F.scaled_dot_product_attention(
                    q,
                    torch.cat([ak, kn], dim=2),
                    torch.cat([av, vn], dim=2),
                    is_causal=False,
                    enable_gqa=True,
                )
                x = x + F.linear(
                    out.transpose(1, 2).contiguous().view(1, nar_len, self.q_dim),
                    l["o_proj"],
                )
                h2 = v19.rms_norm(x, l["pre_mlp_ln"])
                x = x + F.linear(
                    F.silu(F.linear(h2, l["gate_proj"])) * F.linear(h2, l["up_proj"]),
                    l["down_proj"],
                )
            return F.linear(v19.rms_norm(x, self.norm), self.llm2vae_w, self.llm2vae_b)[
                :, 1 : 1 + tot, :
            ].float()

        st_main = torch.from_numpy(
            np.random.default_rng(seed)
            .standard_normal((1, n_frames, 64))
            .astype(np.float32)
        ).to(self.device)
        if ov > 0:
            eps_pre = torch.from_numpy(
                np.random.default_rng(seed + 99991)
                .standard_normal((1, ov, 64))
                .astype(np.float32)
            ).to(self.device)
            st = torch.cat([eps_pre, st_main], dim=1)
        else:
            eps_pre = None
            st = st_main
        dt = 1.0 / float(ode_steps)
        for s in range(ode_steps):
            t = 1.0 - s * dt
            if ov > 0:
                st[:, :ov, :] = (1.0 - t) * z_prefix + t * eps_pre
            v1 = vel(st, v19.logit_clamped(t))
            st_mid = st - v1 * (dt * 0.5)
            if ov > 0:
                tm = t - dt * 0.5
                st_mid[:, :ov, :] = (1.0 - tm) * z_prefix + tm * eps_pre
            v2 = vel(st_mid, v19.logit_clamped(t - dt * 0.5))
            st = st - v2 * dt
        return st[:, ov:, :]  # [1, n_frames, 64]

    @torch.no_grad()
    def sample_batch_sem(
        self,
        prompts: list[list[int]],
        n_sem: int,
        seed: int,
        temp: float = 0.88,
        *,
        pitch_bias=None,
    ) -> list[list[int]]:
        torch.manual_seed(seed)
        B = len(prompts)
        lens = [len(p) for p in prompts]
        max_p = max(lens)
        pads = [max_p - l for l in lens]
        cap = max_p + n_sem + 4
        ids_p = torch.zeros((B, max_p), device=self.device, dtype=torch.long)
        pos_p = torch.zeros((B, max_p), device=self.device, dtype=torch.long)
        for i, p in enumerate(prompts):
            ids_p[i, pads[i] :] = torch.tensor(p, device=self.device, dtype=torch.long)
            pos_p[i, pads[i] :] = torch.arange(
                len(p), device=self.device, dtype=torch.long
            )
        pads_t = torch.tensor(pads, device=self.device, dtype=torch.long)
        qi, ki = (
            torch.arange(max_p, device=self.device)[None, :, None],
            torch.arange(max_p, device=self.device)[None, None, :],
        )
        pmask = (
            ((ki <= qi) & (ki >= pads_t[:, None, None]))
            | torch.eye(max_p, device=self.device, dtype=torch.bool)[None]
        )[:, None]
        k_c = [
            torch.empty(
                (B, self.kv_heads, cap, self.head_dim),
                device=self.device,
                dtype=torch.bfloat16,
            )
            for _ in range(self.n_layers)
        ]
        v_c = [
            torch.empty(
                (B, self.kv_heads, cap, self.head_dim),
                device=self.device,
                dtype=torch.bfloat16,
            )
            for _ in range(self.n_layers)
        ]

        x = self.embed[ids_p]
        for il, l in enumerate(self.ar_layers):
            h = v19.rms_norm(x, l["input_ln"])
            q = self._rope(
                v19.rms_norm(
                    F.linear(h, l["q_proj"]).view(
                        B, max_p, self.q_heads, self.head_dim
                    ),
                    l["q_norm"],
                ).transpose(1, 2),
                pos_p,
            )
            k = self._rope(
                v19.rms_norm(
                    F.linear(h, l["k_proj"]).view(
                        B, max_p, self.kv_heads, self.head_dim
                    ),
                    l["k_norm"],
                ).transpose(1, 2),
                pos_p,
            )
            v = (
                F.linear(h, l["v_proj"])
                .view(B, max_p, self.kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            k_c[il][:, :, :max_p, :] = k
            v_c[il][:, :, :max_p, :] = v
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=pmask, enable_gqa=True
            )
            x = x + F.linear(
                out.transpose(1, 2).contiguous().view(B, max_p, self.q_dim), l["o_proj"]
            )
            h2 = v19.rms_norm(x, l["post_ln"])
            x = x + F.linear(
                F.silu(F.linear(h2, l["gate_proj"])) * F.linear(h2, l["up_proj"]),
                l["down_proj"],
            )
        lg = F.linear(v19.rms_norm(x[:, -1, :], self.norm), self.lm_head).float()

        sem_mask = torch.zeros(self.vocab_size, dtype=torch.bool, device=self.device)
        sem_mask[v19.SPEC_CODEC_OFFSET : v19.SPEC_CODEC_OFFSET + 32768] = True
        sem_mask &= ~self.denied_mask

        outs = [[] for _ in range(B)]
        cur_pos = torch.tensor(lens, device=self.device, dtype=torch.long)
        clen = max_p
        for step in range(n_sem):
            lg_m = lg.clone()
            lg_m[:, ~sem_mask] = -1e9
            for i in range(B):
                if outs[i]:
                    rec = torch.tensor(
                        outs[i][-55:], device=self.device, dtype=torch.long
                    )
                    vals = lg_m[i, rec]
                    lg_m[i, rec] = torch.where(vals > 0, vals / 1.06, vals * 1.06)
            if pitch_bias is not None:
                offset = v19.SPEC_CODEC_OFFSET
                lg_m[:, offset : offset + 32768] += pitch_bias(step)
            probs = F.softmax(lg_m / temp, dim=-1)
            sp, si = torch.sort(probs, dim=-1, descending=True)
            cs = torch.cumsum(sp, dim=-1)
            sp[(cs - sp) > 0.92] = 0.0
            sp.div_(sp.sum(dim=-1, keepdim=True).clamp_min(1e-9))
            nxt = si.gather(-1, torch.multinomial(sp, 1)).squeeze(-1)
            for i in range(B):
                outs[i].append(int(nxt[i].item()))
            xt = self.embed[nxt[:, None]]
            pt = cur_pos[:, None]
            dmask = (
                torch.arange(clen + 1, device=self.device)[None, :] >= pads_t[:, None]
            )[:, None, None, :]
            for il, l in enumerate(self.ar_layers):
                h = v19.rms_norm(xt, l["input_ln"])
                q = self._rope(
                    v19.rms_norm(
                        F.linear(h, l["q_proj"]).view(
                            B, 1, self.q_heads, self.head_dim
                        ),
                        l["q_norm"],
                    ).transpose(1, 2),
                    pt,
                )
                k = self._rope(
                    v19.rms_norm(
                        F.linear(h, l["k_proj"]).view(
                            B, 1, self.kv_heads, self.head_dim
                        ),
                        l["k_norm"],
                    ).transpose(1, 2),
                    pt,
                )
                v = (
                    F.linear(h, l["v_proj"])
                    .view(B, 1, self.kv_heads, self.head_dim)
                    .transpose(1, 2)
                )
                k_c[il][:, :, clen : clen + 1, :] = k
                v_c[il][:, :, clen : clen + 1, :] = v
                out = F.scaled_dot_product_attention(
                    q,
                    k_c[il][:, :, : clen + 1, :],
                    v_c[il][:, :, : clen + 1, :],
                    attn_mask=dmask,
                    enable_gqa=True,
                )
                xt = xt + F.linear(
                    out.transpose(1, 2).contiguous().view(B, 1, self.q_dim), l["o_proj"]
                )
                h2 = v19.rms_norm(xt, l["post_ln"])
                xt = xt + F.linear(
                    F.silu(F.linear(h2, l["gate_proj"])) * F.linear(h2, l["up_proj"]),
                    l["down_proj"],
                )
            lg = F.linear(v19.rms_norm(xt[:, -1, :], self.norm), self.lm_head).float()
            cur_pos += 1
            clen += 1
        return outs
