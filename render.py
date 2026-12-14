"""One validated JSON request -> dry WAV, semantic token IDs, JSON receipt."""

import argparse, hashlib, json, sys, time, wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def render(request, out):
    spec = json.loads(request.read_text())
    keys = {"score", "style", "seed", "tokens"}
    if not isinstance(spec, dict) or set(spec) != keys:
        raise ValueError("Expected keys: " + ", ".join(sorted(keys)))
    if not all(type(spec[k]) is int for k in ("seed", "tokens")) or not (
        0 <= spec["seed"] < 2**31 and 100 <= spec["tokens"] <= 1600
    ):
        raise ValueError("Invalid seed or token count")
    if (
        not isinstance(spec["style"], str)
        or not spec["style"].strip()
        or len(spec["style"]) > 1024
    ):
        raise ValueError("Invalid style")
    score = (request.parent / spec["score"]).resolve()
    if (
        not score.is_relative_to(request.parent)
        or score.suffix != ".abc"
        or not 0 < score.stat().st_size <= 4096
    ):
        raise ValueError("Expected local .abc file <=4096 bytes")
    abc = score.read_text()
    if not all(s in abc for s in ("X:", "K:", "V: Ins", "|")):
        raise ValueError("Missing ABC headers or bars")
    out.mkdir(parents=True, exist_ok=False)
    import torch, numpy as np
    from tenor import (
        UniversalYuE2Player,
        SPEC_CODEC_OFFSET,
        SPEC_ABC_END,
        SPEC_MUSIC_START,
        SPEC_MUSIC_END,
    )

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires CUDA with BF16 support")
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(4)
    with torch.inference_mode():
        player = UniversalYuE2Player(ROOT / "model")
        tok = player.tok
        prompt = (
            tok.encode_prompt(
                spec["style"], "[Instrumental]\n\n[Instrumental]\n\n[Instrumental]\n"
            )
            + tok.encode_text(abc)
            + [SPEC_ABC_END, SPEC_MUSIC_START]
        )
        n = spec["tokens"]
        seed = spec["seed"]
        if len(prompt) + 2 * n + 4 > 4096:
            raise ValueError("Reduce score length or token count")
        sem = player.sample_batch_sem([prompt], n, seed)[0]
        kv = player.ar_kv_full(
            torch.tensor([prompt + sem + [SPEC_MUSIC_END]], device="cuda")
        )
        z = player.nar_decode_rk2(kv, n, seed, ode_steps=16)
        x = player.vae.decode(z)[0].float().cpu().numpy().T
    if (
        not np.isfinite(x).all()
        or x.shape[1] != 2
        or x.std() < 1e-6
        or abs(len(x) / 48000 - n / 25) > 0.05
    ):
        raise ValueError("Invalid audio")
    wav = out / "raw.wav"
    tokens = out / "semantic.json"
    with wave.open(str(wav), "wb") as w:
        w.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    tokens.write_text(json.dumps([v - SPEC_CODEC_OFFSET for v in sem]))
    return dict(
        ok=True,
        request=spec,
        score_sha256=sha(score),
        wav=str(wav),
        wav_sha256=sha(wav),
        semantic_sha256=sha(tokens),
        seconds=len(x) / 48000,
        wall_s=round(time.monotonic() - start, 3),
        gpu=torch.cuda.get_device_name(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        clamped_samples=int((abs(x) > 1).sum()),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("request", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    try:
        result = render(a.request.resolve(), a.out.resolve())
        (a.out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=str(exc))), file=sys.stderr)
        sys.exit(1)
