# Local research job contract

Run `python render.py examples/request.json runs/001` from the repository root after downloading the model. Use a new output directory for each attempt. No shell interpolation of request data. Run untrusted inputs in an isolated workspace with a timeout and GPU quota.

- Request: exactly four fields. `score`: local `.abc` under the request directory, ≤4 KiB. Preserve the example's two voices, four-bar groups, 1/32 units and section header. `style`: nonblank string ≤1,024 characters. `seed`: integer 0–2147483647. `tokens`: integer 100–1600, about 25 per second. Prompt and audio must also fit the positional budget. ABC header checks are not a full music parser.
- Success: exit 0, one JSON object on stdout and the same fields in `receipt.json`. `raw.wav` is stereo 48 kHz PCM16; `semantic.json` is a list of zero-based code IDs. Record checkpoint revision, hashes, seed, wall time, peak allocated GPU bytes and clamped samples. A successful decode is not a musical pass.
- Runtime or validation error: nonzero exit, JSON diagnostic on stderr. Preserve partial directories; never pass a previous output path as a retry target. CLI syntax errors use argparse. Do not loop indefinitely.
- Example ablation: change only `seed`, keep every take, evaluate all `raw.wav` files with `python evaluate.py ...`. It emits JSON keyed by input path. Only the supplied title score matches `examples/notes.json` (onset, duration in 32nd notes, MIDI). Do not use those labels for a new score. Report fixed and fitted timing separately, including unsuccessful trials.
