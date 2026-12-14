# Sax-O-Matic

![A knight playing tenor saxophone at sunset](sax-o-matic.png)

**[▶ Listen to Midnight Trails · 1:25](https://cdn.jsdelivr.net/gh/newjordan/Sax-O-Matic@main/midnight-trails.mp3)** · [Isolated tenor saxophone](https://cdn.jsdelivr.net/gh/newjordan/Sax-O-Matic@main/research/raw.wav)

**Sax-O-Matic is a version of [YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) specialized for solo tenor saxophone.** It takes a melody in ABC notation and a description of the playing style, then renders the part as a 48 kHz stereo WAV. On *Midnight Trails*, the model played the tenor. The piano, bass and drums were arranged separately.

[Written score](examples/title.abc) · [PyTorch performance](research/torch.wav) · [Research data](https://github.com/newjordan/Sax-O-Matic/tree/main/research) · [Agent instructions](inference.md)

## Midnight Trails

<a href="https://newjordan.github.io/Sax-O-Matic/midnight-trails/"><img src="docs/midnight-trails/cover.jpg" alt="Midnight Trails album cover by newjordan" width="320"></a>

**[▶ Listen to the full album](https://newjordan.github.io/Sax-O-Matic/midnight-trails/)** · 8 tracks · 9:18 · [MP3](https://newjordan.github.io/Sax-O-Matic/midnight-trails/Midnight-Trails-mp3.zip) · [FLAC](https://newjordan.github.io/Sax-O-Matic/midnight-trails/Midnight-Trails-flac.zip)

**[▶ Watch the Midnight Trails music video · 1:34](https://newjordan.github.io/Sax-O-Matic/midnight-trails/#video)**

## The compression challenge

TokenBender posed a question: could a model shrink to 10% of its original size and still perform a chosen task as well as the original? Over three weeks, [newjordan](https://github.com/newjordan) explored that question with YuE2 in two settings: continuous lo-fi music generation and solo saxophone performance. Music made it possible to listen for changes and measure them against a score or an isolated recording.

The saxophone experiments separated three questions. Could the model play without a backing band? Could it follow a written line? Which parts of the model accounted for changes in tone as it got smaller?

| Model | Core weight size | Share of original |
|---|---:|---:|
| YuE2-3B | 6.76 GiB | 100% |
| Instrumental model | 1.29 GiB | 19.1% |
| Sax-O-Matic | 0.99 GiB | 14.6% |
| Experimental compact saxophone model | 199 MiB | 2.9% |

These figures compare the generation stages only, excluding the audio decoder and runtime. The experimental model crossed the size target. The recordings here use the 0.99 GiB model. The component tests below examine how the smaller model’s sound changed.

## How the model was specialized

1. **Isolation.** Starting from M-A-P's YuE2, I used [TokenBender’s Chantless method](https://github.com/DeusExperiments/chantless) to preserve instrumental generation while suppressing singing. I separated training audio into stems and masked windows near accompaniment leakage. The solo decoder training used longer examples, fixed positional embeddings and an envelope objective to preserve dynamics.
2. **Phrasing.** I used symbolic jazz transcriptions from the Weimar Jazz Database and contrastive generated examples. The final adaptation changed scales and norms in autoregressive layers 12–27. The non-autoregressive stage stayed byte-identical in that step; the check confirmed that 2,207 neurons still had both weight rows zeroed. See the [adaptation receipt](research/adaptation.json).
3. **Control.** I separated composition from rendering. An agent can change the ABC, style, random seed or token budget, generate a take, and read machine-verifiable artifacts. The supplied runner samples at fixed length and decodes with 16 midpoint steps. At 25 tokens/s, 1,373 tokens target 54.92 s. Longer budgets do not guarantee a musical ending.

## Isolation and compression tests

**Solo isolation.** The same 12 held-out prompts were run before and after saxophone training. The automated detector classified **3 of 12** baseline takes and **10 of 12** specialized takes as clean solos. It checked instrument identity and leakage from other stems. The median target-to-unwanted signal ratio rose from 7.57 to 25.62 dB. [Paired measurements](https://github.com/newjordan/Sax-O-Matic/blob/main/research/isolation.csv) · [Zeroed neurons by layer](https://github.com/newjordan/Sax-O-Matic/blob/main/research/zeroed.json)

**Tone at 199 MiB.** The compact model sounded hollow. To isolate the cause, the experiment swapped three components between the larger and smaller saxophone models: audio tokens, autoregressive hidden states and the non-autoregressive stage. Eight combinations across 12 prompts produced 96 renders.

Replacing just the compact model’s audio tokens with the larger model’s tokens reduced the mean absolute difference from **4.39 to 1.19 dB** across five frequency bands. That comparison measures spectral similarity to the larger model. It identifies the token stream as a useful place to focus further compression work. [All eight combinations](https://github.com/newjordan/Sax-O-Matic/blob/main/research/swaps.json)

## Following the score on *Midnight Trails*

| Renderer · RTX 3090 | Audio | Wall time | Fixed clock: class / exact | Fitted clock: class / exact |
|---|---:|---:|---:|---:|
| Included PyTorch runner | 54.92 s | 40.44 s | 30 / 30 | 57 / 55 |
| Album session, separate native runtime | 54.92 s | 9.24 s | 12 / 10 | 59 / 58 |

Each count is out of **61 written notes**. [Pitch measurements](research/results.json). The PyTorch observation includes model load through WAV and token export; peak PyTorch allocation was 9,038,339,584 bytes. The native timing is a historical subprocess measurement, not the speed of the included code. The album session used variable-length sampling and selected one of [six draws](research/native_trials.json); the PyTorch example uses its token count and seed, not the native sampler. No claim of identical samples across backends or hardware. [PyTorch receipt](research/torch.json) · [Native receipt](research/job.json) (`4.abc` is included as `title.abc`).

**Why report two clocks?** The fixed test uses 70 BPM and zero shift. The fitted diagnostic searches 65 to <75 BPM and −1.40 to +1.80 s for one global alignment per take; no waveform is edited. Nine pitch probes cover the middle 44% of each note; a majority must match. Class ignores octave; exact uses MIDI pitch. The fit maximizes mean support weighted 58% class and 42% exact. It uses the target score, so these are descriptive measurements on one composition, not held-out accuracy or a listening test. Bends, vibrato, drift and octave tracking can affect both. The next experiment is to separate timing from register on unseen scores with matched sampling budgets.

## Model files

| File group | Size | Contents |
|---|---:|---|
| Core GGUF | 1,064,226,816 bytes | 2,287,982,656 stored tensor elements; mixed IQ3, Q4, Q8, BF16 and F16 despite the legacy `q8_0` filename |
| VAE GGUF | 265,218,656 bytes | 132,581,248 FP16 elements |
| Core + VAE + sidecars | 1.238 GiB | Includes the compact 7,168-entry text vocabulary |

## Reproduce the pitch test

To check the pitch measurements without model weights or a GPU, install FFmpeg and run:

```sh
python -m pip install numpy
python evaluate.py research/raw.wav research/torch.wav
```

## Generate a take

The [Python runner](render.py) requires a CUDA GPU with BF16 support. The example used an RTX 3090 on Linux with PyTorch 2.12.0+cu130.

The weights are hosted separately on [Hugging Face](https://huggingface.co/Frosty40/Sax-O-Matic). Access to that repository is required for generation. With the Hugging Face CLI and Python 3.12 installed, run from this directory:

```sh
hf download Frosty40/Sax-O-Matic --revision aa771933d721d5dd93a2ea9913a6e08fea144e9e --include 'model/*' --local-dir .
sha256sum -c research/model.sha256
python -m pip install -r requirements.txt
python render.py examples/request.json runs/001
```

## Attribution and use

Noncommercial research. Modified weights under [CC BY-NC 4.0](LICENSE). Original models: M-A-P [YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) and [YuE2-Vae](https://huggingface.co/m-a-p/YuE2-Vae). [Upstream notices snapshot](https://huggingface.co/m-a-p/YuE2-3B/tree/8f24312f187763b9854adeec87e437e2b03bbff1); exact original training revision not recorded. See [third-party notices](THIRD_PARTY_NOTICES.md). The weight license does not grant rights to third-party scores, performances or software. [Weimar Jazz Database](https://jazzomat.hfm-weimar.de/) · [related YuE2 experiments](https://github.com/newjordan/YUE2_chantless_1.3B).

Special thanks to **[TokenBender](https://github.com/DeusExperiments/chantless)** for Chantless and **[Modal](https://modal.com)** for GPU infrastructure used in the wider research. The measurements here were made locally.
