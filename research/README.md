# Sax-O-Matic research data

## Isolation and adaptation

[Isolation measurements](isolation.csv) pair 12 held-out prompts before and after specialization. The stem-based detector classified 3 of 12 baseline renders and 10 of 12 specialized renders as clean solos. The signal ratio compares the target stem with unwanted stems in dB. The classification also uses instrument and leakage checks. These are automated estimates, not listener ratings.

[Zeroed neurons](zeroed.json) lists 2,207 unit indices by layer (20–27). [Adaptation measurements](adaptation.json) record validation metrics at different adjustment strengths and the check that the non-autoregressive weights were unchanged during this step.

## Component swaps

[Component errors](swaps.json) cover 12 prompts for each of eight combinations of audio tokens, hidden states and decoder stage, in that order. `big` and `small` refer to the larger saxophone model and the experimental compact model. `per` lists mean absolute differences in dB from the all-large reference for each prompt. `mae` averages across prompts and five bands with edges at 80, 220, 550, 1200, 3500 and 12000 Hz. This measures spectral differences, not musical quality.

## Midnight Trails title track

| Render | Audio | Run record | Semantic tokens |
|---|---|---|---|
| Native album session | [WAV](raw.wav) | [Settings](job.json) | [IDs](semantic.json) |
| PyTorch | [WAV](torch.wav) | [Settings](torch.json) | [IDs](torch_tokens.json) |

The native take was selected from [six trials](native_trials.json). The score called `4.abc` in its run record is [title.abc](../examples/title.abc). The PyTorch runner uses the same seed and token count with a different sampler.

[Pitch results](results.json) compare 61 notes on a fixed clock at 70 BPM and after fitting one tempo and offset per take. `exact` counts matches including octave. `hits` ignores octave. Each note requires five of nine pitch probes to match. The labels in [notes.json](../examples/notes.json) are onset and duration in 32nd notes followed by MIDI pitch. The evaluation applies only to this score.
