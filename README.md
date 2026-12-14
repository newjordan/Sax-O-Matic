# Sax-O-Matic

![A knight playing tenor saxophone at sunset](sax-o-matic.png)

**[▶ Listen to Midnight Trails · 1:25](https://cdn.jsdelivr.net/gh/newjordan/Sax-O-Matic@main/midnight-trails.mp3)** · [Isolated tenor saxophone](https://cdn.jsdelivr.net/gh/newjordan/Sax-O-Matic@main/research/raw.wav)

Sax-O-Matic is a version of [YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) specialized for solo tenor saxophone. It uses [TokenBender’s Chantless method](https://github.com/DeusExperiments/chantless) to suppress vocals.

The model takes a melody in ABC notation and a text description of the playing style. The included Python runner saves the performance as a 48 kHz stereo WAV file. A random seed controls variation between takes, and the token count sets the duration at 25 tokens per second.

The model, audio decoder and tokenizer total 1.24 GiB. The [Python runner](render.py) requires a CUDA GPU with BF16 support.

[Example score](examples/title.abc) · [Sample performance](research/torch.wav) · [Inference instructions](inference.md)

The model weights are licensed under [CC BY-NC 4.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md).

## Research data

The [research folder](research/) contains measured neuron indices, results for 12 paired isolation tests, a component swap experiment, six generation trials and two isolated performances of the same [score](examples/title.abc).

To check the pitch measurements without model weights or a GPU, install FFmpeg and run:

```sh
python -m pip install numpy
python evaluate.py research/raw.wav research/torch.wav
```

## Generate a take

The weights are hosted separately on [Hugging Face](https://huggingface.co/Frosty40/Sax-O-Matic). Access to that repository is required for generation. With the Hugging Face CLI and Python 3.12 installed, run from this directory:

```sh
hf download Frosty40/Sax-O-Matic --revision aa771933d721d5dd93a2ea9913a6e08fea144e9e --include 'model/*' --local-dir .
sha256sum -c research/model.sha256
python -m pip install -r requirements.txt
python render.py examples/request.json runs/001
```
