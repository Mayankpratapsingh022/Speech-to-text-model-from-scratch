# Speech to Text Transformer from Scratch

![Full Architecture](assets/16-full-stt-architecture.gif)

A Transformer-based speech-to-text model built from scratch in PyTorch. Raw audio waveforms go in, text transcriptions come out. No pre-trained models, no external APIs. Every component is written and trained from zero.

For a detailed walkthrough of the architecture and the reasoning behind each component, read the [blog post](https://blogs.mayankpratapsingh.in/chapters/speech-to-text-from-scratch).

## The problem with raw audio

Audio at 16kHz is a long sequence. A 7-second clip has 112,000 samples. Self-attention on that would need a 112k × 112k matrix, which is 12.5 billion values. That's not going to work.

![Attention scaling problem](assets/12-attention-112000-grid.png)

So the model compresses the audio first with convolutions, then runs attention on the shorter sequence.

## Architecture

```mermaid
graph TD
    A["Raw Audio <br/> (B, T) at 16kHz"] --> B["Unsqueeze <br/> (B, 1, T)"]
    B --> C["Conv Downsampling <br/> ~32x reduction <br/> (B, T', D)"]
    C --> D["Transformer Encoder <br/> 6 layers, 4 heads <br/> (B, T', D)"]
    D --> E["Residual VQ <br/> 4 codebooks × 1024 <br/> (B, T', D)"]
    E --> F["Linear + log_softmax <br/> (B, T', vocab)"]
    F --> G["Text Output"]

    style A fill:#4a9eff,stroke:#2980b9,color:#fff
    style C fill:#2ecc71,stroke:#27ae60,color:#fff
    style D fill:#e74c3c,stroke:#c0392b,color:#fff
    style E fill:#f39c12,stroke:#e67e22,color:#fff
    style F fill:#9b59b6,stroke:#8e44ad,color:#fff
    style G fill:#4a9eff,stroke:#2980b9,color:#fff
```

![Conv Downsampling](assets/14-conv-stride-downsampling.gif)

**Convolutional Downsampling** shrinks the sequence from ~112k to ~3,500 time steps using strided convolutions. Mean pooling gives 2x reduction, then four residual blocks each with stride 2 give another 16x. That's 32x total. Each block also extracts local features from the raw waveform through learned filters.

**Transformer Encoder** applies self-attention over the downsampled features so each position can attend to the full sequence. 6 layers with 4 attention heads, sinusoidal positional encoding, pre-norm residual connections, and GELU activations in the feed-forward blocks.

![RVQ Architecture](assets/20-rvq-architecture.gif)

**Residual Vector Quantizer** snaps continuous representations to discrete codebook entries. Vanilla VQ loses information because you're mapping to a single nearest neighbor. RVQ fixes this by quantizing with the first codebook, computing the residual error, then quantizing that error with a second codebook. Repeat for 4 codebooks. Each one captures finer details the previous ones missed.

**CTC Loss** handles the mismatch between thousands of audio frames and a few dozen characters of text. It considers all possible alignments between the output sequence and the target transcript, so you don't need frame-level labels. During decoding, repeated characters collapse and blank tokens get removed.

![CTC alignment paths](assets/23-ctc-dynamic-programming-graph.gif)

## Tokenizer

Character-level with 28 tokens: A through Z, a space, and a CTC blank token. Small vocabulary, no out-of-vocabulary problems, and pairs naturally with CTC since CTC predicts one character per time step.

## Training results

I trained on the [LJ Speech dataset](https://keithito.com/LJ-Speech-Dataset/) on an A100 GPU (via [RunPod](https://www.runpod.io/)).

Training on the full 13,100 clips for 3 hours produced garbage. A basic Transformer STT from scratch needs way more compute for that much data.

Cutting down to 200 clips and letting the model overfit gave recognizable transcriptions after about 2 hours. It memorized those clips, which is the point. The goal here is understanding how the pieces fit together, not building a production system.

![Results on reduced dataset](assets/34-good-results-reduced-dataset.png)

The loss combines CTC loss with VQ loss. VQ loss uses a warmup schedule (starts at weight 10.0, linearly decays to 0.5 over 1,000 steps) to let the codebooks stabilize before CTC takes over.

## Getting started

```bash
git clone https://github.com/Mayankpratapsingh022/Speech-to-text-model-from-scratch.git
cd Speech-to-text-model-from-scratch
```

Install ffmpeg and Python dependencies:

```bash
apt-get update && apt-get install -y ffmpeg
pip install -r requirements.txt
```

For a quick sanity check, enable overfit mode in `config.py`:

```python
OVERFIT_MODE = True
OVERFIT_NUM_EXAMPLES = 10
```

Then run:

```bash
python main.py
tensorboard --logdir runs/
```

The training loop prints ground truth vs predicted transcriptions at the end of each epoch.

## Project structure

```
├── main.py                # Entry point
├── config.py              # Hyperparameters and paths
├── train.py               # Training loop and evaluation
├── transcribe.py          # Full model assembly
├── downsampling.py        # Conv downsampling network
├── transformer.py         # Transformer encoder + positional encoding
├── vector_quantizer.py    # Vector Quantizer module
├── rvq.py                 # Residual Vector Quantizer
├── dataset.py             # Dataset loading and collation
├── tokenizer.py           # Character tokenizer
├── ctc_utils.py           # CTC loss and greedy decoding
└── requirements.txt
```

## Configuration

Key hyperparameters in `config.py`:

```python
SAMPLE_RATE = 16000
BATCH_SIZE = 32
NUM_EPOCHS = 1000
LEARNING_RATE = 0.0005

EMBEDDING_DIM = 32
STRIDES = (2, 2, 2, 2)
NUM_HEADS = 4
NUM_LAYERS = 6

CODEBOOK_SIZE = 1024
NUM_CODEBOOKS = 4
COMMITMENT_COST = 0.25
```

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017)
- [CTC Loss](https://www.cs.toronto.edu/~graves/icml_2006.pdf) (Graves et al., 2006)
- [VQ-VAE](https://arxiv.org/abs/1711.00937) (van den Oord et al., 2017)
- [SoundStream](https://arxiv.org/abs/2107.03312) (Zeghidour et al., 2021) introduces RVQ for audio
- [wav2vec 2.0](https://arxiv.org/abs/2006.11477) (Baevski et al., 2020)
- [Whisper](https://openai.com/research/whisper) (Radford et al., 2022)
- [DeepSpeech 2](https://arxiv.org/abs/1512.02595) (Amodei et al., 2015)
- [LJ Speech Dataset](https://keithito.com/LJ-Speech-Dataset/)
