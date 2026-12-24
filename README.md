# GPT-engineering


 ⚠️❗**WORK IN PROGRESS** ⚠️❗

NOTICE: There are many problems with this repo, but they are in the process of being improved. Thank you for your understanding!
#
A compact PyTorch implementation for learning how a decoder-only transformer is trained and used for text generation. The project implements:

- GPT-2-compatible byte-pair encoding
- Causal self-attention and multi-head attention
- A simple transformer language model
- Next-token prediction training
- Temperature-controlled, top-k text generation

This repository is intended as an educational AI research project rather than a production-ready LLM.

## Features

- Prepares raw `.txt` data using the GPT-2 tokenizer
- Uses a 90/10 train-validation split
- Implements a four-layer, four-head transformer
- Tracks training and validation loss
- Generates text from a saved model
- Produces a loss curve with Matplotlib
- Uses a tkinter file picker for a graphical workflow

## Repository structure

```text
LLMproject/
├── bpe.py        # Convert a text file into GPT-2 tokens
├── train.py      # Train the transformer and save its weights
├── generate.py   # Load trained weights and generate text
└── README.md
```

## Requirements

Python 3.9 or newer is recommended.

```bash
pip install torch transformers tiktoken matplotlib
```

Optional GPU support requires a CUDA-compatible PyTorch installation.

## Quick start

### 1. Prepare text data

Place a `.txt` dataset in an accessible location, then run:

```bash
python bpe.py
```

Select the text file in the file dialog. The script will create:

```text
<data-file>.txt-bpe-tokenized.pt
```

It reports both character count and GPT-2 token count.

### 2. Train the model

```bash
python train.py
```

Select the tokenized `.pt` file. The script trains for 1000 iterations and writes:

```text
<data-file>.txt-bpe-tokenized.pt.pth
<data-file>.txt-bpe-tokenized.pt_loss_curve.png
```

Default model configuration:

| Setting | Value |
|---|---:|
| Context length | 128 tokens |
| Embedding size | 128 |
| Attention heads | 4 |
| Transformer layers | 4 |
| Vocabulary size | 50,257 |
| Batch size | 32 |
| Learning rate | `3e-4` |
| Training iterations | 1,000 |

The script also automatically reduces the context length for very small datasets.

### 3. Generate text

```bash
python generate.py
```

Enter a prompt, select the generated `.pth` weights, and the model will produce 100 new tokens.

Generation uses:

- Temperature: `0.7`
- Top-k filtering: `40` tokens
- GPU acceleration when CUDA is available

## How it works

### Tokenization

`bpe.py` loads text and converts it to GPT-2 token IDs using `tiktoken`.

```python
encoding = tiktoken.encoding_for_model("gpt2")
ids = encoding.encode(raw_text)
```

The resulting one-dimensional PyTorch tensor is passed to the training script.

### Training data

`train.py` creates input-target pairs by shifting the token sequence by one position:

```text
Input:  [token 1, token 2, token 3]
Target: [token 2, token 3, token 4]
```

This teaches the model to predict each next token from the preceding context.

The code reserves 90% of the data for training and 10% for validation.

### Transformer architecture

Each transformer block contains:

1. Pre-normalized causal self-attention
2. A residual connection
3. Pre-normalized feed-forward network
4. A second residual connection

The model combines learned token embeddings with position embeddings, processes the sequence through four transformer blocks, and outputs a probability distribution over the GPT-2 vocabulary.

### Generation

`generate.py` repeatedly:

1. Reads the latest context
2. Computes logits for the next token
3. Applies temperature scaling
4. Restricts sampling to the 40 most likely tokens
5. Samples one token
6. Appends it to the context

## Limitations

- The implementation does not include dropout or standard GPT-2 weight initialization
- Residual projections and feed-forward dimensions are basic compared with modern architectures
- Token IDs are compatible with GPT-2, but the model weights are trained from scratch
- Generation quality depends heavily on dataset size and training iterations
- Small text datasets may produce simple or repetitive output
- A bug currently exists in `train.py`: `LanguageModel.forward` accepts `sidx` but references `idx`
- The tokenizer is labeled as GPT-2 in `bpe.py`, while a Transformers call uses `GPT2Tokenizer`


## Acknowledgments

Built as an educational experiment in implementing and training a transformer language model with PyTorch.
