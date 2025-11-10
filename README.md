# nanoGPT — Character-level GPT (tiny_shakespeare)

A small character-based GPT implementation trained on the tiny_shakespeare dataset.  
This repository follows very closely the lecture and code walkthrough by Andrej Karpathy: https://www.youtube.com/watch?v=kCc8FmEb1nY

Overview
- Character-level language model using a small Transformer (Bigram + stacked Transformer blocks).
- Trained on the tiny_shakespeare text (input.txt).
- Meant for educational purposes and experiments — compact and easy to modify.

Requirements
- Install Python dependencies:
  pip install -r requirements.txt

Files
- bigram.py — main training and generation script (defines model, training loop, and text generation).
- input.txt — training data (tiny_shakespeare).
- investigate.ipynb — small notebook for experiments.
- requirements.txt — Python package dependencies.

Quickstart — train & generate
1. Prepare data:
   - Ensure `input.txt` contains the training text (tiny_shakespeare).
2. Train:
   - python bigram.py
   The script runs training loops and prints periodic train/validation losses.
3. Generate:
   - At the end of training the script generates sample text and prints it to stdout.
   - You can also import the model and call `model.generate(...)` programmatically.

Notes on implementation
- Tokens are characters (vocabulary = unique characters in input).
- Embeddings: token + positional embeddings.
- Architecture: token embedding -> stacked Transformer Blocks -> final linear head to logits.
- Loss: CrossEntropyLoss over flattened (B*T, C) logits/targets.
- Indices are represented as torch.long (int64) because embedding layers and loss functions expect integer index tensors.

Key hyperparameters (as used in bigram.py).  These give recognisable Shakespeare babble but needs a GPU to train.  You could train on CPU by drastically lowering these parameters.
- batch_size = 64
- block_size = 258
- n_embed = 384
- n_heads = 6
- n_layers = 6
- learning_rate = 3e-4
- dropout_rate = 0.2

Attribution
- Implementation and experiment is based on Andrej Karpathy's lecture: https://www.youtube.com/watch?v=kCc8FmEb1nY with his code available on github https://github.com/karpathy/nanoGPT

License
- This repo is provided for educational use.
