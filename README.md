[README.md](https://github.com/user-attachments/files/36245040/README.md)
# Tiny LLM from scratch

A small GPT-style language model (~0.8M parameters) written in plain PyTorch. It learns to predict the next character, which is the same core idea behind ChatGPT and Claude, just at toy scale.

## Files

- `model.py`: the transformer (attention, MLP blocks, generation loop)
- `train.py`: training loop (AdamW, warmup + cosine learning rate)
- `generate.py`: sample text from a trained model
- `data.txt`: training text (Tiny Shakespeare, ~1.1 MB)

## Run it

```bash
pip install -r requirements.txt
python train.py                      # ~15 min on a 2-core CPU, much faster on a GPU
python generate.py --prompt "ROMEO:" --tokens 400
```

Training prints train/val loss. Rough guide on the default data: ~4.2 at the start, ~2.2 after 400 steps, and around 1.6-1.7 after 3000 steps, where the output starts to look like real (nonsensical) Shakespeare.

## Make it yours

- Train on your own text: `python train.py --data mytext.txt` (more text is better; a few MB is a good start).
- Bigger model: `--layers 6 --embd 256 --heads 8` (needs a GPU to be practical).
- Sampling: `--temperature 0.5` for safer text, `1.0` for wilder text.

## What this is and isn't

It's a real language model trained with the real algorithm, but it only knows the text you give it, works one character at a time, and can't follow instructions or answer questions. Modern chat LLMs are this same recipe scaled up by roughly a million times, with subword tokens, trillions of words of data, and extra training to make them follow instructions.
