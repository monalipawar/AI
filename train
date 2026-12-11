"""Train the tiny GPT on any plain-text file.

    python train.py                       # uses data.txt, ~15 min on a laptop CPU
    python train.py --data mytext.txt --steps 5000
"""

import argparse
import math
import time
from dataclasses import asdict

import torch

from model import GPT, GPTConfig

p = argparse.ArgumentParser()
p.add_argument("--data", default="data.txt")
p.add_argument("--out", default="model.pt")
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--block", type=int, default=128)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--embd", type=int, default=128)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--seed", type=int, default=1337)
args = p.parse_args()

torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- data: character-level tokenizer ------------------------------------
text = open(args.data, encoding="utf-8").read()
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
print(f"{len(text):,} characters, vocab size {len(chars)}, device {device}")


def get_batch(src):
    ix = torch.randint(len(src) - args.block - 1, (args.batch,))
    x = torch.stack([src[i:i + args.block] for i in ix])
    y = torch.stack([src[i + 1:i + args.block + 1] for i in ix])   # next-char targets
    return x.to(device), y.to(device)


# ---- model ----------------------------------------------------------------
cfg = GPTConfig(vocab_size=len(chars), block_size=args.block, n_layer=args.layers,
                n_head=args.heads, n_embd=args.embd)
model = GPT(cfg).to(device)
print(f"model parameters: {model.num_params():,}")
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)


def lr_at(step, warmup=100):
    if step < warmup:
        return args.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, args.steps - warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def eval_loss():
    model.eval()
    out = {}
    for name, src in (("train", train_data), ("val", val_data)):
        losses = [model(*get_batch(src))[1].item() for _ in range(20)]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def save():
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "chars": chars}, args.out)


# ---- training loop --------------------------------------------------------
t0 = time.time()
for step in range(args.steps + 1):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    if step % args.eval_every == 0 or step == args.steps:
        l = eval_loss()
        print(f"step {step:5d} | train loss {l['train']:.3f} | val loss {l['val']:.3f} "
              f"| {time.time() - t0:.0f}s", flush=True)
        save()
    if step == args.steps:
        break
    x, y = get_batch(train_data)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

print(f"saved {args.out}")
