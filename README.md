# Data Selection

Deep learning trains on random minibatches. Simple curricula like easy-to-hard haven't
worked. The question for this trial: can we do better? Can we *learn* the data selection
strategy?

You have one week.

## The setup

This repo is the tiny track of the NanoGPT Slowrun benchmark, adjusted for fast iteration:

- **One epoch, fixed.** Training is a single pass over the token budget. This is
  deliberate and there is no epoch flag. The whole point is to work in the one-epoch
  setting, where every token is seen once and choosing *which* tokens is the only lever.
- **300M token pool, 100M token training run.** `prepare_data.py` pulls the first 300M
  tokens of FineWeb that are not in the validation set. A run still trains on 100M
  tokens. The extra 200M is your room for data selection. [NOTE: don't work on simple data filtering approaches; those are good as baselines but not interesting]
- **Model size is fixed.** Don't change `--n_layer`, `--n_embd`, or `--n_head`.

Validation is bits-per-byte and cross-entropy on a held-out 10M tokens.

## The baseline

Running `train.py` with no arguments reproduces:

| | |
|---|---|
| val loss | **3.7343** |
| val bits-per-byte | **1.2135** |
| wall clock | ~1.6 min on 8×H100 |

For this particular setup the hyperparameters are more or less tuned already, so there is
little to gain from sweeping them. Spend the week on data selection instead.

You may of course change them if your method needs it. If you do, report the baseline at
the *same* settings. A selection win that turns out to be a learning rate win is the main
way this goes wrong, and it's the first thing we'll look for.

## The task

How do we do better than random selection? The strategy is up to you. Gradient alignment,
metagradient descent, a learned curriculum, or something we haven't thought of.

Two papers for ideas, but absolutely feel free to go beyond these:

- [OPUS: Towards Efficient and Principled Data Selection in Large Language Model
  Pre-training in Every Iteration](https://arxiv.org/abs/2602.05400), data selection in
  optimizer-induced update space
- [Optimizing ML Training with Metagradient Descent](https://arxiv.org/abs/2503.13751)

**List the works your ideas come from.** Coming up with something yourself is valued;
otherwise we appreciate honesty.

Whatever you do, keep the token budget honest: **a run sees 100M training tokens.** If
your method costs extra forward or backward passes, say so in the writeup and report the
cost.

## How we judge

**Interestingness of ideas.** Forget the one-week constraint for a moment. If you had a
few months, what would you work on? We want ambitious ideas for data selection (noble or
not).

**What you get working in a week.** Gradient alignment, metagradient descent, a curriculum
that actually helps, whatever. A clean negative result with a clear explanation beats a
noisy positive one.

## Deliverables

1. **Code.** Keep it super minimal. No AI slop, no need for polishing either.
2. **Short writeup** of what worked, what didn't, and what you'd do with a lot more time.

## Running it

Requires an 8×H100 node. Flash Attention 3 is used on Hopper; elsewhere it falls back to
PyTorch SDPA and will be slow. The fused fp8 cross-entropy kernel in `cuda_kernels.py`
compiles at import time and needs a recent CUDA toolkit.

```bash
pip install -r requirements.txt

# ~300M + 10M tokens; ~2.5 min, writes ~620MB to fineweb_data/
python prepare_data.py

# baseline: 1 epoch over the first 100M tokens of the pool; ~1.6 min on 8xH100
torchrun --standalone --nproc_per_node=8 train.py
```

Let us know if you have any questions.
