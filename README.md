# jepa-from-scratch

A small I-JEPA in plain PyTorch, made to be read, run and broken.

JEPA (Joint-Embedding Predictive Architecture) is Yann LeCun's idea for learning without labels: hide part of an image,
and predict what the hidden part *means* rather than its pixels. This repo trains one from zero, shows you whether it is
really learning, and lets you watch it fail.

<img src="results/figures/demo.png" width="760" alt="Ten pictures, each with the five that look most alike to the model. Before training they are a random mix. After training most are the same kind of thing: cars with cars, frogs with frogs, ships with ships.">

*Each picture on the left, and the five that look most alike to the model. This is what `python demo.py` draws.*

**After 200 epochs on CIFAR-10 without a single label, it gets 74.6% right** (k-NN accuracy). The same network untrained
gets 31.6%, and raw pixels 45.7%. The story behind it:
[I trained my own JEPA](https://hardikpachgade.in/research/jepa/).

## Try it

You need Python 3.10 or newer. The first three steps don't need a graphics card.

```bash
git clone https://github.com/pachgadehardik/jepa-from-scratch
cd jepa-from-scratch
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 1. See what a trained model knows

```bash
python demo.py
```

The first time, it downloads the trained model (21 MB) and CIFAR-10 (170 MB, a few minutes). Then it takes under a minute and
saves the picture above as `demo.png`.

Try your own photo, as JPG or PNG: `python demo.py --image my_photo.jpg`. The model has only ever seen tiny pictures of
airplanes, cars, birds, cats, deer, dogs, frogs, horses, ships and trucks, so give it one of those, whole and in the middle.
It's easily fooled: to this model, a close-up of an owl looks like a cat.

### 2. Train a tiny one on your laptop

About 10 minutes on the CPU, with images it draws itself:

```bash
python train.py --config configs/shapes_cpu.yaml
```

### 3. Make it collapse

JEPA can cheat: if every picture gets the same numbers, every guess is right.

![In a healthy model, boats, trees and cars each have their own area. In a collapsed one they all sit on one spot](docs/collapse.svg)

This run lets the model train its own answer key, so it finds that cheat. About 5 minutes.
Then put both runs side by side:

```bash
python train.py --config configs/shapes_cpu.yaml --set target_mode=online_grad optim.epochs=10 out_dir=runs/collapse
python plot.py runs/shapes_cpu runs/collapse --names healthy collapsed
```

![The healthy run keeps its spread. The collapsed run has a perfect loss of zero and no spread left.](results/figures/shapes_collapse.png)

**The collapsed run has the perfect loss: zero.** That's the most useful thing to know about JEPA: the loss can't tell you
whether it works.

### 4. Train on real images

The published run took about 3 minutes per epoch on a MacBook Pro (M3 Pro, PyTorch 2.5), so 10 hours in all. A short test
with PyTorch 2.16 needed only about 1 minute per epoch. It also runs on a 6 GB graphics card.

```bash
python train.py --config configs/cifar10_vit_tiny.yaml --resume runs/cifar10_state
python eval.py --ckpt runs/cifar10_vit_tiny/ckpt.pt                  # the trained model
python eval.py --ckpt runs/cifar10_vit_tiny/ckpt.pt --random-init    # the same network, untrained
python eval.py --ckpt runs/cifar10_vit_tiny/ckpt.pt --pixels         # no network at all
```

You can stop it at any time: run the same `train.py` command again and it continues after the last finished epoch.

<details>
<summary>Notes for your graphics card</summary>

- **NVIDIA on Windows:** `pip` installs PyTorch without GPU support there. Get the right command from
  [pytorch.org](https://pytorch.org/get-started/locally/).
- **GTX 10 series and older:** add `--set amp=false`. These cards don't have bf16, and it's faster without.
- **Mac:** the GPU is used by itself.
- **Out of memory:** add `--set optim.batch_size=256 optim.lr=5e-4`.
</details>

## How it works

Training repeats one small exercise on every picture:

![Hide four blocks of a picture, guess what a hidden block means from the rest, and compare with the answer key](docs/one-step.svg)

Three networks do it:

```mermaid
flowchart TD
    I[Image] --> V[Visible patches] --> C["<b>Context encoder</b><br/>learns"] --> P["<b>Predictor</b><br/>small on purpose"]
    H[Where the hidden blocks are] --> P
    I --> F[Full image] --> T["<b>Target encoder</b><br/>slow copy of the context encoder"] --> E[Embeddings of the hidden blocks]
    P --> L{{Loss: how far off is the guess?}}
    E --> L
```

1. **Hide.** Pick four blocks of the image to hide, each 15-20% of it. The context encoder sees only what's left.
2. **Answer key.** The target encoder sees the whole image. What it says about the hidden blocks is the right answer.
3. **Guess.** The predictor gets the visible part and the positions of the hidden blocks, and guesses that answer.
4. **Learn.** The loss trains the context encoder and the predictor. The target encoder isn't trained: it slowly follows the
   context encoder (an exponential moving average, EMA). That is what makes collapse hard.

When training is done, you throw the predictor away and keep the target encoder. It turns an image into a short list of
numbers that says what's in it.

### Read the code in this order

| File | Lines | What it is |
| --- | --- | --- |
| [`jepa/masks.py`](jepa/masks.py) | 51 | Which patches to hide |
| [`jepa/vit.py`](jepa/vit.py) | 132 | The encoder and the predictor |
| [`train.py`](train.py) | 233 | The training loop. The four steps above are numbered in it |
| [`jepa/metrics.py`](jepa/metrics.py) | 71 | Is it learning, or collapsing? |
| [`jepa/data.py`](jepa/data.py) | 126 | The datasets, and the drawn shapes |

## Is it learning? What to watch

Training prints these every few epochs and saves them in `runs/<name>/log.jsonl`. Epoch 0 is the untrained network, so
every run carries its own baseline.

| Signal | In the log | What it says | Warning sign |
| --- | --- | --- | --- |
| Spread | `std_norm` | Do different images get different numbers? | Falls towards 0 |
| k-NN accuracy | `knn` | Do images of the same kind get similar numbers? | No better than epoch 0 |
| Effective rank | `erank` | How many of the numbers carry information? | Falls steadily |
| Loss | `loss` | How close the guesses are | None: it can fall while the model gets worse |

Look at the spread first. Once a model has fully collapsed, all that's left is noise: in the curves from step 3, the collapsed
run's k-NN jumps around and its effective rank looks *high*. Only the spread shows clearly that it's broken.

`eval.py` adds a **linear probe**: one layer trained on the finished features, with labels. It stops too early for the
untrained network and is unfair to it (39.6%, where a full fit gets at least 47.1%). [RESULTS.md](RESULTS.md) has both numbers.

## The four sizes

| Config | Data | Encoder | Hardware | Status |
| --- | --- | --- | --- | --- |
| `shapes_cpu.yaml` | 8,000 drawn shapes, 32 px | 0.8M parameters | Any laptop | [Results](RESULTS.md#cpu-sanity-runs-dec-14-2026) |
| `cifar10_vit_tiny.yaml` | CIFAR-10, 32 px | ViT-Tiny, 5.3M | Recent laptop or one GPU | [Results](RESULTS.md) |
| `stl10_vit_small.yaml` | STL-10, 100,000 images, 96 px | ViT-Small | One 40-48 GB GPU | Not run yet |
| `imagenet100_vit_small.yaml` | ImageNet-100, 224 px | ViT-Small | One 40-48 GB GPU or more | Not run yet |

Change any setting with `--set`, for example `--set optim.epochs=50 model.depth=6`. There is also `digits_cpu.yaml`, where
the full recipe collapses on scikit-learn's tiny digits.

<details>
<summary>Finish a long run sooner</summary>

Continue it with a shorter plan rather than just stopping it. The learning rate, weight decay and EMA then wind down by the
new last epoch, and `replanned.json` in the run's folder records the change:

```bash
python train.py --config configs/cifar10_vit_tiny.yaml --resume runs/cifar10_state --replan --set optim.epochs=100
```
</details>

<details>
<summary>The other files</summary>

- `demo.py`, `plot.py`: the pictures and curves from steps 1 and 3.
- `figures.py`: the CIFAR-10 figures in `results/figures`.
- `jepa/resume.py`: stop a run and continue it with exactly the same result.
- `pool_job.py`: the CIFAR-10 run as one job on Resource Mesh, my own pool for sharing computers, which isn't public yet.
- `tests/`: run them with `python -m unittest discover -s tests` (about 4 minutes).
</details>

## Limits

This is for learning, not for records. The CIFAR-10 result is one run with one seed on 32 px images, so it can't be compared
with the I-JEPA paper, which trains much larger models on ImageNet. The training schedule follows the paper (Appendix A).

## References

- **JEPA:** LeCun, *A Path Towards Autonomous Machine Intelligence*, 2022, the paper that proposes it.
  [Paper](https://openreview.net/forum?id=BZ5a1r-kVsf)
- **I-JEPA:** Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*, CVPR 2023.
  [Paper](https://arxiv.org/abs/2301.08243), [official code](https://github.com/facebookresearch/ijepa)
- **V-JEPA 2:** [paper](https://arxiv.org/abs/2506.09985), [code](https://github.com/facebookresearch/vjepa2)
- **LeJEPA:** Balestriero and LeCun. [Paper](https://arxiv.org/abs/2511.08544), [code](https://github.com/rbalestr-lab/lejepa)
- **SADL:** Sun et al., on collapse the usual checks miss. [Paper](https://arxiv.org/abs/2611.21596)

Built together with an AI coding assistant. An independent educational project, not affiliated with Meta.
[MIT licence](LICENSE).
