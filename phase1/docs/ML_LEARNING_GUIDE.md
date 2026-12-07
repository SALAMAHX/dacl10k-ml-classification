# ML Learning Guide — from photos to a defect classifier

This guide explains every idea used in this project, in the order you need it. Each section points
to the code that implements it, so you can read the explanation, then the code, then the script output.

---

## 1. What problem are we solving?

A bridge inspector takes thousands of photos. We want a program that looks at one photo and answers:

* **Binary task:** "Does this photo contain a `Crack`?" (yes/no)
* **Multilabel task:** "Which of the 19 DACL10K classes appear in this photo?" (19 yes/no answers)

This is **supervised learning**: we have examples where humans already gave the answer, and the model
learns a function `f(photo) → answer` that should also work on photos it has never seen.

## 2. What are X and y?

* **X (input):** one RGB photo. To the computer it is a grid of numbers: height × width × 3 colour
  channels, each value 0–255. After preprocessing it is a tensor of shape `(3, 224, 224)`.
* **y (target):**
  * binary: one number, `1` if the photo has at least one `Crack` polygon, else `0`;
  * multilabel: 19 numbers (a *multi-hot vector*), e.g. `[1, 0, 0, 1, 1, 0, ...]` for Crack + Efflorescence + Rust.

The whole project is about learning the mapping X → y.

## 3. How do the JSON annotations become labels?

DACL10K is a **segmentation** dataset. Each photo has a JSON file listing polygons:

```json
{"imageWidth": 1920, "imageHeight": 1080,
 "shapes": [{"label": "Crack", "shape_type": "polygon", "points": [[775, 972], [866, 949], ...]}]}
```

We throw away *where* the polygons are and keep only *which* labels occur:

```python
labels = [s["label"] for s in d["shapes"]]
row[c] = int(c in labels)        # for each of the 19 classes
```

Code: [src/dataset.py](src/dataset.py) → `read_annotation`. Script 01, section 3, checks the
conversion against the raw JSON text for 300 files (0 mismatches).

**Consequences.** (1) A photo with a tiny crack and a photo with a huge crack get the same label.
(2) Damage nobody outlined becomes "0", so labels contain some noise. (3) `ACrack` is a different class,
so an alligator-crack-only photo has `Crack = 0`.

## 4. How do images become tensors?

[src/dataset.py](src/dataset.py) → `load_image` and `to_tensor`:

1. **Open the JPEG** and apply its EXIF rotation (phones store "rotate me" as a tag, not in the pixels).
2. **Resize to 224×224.** Networks need a fixed input size. We squash instead of cropping so cracks at
   the border are never cut away.
3. **Scale to 0–1:** divide by 255.
4. **Normalise per channel:** `x' = (x − mean) / std` with the ImageNet numbers
   `mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`. The pretrained network has only ever
   seen inputs normalised like this; feeding anything else is like changing the units of a measurement.
5. **Reorder** from (H, W, 3) to (3, H, W), the layout PyTorch expects.

A `Dataset` ([`DaclDataset`](src/dataset.py)) does this for photo *i*. A `DataLoader` stacks 32 of them
into a batch of shape `(32, 3, 224, 224)`, shuffles every epoch, and loads in parallel worker processes.

**Augmentation** (training only): random left-right flips (and, in the "strong" setting, up-down flips
and ±20% brightness/contrast). The label doesn't change, so the model gets "new" examples for free and
memorises less.

## 5. How does handcrafted feature extraction work?

Classical models can't use 150,528 raw pixel values well, so we summarise each photo into numbers
we believe matter ([src/features.py](src/features.py)):

| feature | formula / idea |
|---|---|
| mean grey | $\bar g = \frac{1}{N}\sum_i g_i$ |
| contrast | $\sigma_g = \sqrt{\frac{1}{N}\sum_i (g_i-\bar g)^2}$ |
| Sobel edge strength | gradient magnitude $\sqrt{G_x^2+G_y^2}$, where $G_x, G_y$ are 3×3 derivative filters |
| Canny edge density | fraction of pixels marked as edges after smoothing, gradient, thinning, hysteresis |
| HOG | split the image into 16×16 cells; in each, a 9-bin histogram of gradient directions weighted by strength; normalise over 2×2 cell blocks |

Result: 1,768 numbers per photo. Script 02 shows that these overlap heavily between crack and
no-crack photos: every joint, stain and shadow is an edge too.

## 6. How do logistic regression and random forests learn?

**Logistic regression** computes a weighted sum and squashes it into a probability:

$$p(y=1\mid x) = \sigma(w^\top x + b), \qquad \sigma(z) = \frac{1}{1+e^{-z}}$$

It learns $w, b$ by minimising the **binary cross-entropy** (log loss) plus a penalty on large weights:

$$L = -\frac{1}{N}\sum_i \big[y_i\log p_i + (1-y_i)\log(1-p_i)\big] + \frac{1}{2C}\lVert w\rVert^2$$

Small `C` means a strong penalty and a simpler model. Features are standardised first (mean 0, std 1) so the
penalty treats them fairly; the scaler is fitted on **train only**.

**A decision tree** asks a sequence of yes/no questions ("is HOG feature 812 > 0.13?"), choosing at each
step the question that best separates the classes (lowest Gini impurity $1-\sum_k p_k^2$). A single deep
tree memorises. A **random forest** trains hundreds of trees, each on a bootstrap sample of the photos and
considering a random subset of features at each split, and averages their votes. The randomness
makes the trees' errors different, so averaging cancels much of the noise. `min_samples_leaf` limits
how specific a leaf can get.

`class_weight="balanced"` multiplies the loss of each class by `N / (2·N_class)`, so the rarer crack
class is not ignored.

## 7. How do CNNs learn features automatically?

Instead of us designing Sobel or HOG filters, a CNN starts with **random filters** and *learns* their
values by gradient descent, exactly like logistic regression learns $w$. Stacking many layers lets it
learn a hierarchy: edges → textures → parts ("thin dark irregular line on concrete") → the decision.
The features are optimised directly for the task.

## 8. What are convolutional filters and feature maps?

A **filter** (kernel) is a small grid of weights, e.g. 3×3×C. **Convolution** slides it over the input and,
at every position, computes the weighted sum of the patch below it:

$$\text{out}[i,j] = \sum_{c}\sum_{u,v} w[c,u,v]\cdot \text{in}[c,i+u,j+v] + b$$

The output grid is a **feature map**: high values where the input looks like the filter's pattern.
One layer has many filters (64, 128, ..., 512), giving that many feature maps. The same filter is
used everywhere (**weight sharing**), so a crack detector works anywhere in the photo, and the layer has
far fewer weights than a fully connected one.

Script 03, section 2, shows ResNet-18's 64 learned first-layer filters and feature maps of a crack photo.

## 9. Pooling and receptive fields

**Pooling** (e.g. 2×2 max) and **stride-2 convolutions** halve the width and height of feature maps.
This saves computation and makes each later neuron depend on a larger region of the input.

The **receptive field** is the patch of the original photo a neuron can "see". It grows with every
layer: in ResNet-18 it is 7 px after `conv1`, 43 px after `layer1`, 99 px after `layer2`, 211 px after
`layer3` and 435 px after `layer4`, larger than the whole 224-px input. Late layers can therefore use
context ("this dark line continues across the slab").

**Global average pooling** at the end averages each 7×7 map into one number, giving 512 features.

**ReLU** $= \max(0, x)$ follows most convolutions. Without a non-linearity, any stack of layers equals
one linear layer. ReLU is cheap and does not saturate for positive inputs, which keeps gradients alive.

## 10. What are residual blocks?

A plain deep network gets *harder* to train as it gets deeper: gradients shrink as they pass back
through many layers. ResNet's fix is the **residual block**:

$$\text{out} = \mathrm{ReLU}\big(F(x) + x\big), \qquad F(x) = \mathrm{BN}(\mathrm{conv}(\mathrm{ReLU}(\mathrm{BN}(\mathrm{conv}(x)))))$$

The **skip connection** `+ x` means the block only needs to learn a *correction* $F(x)$; if nothing is
needed, $F \approx 0$ and the block passes its input through. During backpropagation the gradient flows
straight through the `+ x` path, so even early layers receive a strong learning signal.
(**BatchNorm** (BN) normalises each channel over the batch, which stabilises training.)

ResNet-18 = `conv1` + max-pool + 4 stages × 2 residual blocks + global average pooling + `fc`.
Code: [src/models.py](src/models.py) (torchvision builds the network; we replace `fc`).

## 11. How does ResNet differ from our MNIST CNN?

| | typical MNIST CNN | ResNet-18 here |
|---|---|---|
| input | 28×28 grey | 224×224 RGB (64× more pixels, 3 channels) |
| depth | 2–3 conv layers | 17 conv layers + 1 linear |
| parameters | ~0.1–1 M | 11.2 M |
| skip connections | no | yes (residual blocks) |
| normalisation | often none | BatchNorm after every conv |
| head | Flatten → Linear | global average pooling → Linear |
| start | random weights | **pretrained** on ImageNet |
| output | 10 logits, softmax (one digit) | 1 logit (binary) or 19 independent logits (multilabel), sigmoid |
| difficulty | clean, centred digits | tiny cracks in cluttered, varied photos, noisy labels |

The training loop is identical: forward, loss, `zero_grad`, `backward`, `step`.

## 12. What do pretrained weights mean?

ResNet-18's weights were already trained (by the torchvision team) to classify 1.28 million ImageNet
photos into 1,000 classes. Those weights encode general visual knowledge: edges, textures, shapes.
`ResNet18_Weights.IMAGENET1K_V1` downloads them (45 MB, cached in `~/.cache/torch`).
With 5,893 training photos we could never learn such general filters from scratch.

## 13. How does transfer learning work?

Reuse the pretrained network and replace only its last layer (`fc: 512 → 1000`) with ours (`512 → 1`
or `512 → 19`). Then either:

* **Frozen backbone (experiment A):** keep all convolutional weights fixed (`requires_grad = False`) and
  train only the new head, 513 weights. Fast, can't overfit much, but limited to features
  ImageNet found useful. Because the frozen backbone always returns the same 512 numbers for a photo,
  we compute them once and train the head on the cached numbers
  ([src/train.py](src/train.py) → `resnet18_embeddings`).
* **Fine-tuning (experiment B):** train everything, but gently: the backbone gets a **small** learning
  rate (it is already good), the new random head a 10× larger one (AdamW parameter groups in
  `run_experiment`). More capacity to adapt to concrete, but much easier to overfit.

What we measured: fine-tuning beat the frozen head on validation F1 (best 0.529 vs 0.493), and **smaller backbone
learning rates were better** (3e-5 > 1e-4 > 3e-4). Large steps destroy useful pretrained features.

## 14. What does backpropagation compute?

The loss $L$ depends on every weight through a long chain of operations. Backpropagation applies the
**chain rule** from the loss backwards through each layer to compute $\partial L/\partial w$ for **every**
weight in one pass:

$$\frac{\partial L}{\partial w^{(l)}} = \frac{\partial L}{\partial a^{(L)}}\cdot\frac{\partial a^{(L)}}{\partial a^{(L-1)}}\cdots\frac{\partial a^{(l)}}{\partial w^{(l)}}$$

In PyTorch this is `loss.backward()`; the results land in `w.grad`. The gradient says in which direction
a tiny change of $w$ increases the loss; we step the opposite way.

## 15. How does Adam update weights?

Plain gradient descent: $w \leftarrow w - \eta\, g$. **Adam** keeps two running averages per weight:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t \quad(\text{momentum: average direction})$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \quad(\text{average squared size})$$
$$w \leftarrow w - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

($\hat m, \hat v$ are bias-corrected; defaults $\beta_1=0.9$, $\beta_2=0.999$.) Each weight effectively
gets its own step size: weights with consistently large gradients take careful steps, rarely updated
ones take relatively bigger steps. **AdamW** adds *decoupled weight decay*, $w \leftarrow w - \eta\lambda w$,
which gently pulls weights toward zero (a regulariser). Code: `torch.optim.AdamW` in `run_experiment`.

## 16. Batch size and epochs

* **Batch:** the photos used for one gradient step (32 here). Larger batches give smoother gradient estimates
  but use more memory and take fewer steps per epoch.
* **Iteration / step:** one batch → one update. 5,893 / 32 ≈ 185 steps per epoch.
* **Epoch:** one full pass over the training set. We train for up to 12 (fine-tune) or 40 (frozen head)
  epochs and stop early when validation F1 stops improving.

## 17. How do learning rates affect training?

The learning rate $\eta$ is the step size.
* Too large: loss jumps around or diverges; pretrained features get wrecked (our 3e-4 fine-tune run peaked at
  epoch 1 with the lowest F1).
* Too small: training is slow and may stop before reaching a good solution.
* A frozen head (one linear layer) tolerates 1e-3; a whole pretrained network prefers 1e-5 to 1e-4.

We compared a few values per strategy on **validation** (never test): `configs/binary_*.json`, results in
`results/metrics/binary_runs.csv` and script 03, section 4.

## 18. How to choose validation metrics

With 25% positives, "always no crack" scores 75% accuracy, so accuracy hides failure. From the
confusion counts TP, FP, FN, TN:

$$\text{precision} = \frac{TP}{TP+FP}, \quad \text{recall} = \frac{TP}{TP+FN}, \quad F_1 = \frac{2PR}{P+R}$$

* **Precision:** when the model says crack, how often is it right? (cost of false alarms)
* **Recall:** of all cracks, how many were found? (cost of misses; usually more important in inspection)
* **F1:** a single number balancing both; used for model selection and early stopping here.
* **ROC-AUC:** probability that a random positive gets a higher score than a random negative.
  Threshold-free; 0.5 = guessing.
* **PR-AUC / average precision:** area under the precision–recall curve; guessing = the positive
  rate. More informative than ROC-AUC when positives are rare.
* **Multilabel:** per-class P/R/F1/AP, then **micro** (pool all decisions) and **macro** (average
  over classes) F1. Code: [src/evaluate.py](src/evaluate.py).

**Thresholds:** a probability becomes a yes/no by comparing it with a threshold (0.5 by default). Moving
it trades precision for recall. Any tuned threshold must be chosen on validation data
(`best_f1_threshold`), never on test.

## 19. How to detect overfitting

Plot training and validation loss per epoch (script 03, section 4):

* both falling → still learning;
* training falling, **validation rising** → **overfitting** (memorising training photos, including label noise);
* both high and flat → underfitting (model too weak, or learning rate too small).

Our fine-tuned ResNets reached 90%+ training accuracy within 4–5 epochs while validation loss rose
after epoch 1–2: clear overfitting. Remedies: early stopping (used), more data, stronger
augmentation, weight decay, smaller learning rate, fewer trainable layers.

## 20. How to interpret confusion matrices

```
                 predicted no   predicted crack
true no crack        TN              FP          ← false alarms
true crack           FN              TP          ← misses
```

Read across a row: what happened to all photos of that true class. Read down a column: what the model's
"crack" answers actually were. The majority baseline has an empty right column (TP = FP = 0).

## 21. Binary vs. multiclass vs. multilabel

| | binary | multiclass | multilabel |
|---|---|---|---|
| answers per photo | 1 yes/no | exactly 1 of K | 0 to K yes/no |
| outputs | 1 logit | K logits | K logits |
| activation | sigmoid | **softmax** $p_k = e^{z_k}/\sum_j e^{z_j}$ (sums to 1) | K independent sigmoids |
| loss | BCE | cross-entropy $-\log p_{\text{true}}$ | BCE averaged over the K outputs |
| PyTorch | `BCEWithLogitsLoss` | `CrossEntropyLoss` | `BCEWithLogitsLoss` |
| example | Crack? | which digit (MNIST)? | which defects (DACL10K)? |

Softmax forces classes to compete, which is right when exactly one answer is true and wrong when a photo
contains rust *and* spalling *and* a crack. `BCEWithLogitsLoss` combines the sigmoid and the loss in one
numerically stable step, so the model outputs raw logits and we apply `torch.sigmoid` only at prediction
time. Its `pos_weight` multiplies the loss of positive examples (we use #neg/#pos per class).

## 22. Extending to U-Net semantic segmentation

Classification answers "is there a crack in this photo?" **Semantic segmentation** answers "which pixels
are crack?". It uses the polygons we discarded in section 3:

1. **Targets:** rasterise each class's polygons into a mask: a (19, H, W) multi-hot tensor (pixels can
   belong to several classes in DACL10K, so it stays multilabel per pixel).
2. **Model:** a **U-Net**. The *encoder* (e.g. this ResNet-18) shrinks the image to rich low-resolution
   features; the *decoder* upsamples step by step back to full resolution; **skip connections** copy
   encoder feature maps of matching size into the decoder so fine detail (thin cracks) is not lost.
   The output is 19 logits per pixel.
3. **Loss:** per-pixel `BCEWithLogitsLoss` plus a **Dice loss**
   $1 - \frac{2|P\cap G|}{|P|+|G|}$, which copes with tiny objects covering under 1% of the image.
4. **Metric:** mean Intersection-over-Union, $\text{IoU} = \frac{|P\cap G|}{|P\cup G|}$ per class
   (the official DACL10K metric).
5. **Resolution matters even more:** use higher input sizes or tiles, because cracks are thin.

See `THESIS_EXTENSION.md` for how segmentation connects to the UGV, LiDAR and 3D mapping.

---

### Suggested study order

1. `scripts/01_eda.py` + guide sections 1–4
2. `src/dataset.py`
3. `scripts/02_classical_ml.py` + `src/features.py` + sections 5–6
4. sections 7–13, then `src/models.py`
5. `src/train.py` + sections 14–17, then `scripts/03_resnet_binary.py` + sections 18–20
6. `scripts/04_multilabel_classification.py` + section 21
7. `src/predict.py` + `scripts/05_inference.py`
8. section 22 + `THESIS_EXTENSION.md`
