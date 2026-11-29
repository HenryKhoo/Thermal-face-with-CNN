# Thermal face recognition with a CNN

Recognise which of 3 people is in a thermal face image, with one small VGG-style CNN.

## Setup

Python 3.14 (requirements.txt only installs on 3.14).

```bash
python3.14 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run everything from the repo folder with `.venv` active.

## Flow

```
Datasets/<train|val|test>/<person>/*.jpg
  -> prepare.py   -> data/faces_64.npz
  -> model.py     (builds the CNN)
  -> train.py     -> models/model.keras
  -> evaluate.py  -> val or test score
  -> app.py       (buttons for the same steps, Test tab uses models/model.keras)

model.py also has predict(image), used by the app's Test tab.
train.train() is used by both train.py and the app's Train button.
```

## Data

`Datasets/` is in git: Terravic thermal faces, 3 people (face01, face03, face04),
320x240 greyscale. The folder decides the group:

```
Datasets/
  train/   face01/ face03/ face04/   855  the model learns from these
  val/     face01/ face03/ face04/   136  checked while training and tuning
  test/    face01/ face03/ face04/   135  final score once; upload these in the Test tab
  unused/  face01/ face03/ face04/   180  not read by prepare.py
```

- Each person's images are frames of one recording, so neighbouring frames are almost the same.
  The split takes blocks of frames, and `unused/` holds the frames at the borders between
  groups, so no group has a near copy of another.
- New data: put each person's images into `train/`, `val/` and `test/` (same person folder
  names in all three, any file names), then run step 1 and step 2.
- Never train or tune on test.

## Steps

### 1. Prepare data (done)

```bash
python prepare.py
```

- In: `Datasets/train/`, `Datasets/val/`, `Datasets/test/`, `config.py`
- Out:
  - `data/faces_64.npz`: faces 64x64x1 (0..1), labels, group (train/val/test), file name
  - `reports/counts.csv`: images per person and group
  - `reports/figures/sample_crops.png`: crops per person
  - `reports/figures/crop_check.png`: originals with the crop box

### 2. Check the split (done)

```bash
pytest
```

- In: `data/faces_64.npz`
- Out: `6 passed` (no image or near copy in two groups, every person in every group)

### 3. Check the model (done)

```bash
python model.py
```

- In: `data/faces_64.npz`, layer sizes in `config.py`
- Out: layer table (1,141,763 parameters), `reports/model_summary.txt`,
  `One training step OK, loss ...`

### 4. Train (done)

```bash
python train.py
```

- In: `data/faces_64.npz`, `config.py` (EPOCHS, BATCH_SIZE, LEARNING_RATE, DROPOUT)
- Out: `models/model.keras`, `reports/figures/curves.png` (accuracy and loss per epoch),
  final train and val accuracy
- Fits on train, checks on val. Never uses test.
- Other settings from code: `train.train(epochs, learning_rate, dropout)` returns
  `(history, figure)`. Use this for tuning.

### 5. Evaluate (done)

```bash
python evaluate.py val     # while tuning: any number of times
python evaluate.py         # test: once, at the end, after tuning
```

- In: `models/model.keras`, `split["val"]` or `split["test"]`
- Out: accuracy, `reports/figures/confusion_matrix_<group>.png`,
  `reports/figures/misclassified_<group>.png` (12 wrong faces, most confident first, titled true -> predicted and confidence),
  `reports/confidence_<group>.csv` (every face: file, true, predicted, confidence, right; least sure first),
  `reports/figures/reliability_<group>.png` (accuracy per confidence bin) and its ECE,
  `reports/per_person_<group>.csv` (precision, recall, F1 per person; last row = plain average over people),
  `reports/cutoffs_<group>.csv` (trust only answers above 50% ... 99%: faces kept and their accuracy)
- Confidence score = top probability: the share the winning person gets from the softmax layer.
  ECE (expected calibration error) checks it is honest: 0 means faces scored 90% are right 90% of the time.

### 6. App

```bash
python app.py                       # http://127.0.0.1:7860, Ctrl+C to stop
```

- Train tab: **Prepare data** (step 1), **Check model** (step 3), **Train**.
  **Reset** clears the page. **Clear all** also deletes `data/`, `models/model.keras` and `reports/`
  (not `Datasets/`).
- Train calls `train.train()` with the sliders and shows a plain-English summary of the results
  (`train.describe()`, also printed by `python train.py`), each epoch's accuracy and the curves.
- Test tab: upload a thermal face, **Predict**. Calls `model.predict()` and shows a
  card with the recognised person and the confidence score from
  `model.confidence()` (green 90% or more, orange 70 to 90%, red below 70%).
  **Scores for all people** (closed section) lists every person's probability,
  tiny ones written out in full (0.000000000000011%) instead of rounded to 0%. The model is loaded on every click,
  so a model just trained in the app is used straight away.
- Test tab, **Evaluate all test faces** (closed section, click to open), **Evaluate** (step 5) calls `evaluate.evaluate("test")` and
  shows the summary, the per-person and cutoff tables, the confusion matrix, the reliability chart
  and the wrong faces. For val, use `python evaluate.py val` in the terminal.
- Messages instead of errors when there is no data, no model or no image.

## Settings (`config.py`)

| Setting | Now | What |
|---|---|---|
| `EPOCHS` | 15 | passes over the train set |
| `BATCH_SIZE` | 32 | images per update |
| `LEARNING_RATE` | 0.001 | Adam step size |
| `DROPOUT` | 0.5 | share of units switched off in training |
| `CONV_FILTERS` | (32, 64, 128) | filters per conv block |
| `DENSE_UNITS` | 128 | units in the dense layer |

## Files

| File | What | Who | Status |
|---|---|---|---|
| `config.py` | paths and settings | both | done |
| `prepare.py` | `Datasets/` to `data/faces_64.npz`, `load_data()` | Laura | done |
| `tests/test_split.py` | split checks | Laura | done |
| `model.py` | `build_model()`, `check_model()`, `predict()` | Laura, Henry | done |
| `app.py` | Gradio UI | Laura, Henry | done |
| `train.py` | `train()`, training | Henry | done |
| `evaluate.py` | `evaluate()`, val / test score | Henry | done |

Not in git: `.venv/`, `data/`, `models/`, `reports/`. Run step 1 after cloning.
