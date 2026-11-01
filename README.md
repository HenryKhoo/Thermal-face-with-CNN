# Thermal face recognition with a CNN

Recognise which of 3 people is in a thermal face image, with one small VGG-style CNN.
Soft Computing lab, Phase 1 (Laura, Henry).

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
Datasets/<person>/*.jpg
  -> prepare.py   -> data/faces_64.npz
  -> model.py     (builds the CNN)
  -> train.py     -> models/model.keras
  -> evaluate.py  -> test score
  -> app.py       (buttons for the same steps, Test tab uses models/model.keras)
```

## Data

- `Datasets/` is in git: Terravic thermal faces, 3 people (face01, face03, face04),
  320x240 greyscale, 1306 images. One folder per person, any file names.
- Each folder is one recording, so neighbouring images are almost the same.
- Split: each person's images are sorted by name, cut into 4 blocks, and each block is
  split 70 / 15 / 15 into train / val / test. 5 images between parts are dropped.
- Result: 1126 images, 855 train, 136 val, 135 test.
- Test images are only for the final score. Never train or tune on them.

## Steps

### 1. Prepare data (done)

```bash
python prepare.py
```

- In: `Datasets/<person>/`, `config.py`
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
- Out: `7 passed` (no image or near copy in two groups, every person in every group)

### 3. Check the model (done)

```bash
python model.py
```

- In: `data/faces_64.npz`, layer sizes in `config.py`
- Out: layer table (1,141,763 parameters), `reports/model_summary.txt`,
  `One training step OK, loss ...`

### 4. Train (Henry, to do)

```bash
python train.py
```

- In: `data/faces_64.npz`, `config.py` (EPOCHS, BATCH_SIZE, LEARNING_RATE, DROPOUT)
- Out: `models/model.keras`, `reports/figures/curves.png` (accuracy and loss per epoch)
- Use train for fitting and val for checking. Don't touch test.

```python
import config
from model import build_model
from prepare import load_data

split, people = load_data()                 # split["train"] = (X, y), same for "val", "test"
model = build_model(len(people))            # dropout=, learning_rate= to tune
history = model.fit(*split["train"], validation_data=split["val"],
                    epochs=config.EPOCHS, batch_size=config.BATCH_SIZE)
model.save(config.MODEL_PATH)
```

### 5. Evaluate (Henry, to do)

```bash
python evaluate.py
```

- In: `models/model.keras`, `split["test"]`
- Out: test accuracy, `reports/figures/confusion_matrix.png`, wrongly recognised faces
- Run once, at the end, after tuning.

### 6. App

```bash
python app.py                       # http://127.0.0.1:7860, Ctrl+C to stop
```

- Train tab: **Prepare data** (step 1), **Check model** (step 3), **Train**. **Reset** clears the page.
- Test tab: upload a thermal face, **Predict**.
- Henry connects two functions in `app.py`:
  - `train_model(epochs, learning_rate, dropout)`: train like step 4, return
    `(log text, matplotlib figure of the curves)`
  - `predict_face(image)`: `image` is a greyscale numpy array. Load `models/model.keras`,
    then `prepare.to_input(image, prepare.find_face_box(image))`, predict, and return
    `{person: probability}`. Names are in `people` from `load_data()`.

## Settings (`config.py`)

| Setting | Now | What |
|---|---|---|
| `EPOCHS` | 15 | passes over the train set |
| `BATCH_SIZE` | 32 | images per update |
| `LEARNING_RATE` | 0.001 | Adam step size |
| `DROPOUT` | 0.5 | share of units switched off in training |
| `CONV_FILTERS` | (32, 64, 128) | filters per conv block |
| `DENSE_UNITS` | 128 | units in the dense layer |
| `BLOCKS`, `GAP` | 4, 5 | split. Change these, then redo step 1 and retrain |

## Files

| File | What | Who | Status |
|---|---|---|---|
| `config.py` | paths and settings | both | done |
| `prepare.py` | `Datasets/` to `data/faces_64.npz`, `load_data()` | Laura | done |
| `tests/test_split.py` | split checks | Laura | done |
| `model.py` | `build_model()`, `check_model()` | Laura | done |
| `app.py` | Gradio UI | Laura, Henry | `train_model()`, `predict_face()` to do |
| `train.py` | training | Henry | to do |
| `evaluate.py` | test score | Henry | to do |

Not in git: `.venv/`, `data/`, `models/`, `reports/figures/`. Run step 1 after cloning.
