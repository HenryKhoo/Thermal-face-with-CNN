"""Score the trained model. python evaluate.py = test (once, at the end). python evaluate.py val = val."""
import sys

import matplotlib
matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from tensorflow import keras

import config
from prepare import GROUPS, load_data


def save_wrong_faces(x, y, pred, people, path, max_faces=16):
    """Wrongly recognised faces, titled true -> predicted."""
    wrong = np.flatnonzero(pred != y)[:max_faces]
    if not len(wrong):
        return None
    cols = min(len(wrong), 8)
    fig, axes = plt.subplots(-(-len(wrong) // cols), cols, figsize=(cols * 1.5, 1.8 * -(-len(wrong) // cols)),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(x[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{people[y[i]]} -> {people[pred[i]]}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def evaluate(group="test"):
    """Print accuracy, save the confusion matrix and the wrongly recognised faces. Return accuracy."""
    split, people = load_data()
    x, y = split[group]
    model = keras.models.load_model(config.MODEL_PATH)
    pred = model.predict(x, verbose=0).argmax(axis=1)
    acc = accuracy_score(y, pred)
    print(f"{group} accuracy {acc:.3f} ({(pred == y).sum()} of {len(y)} right)")

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cm = ConfusionMatrixDisplay.from_predictions(y, pred, labels=list(range(len(people))),
                                                 display_labels=people, cmap="Greys", colorbar=False)
    cm.ax_.set_title(f"{group}: accuracy {acc:.3f}")
    path = config.FIGURES_DIR / f"confusion_matrix_{group}.png"
    cm.figure_.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(cm.figure_)
    print("Saved", path.relative_to(config.ROOT))

    wrong = save_wrong_faces(x, y, pred, people, config.FIGURES_DIR / f"misclassified_{group}.png")
    print("Saved", wrong.relative_to(config.ROOT) if wrong else "nothing: no wrong faces")
    return acc


if __name__ == "__main__":
    group = sys.argv[1] if len(sys.argv) > 1 else "test"
    if group not in GROUPS:
        raise SystemExit(f"Group must be one of {GROUPS}.")
    if not config.MODEL_PATH.exists():
        raise SystemExit("No models/model.keras yet. Run python train.py first.")
    evaluate(group)
