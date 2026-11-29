"""Score the trained model. python evaluate.py = test (once, at the end). python evaluate.py val = val."""
import sys

import matplotlib
matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, precision_recall_fscore_support
from tensorflow import keras

import config
from prepare import GROUPS, load_data


def save_wrong_faces(x, y, pred, conf, people, path, max_faces=12):
    """Wrongly recognised faces, most confident first, titled true -> predicted and the confidence."""
    wrong = np.flatnonzero(pred != y)
    wrong = wrong[np.argsort(-conf[wrong])][:max_faces]
    if not len(wrong):
        return None
    cols = min(len(wrong), 4)
    rows = -(-len(wrong) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(x[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{people[y[i]]} -> {people[pred[i]]}\n{conf[i]:.0%} sure", fontsize=10)
    fig.suptitle("Most confident mistakes first", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def calibration(conf, right, bins=10):
    """Split faces into confidence bins (0-10%, ..., 90-100%).
    Per non-empty bin: (bin start, faces, average confidence, accuracy)."""
    rows = []
    edges = np.linspace(0, 1, bins + 1)
    for start, end in zip(edges[:-1], edges[1:]):
        inside = (conf > start) & (conf <= end)
        if inside.any():
            rows.append((start, inside.sum(), conf[inside].mean(), right[inside].mean()))
    return rows


def ece(rows):
    """Expected calibration error: average gap between confidence and accuracy. 0 = honest score."""
    n = sum(count for _, count, _, _ in rows)
    return sum(count / n * abs(acc - avg) for _, count, avg, acc in rows)


def save_reliability(rows, group, path):
    """Accuracy per confidence bin. An honest score puts the bars on the dashed line."""
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.bar([r[0] for r in rows], [r[3] for r in rows], width=0.1, align="edge",
           color="0.7", edgecolor="black", label="accuracy in bin")
    ax.plot([0, 1], [0, 1], "--", color="black", label="perfectly honest")
    for start, count, _, acc in rows:
        ax.text(start + 0.05, acc + 0.02, str(count), ha="center", fontsize=7)  # faces in bin
    ax.set(xlim=(0, 1), ylim=(0, 1.08), xlabel="confidence", ylabel="accuracy",
           title=f"{group}: ECE {ece(rows):.3f}")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def cutoff_table(conf, right, cutoffs=(0.5, 0.7, 0.8, 0.9, 0.95, 0.99)):
    """Trust only answers at or above each cutoff: how many faces are kept and how many of those are right."""
    rows = []
    for cutoff in cutoffs:
        kept = conf >= cutoff
        rows.append({"cutoff": cutoff, "faces kept": kept.sum(), "kept %": round(kept.mean() * 100, 1),
                     "accuracy of kept": round(right[kept].mean(), 3) if kept.any() else None})
    return pd.DataFrame(rows)


def per_person_table(y, pred, people):
    """Precision, recall and F1 per person. Last row = plain average over people."""
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=list(range(len(people))), zero_division=0)
    table = pd.DataFrame({"person": people, "precision": p, "recall": r, "F1": f, "faces": n})
    table.loc[len(table)] = ["average", p.mean(), r.mean(), f.mean(), n.sum()]
    return table.round(3)


def evaluate(group="test"):
    """Score the model on val or test, print the results and save the tables and figures.
    Return a dict the app shows: summary text, both tables and the figure paths."""
    split, people = load_data()
    x, y = split[group]
    with np.load(config.NPZ_PATH) as d:
        files = d["sources"][d["groups"] == group]
    model = keras.models.load_model(config.MODEL_PATH)
    probs = model.predict(x, verbose=0)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)  # confidence score = top probability
    right = pred == y
    acc = accuracy_score(y, pred)
    rows = calibration(conf, right)
    summary = [f"{group} accuracy {acc:.3f} ({right.sum()} of {len(y)} right)",
               f"Confidence: average {conf.mean():.2%}, lowest {conf.min():.2%}"]
    if (~right).any():
        summary.append(f"Average confidence on right faces {conf[right].mean():.2%}, "
                       f"on wrong faces {conf[~right].mean():.2%}")
    summary.append(f"ECE {ece(rows):.3f} (0 = the confidence matches how often the model is right)")
    print("\n".join(summary))

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    per_person = per_person_table(y, pred, people)
    print("\n" + per_person.to_string(index=False))
    path = config.REPORTS_DIR / f"per_person_{group}.csv"
    per_person.to_csv(path, index=False)
    print("Saved", path.relative_to(config.ROOT))

    cutoffs = cutoff_table(conf, right)
    print("\nTrust only answers at or above the cutoff:\n" + cutoffs.to_string(index=False))
    path = config.REPORTS_DIR / f"cutoffs_{group}.csv"
    cutoffs.to_csv(path, index=False)
    print("Saved", path.relative_to(config.ROOT))

    names = np.array(people)
    table = pd.DataFrame({"file": files, "true": names[y], "predicted": names[pred],
                          "confidence": conf.round(4), "right": right})
    path = config.REPORTS_DIR / f"confidence_{group}.csv"
    table.sort_values("confidence").to_csv(path, index=False)  # least sure first
    print("Saved", path.relative_to(config.ROOT))

    size = max(5, 0.45 * len(people) + 2)  # bigger figure for more people
    fig, ax = plt.subplots(figsize=(size, size))
    cm = ConfusionMatrixDisplay.from_predictions(y, pred, labels=list(range(len(people))),
                                                 display_labels=people, cmap="Greys", colorbar=False, ax=ax,
                                                 xticks_rotation="vertical", text_kw={"fontsize": 9})
    for text in cm.text_.flat:  # hide the zeros so the mistakes stand out
        if text.get_text() == "0":
            text.set_text("")
    cm.ax_.set_title(f"{group}: accuracy {acc:.3f}")
    confusion = config.FIGURES_DIR / f"confusion_matrix_{group}.png"
    cm.figure_.savefig(confusion, dpi=120, bbox_inches="tight")
    plt.close(cm.figure_)
    print("Saved", confusion.relative_to(config.ROOT))

    reliability = save_reliability(rows, group, config.FIGURES_DIR / f"reliability_{group}.png")
    print("Saved", reliability.relative_to(config.ROOT))

    wrong = save_wrong_faces(x, y, pred, conf, people, config.FIGURES_DIR / f"misclassified_{group}.png")
    print("Saved", wrong.relative_to(config.ROOT) if wrong else "nothing: no wrong faces")
    return {"summary": summary, "per_person": per_person, "cutoffs": cutoffs,
            "confusion": confusion, "reliability": reliability, "wrong": wrong}

if __name__ == "__main__":
    group = sys.argv[1] if len(sys.argv) > 1 else "test"
    if group not in GROUPS:
        raise SystemExit(f"Group must be one of {GROUPS}.")
    if not config.MODEL_PATH.exists():
        raise SystemExit("No models/model.keras yet. Run python train.py first.")
    evaluate(group)
