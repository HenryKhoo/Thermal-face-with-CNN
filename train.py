"""Train the CNN: fit on train, check on val. Saves models/model.keras and the curves."""
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
from tensorflow import keras

import config
from model import build_model
from prepare import load_data


def plot_curves(history):
    """Accuracy and loss per epoch, train vs val."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ("accuracy", "loss")):
        ax.plot(history[key], label="train")
        ax.plot(history["val_" + key], label="val")
        ax.set(title=key, xlabel="epoch")
        ax.legend()
    fig.tight_layout()
    return fig


def describe(history):
    """Short summary of a training run"""
    train_acc, val_acc = history["accuracy"][-1], history["val_accuracy"][-1]
    rounds = len(history["val_accuracy"])
    text = [f"After {rounds} training round{'s' if rounds != 1 else ''}, the model correctly identified "
            f"{val_acc:.1%} of the validation images, which it did not learn from.",
            f"It also identified {train_acc:.1%} of the training images."]
    if val_acc < 0.8:
        text += ["The model cannot yet distinguish the people reliably.",
                 "More training rounds or a different learning rate may improve the result."]
    elif train_acc - val_acc > 0.05:
        text += ["The model performs considerably better on the training images than on the validation images.",
                 "This indicates that it is memorising the training images.",
                 "A higher dropout rate or fewer training rounds may reduce this effect."]
    else:
        text += ["The two scores are close.",
                 "This indicates that the model has learned general features of each face."]
    if val_acc == 1.0:
        text += ["The perfect score suggests that the task is easy with only three people.",
                 "The test set will provide the final result."]
    text += ["The left chart shows accuracy, where higher values are better.",
             "The right chart shows the error, where lower values are better.",
             "The blue line represents the training images, and the orange line represents the validation images."]
    return " ".join(text)


def train(epochs=config.EPOCHS, learning_rate=config.LEARNING_RATE, dropout=config.DROPOUT):
    """Train with these settings. Return (history dict, curves figure). Test is never used."""
    split, people = load_data()
    keras.utils.set_random_seed(config.SEED)
    model = build_model(len(people), dropout=dropout, learning_rate=learning_rate)
    history = model.fit(*split["train"], validation_data=split["val"], epochs=int(epochs),
                        batch_size=config.BATCH_SIZE, verbose=2).history
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(config.MODEL_PATH)
    fig = plot_curves(history)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "curves.png", dpi=120, bbox_inches="tight")
    return history, fig


if __name__ == "__main__":
    if not config.NPZ_PATH.exists():
        raise SystemExit("No data/faces_64.npz yet. Run python prepare.py first.")
    history, _ = train()
    print("Saved models/model.keras and reports/figures/curves.png")
    print(f"Final train accuracy {history['accuracy'][-1]:.3f}, val accuracy {history['val_accuracy'][-1]:.3f}")
    print("\n" + describe(history))
