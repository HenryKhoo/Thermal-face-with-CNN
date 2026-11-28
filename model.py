"""Small VGG-style CNN for 64x64 greyscale thermal faces."""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

import config
from prepare import find_face_box, load_data, to_input


def build_model(num_classes, filters=config.CONV_FILTERS, dropout=config.DROPOUT,
                learning_rate=config.LEARNING_RATE):
    """Return a compiled, untrained CNN."""
    model = keras.Sequential(name="thermal_vgg")
    model.add(keras.Input((config.IMG_SIZE, config.IMG_SIZE, config.CHANNELS)))
    for f in filters:
        # 3x3 conv keeps the size, pooling halves it
        model.add(layers.Conv2D(f, 3, padding="same", activation="relu"))
        model.add(layers.MaxPooling2D())
    model.add(layers.Flatten())
    model.add(layers.Dense(config.DENSE_UNITS, activation="relu"))
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(num_classes, activation="softmax"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy",  # labels are 0, 1, 2, ...
                  metrics=["accuracy"])
    return model


def summary_text(model):
    """Layer summary as a string."""
    lines = []
    model.summary(print_fn=lambda line, **kwargs: lines.append(line))
    return "\n".join(lines)


def check_one_step(model, x, y):
    """Train on one batch of training faces to confirm the model can learn."""
    pick = np.random.default_rng(config.SEED).choice(len(y), min(config.BATCH_SIZE, len(y)),
                                                      replace=False)
    logs = model.train_on_batch(x[pick], y[pick], return_dict=True)
    return float(logs["loss"])


def check_model():
    """Same as python model.py: build, save the layer table, train one step."""
    split, people = load_data()
    keras.utils.set_random_seed(config.SEED)
    model = build_model(len(people))
    text = summary_text(model)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "model_summary.txt").write_text(text, encoding="utf-8")
    return text, check_one_step(model, *split["train"])


def predict(image):
    """The person in greyscale image is predicted and shows probability.
    Loads the model each call, so a model retrained in the app is used straight away."""
    model = keras.models.load_model(config.MODEL_PATH)
    with np.load(config.NPZ_PATH) as d:
        people = [str(p) for p in d["people"]]
    x = to_input(image, find_face_box(image))[np.newaxis]  # batch of one
    return {p: float(q) for p, q in zip(people, model.predict(x, verbose=0)[0])}


def confidence(probs):
    """Confidence score = top probability. Returns (person, score 0..1)."""
    person = max(probs, key=probs.get)
    return person, probs[person]


if __name__ == "__main__":
    if not config.NPZ_PATH.exists():
        raise SystemExit("No data/faces_64.npz yet. Run python prepare.py first.")
    text, loss = check_model()
    print(text)
    print("Saved reports/model_summary.txt")
    print(f"One training step OK, loss {loss:.3f}")
