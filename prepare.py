"""Turn the images in Datasets/<person>/ into data/faces_64.npz with a train / val / test split."""
import re

import cv2
import matplotlib
matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

GROUPS = ("train", "val", "test")
pd.set_option("display.width", 200)


def natural_key(path):
    """Sort img2 before img10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.as_posix())]


def people():
    """Names from config.PEOPLE, or every folder in Datasets/."""
    if config.PEOPLE:
        return list(config.PEOPLE)
    return sorted(d.name for d in config.DATASET_DIR.iterdir() if d.is_dir() and not d.name.startswith("."))


def find_images(names):
    """Return (path, label) for every image, each person's images in name order."""
    items = []
    for label, person in enumerate(names):
        person_dir = config.DATASET_DIR / person
        if not person_dir.is_dir():
            raise SystemExit(f"Missing folder {person_dir}.")
        paths = [p for p in person_dir.rglob("*")
                 if p.suffix.lower() in config.IMAGE_EXTENSIONS and not p.name.startswith(".")]
        if not paths:
            raise SystemExit(f"No images in {person_dir}.")
        items += [(p, label) for p in sorted(paths, key=natural_key)]
    return items


def load_grey(path):
    """Read an image as 8-bit greyscale."""
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"Can't read {path}")
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    if img.dtype != np.uint8:  # 16-bit raw thermal
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return img


def square_box(cx, cy, side, w, h):
    """Square (x, y, side) centred on (cx, cy), kept inside the image."""
    side = min(side, w, h)
    x = min(max(cx - side // 2, 0), w - side)
    y = min(max(cy - side // 2, 0), h - side)
    return int(x), int(y), int(side)


def find_face_box(grey):
    """Square box on the head: the top of the largest warm area."""
    h, w = grey.shape
    centre = square_box(w // 2, h // 2, min(w, h), w, h)
    if not config.FACE_CROP:
        return centre
    blur = cv2.GaussianBlur(grey, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return centre
    biggest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(biggest)
    if bw * bh < 0.05 * w * h:  # too small to be a face
        return centre
    blob = np.zeros_like(mask)
    cv2.drawContours(blob, [biggest], -1, 255, cv2.FILLED)
    # head width from the upper half only, so shoulders don't count
    rows = [np.flatnonzero(r) for r in blob[y:y + bh // 2] if r.any()]
    head_w = int(np.percentile([r[-1] - r[0] + 1 for r in rows], 90))
    cx = int(np.median([(r[0] + r[-1]) // 2 for r in rows]))
    side = int(1.3 * head_w)
    return square_box(cx, y + side // 2, side, w, h)


def to_input(grey, box):
    """Crop, resize to 64x64, scale to 0..1. Shape (64, 64, 1)."""
    x, y, side = box
    face = cv2.resize(grey[y:y + side, x:x + side], (config.IMG_SIZE, config.IMG_SIZE),
                      interpolation=cv2.INTER_AREA)
    return (face.astype(np.float32) / 255.0)[..., np.newaxis]


def split_groups(n):
    """Group per image in name order. "" marks gap images, which are dropped."""
    groups = np.full(n, "", dtype=object)
    for block in np.array_split(np.arange(n), config.BLOCKS):
        k = len(block)
        a = round(k * (1 - config.VAL_SHARE - config.TEST_SHARE))
        b = round(k * (1 - config.TEST_SHARE))
        groups[block[:max(a - config.GAP, 0)]] = "train"
        groups[block[a:max(b - config.GAP, a)]] = "val"
        groups[block[b:max(k - config.GAP, b)]] = "test"
    return groups


def counts_table(labels, groups, people):
    """Images per person in train / val / test."""
    table = pd.crosstab(np.asarray(people)[labels], groups, rownames=["person"], colnames=["group"])
    table = table.reindex(index=list(people), columns=list(GROUPS), fill_value=0)
    table["total"] = table.sum(axis=1)
    table.loc["total"] = table.sum()
    return table


def spread(indices, n):
    """n indices evenly spread over the list."""
    return [indices[i] for i in np.linspace(0, len(indices) - 1, min(n, len(indices))).astype(int)]


def save_sample_crops(images, labels, groups, sources, people, per_person=8):
    fig, axes = plt.subplots(len(people), per_person, figsize=(per_person * 1.4, len(people) * 1.7),
                             squeeze=False)
    for row, person in enumerate(people):
        picks = spread(np.flatnonzero(labels == row), per_person)
        for col, ax in enumerate(axes[row]):
            ax.axis("off")
            if col < len(picks):
                i = picks[col]
                ax.imshow(images[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"{sources[i].split('/')[-1]}\n{groups[i]}", fontsize=7)
        axes[row][0].text(-8, 32, person, ha="right", va="center", fontsize=9)
    fig.tight_layout()
    path = config.FIGURES_DIR / "sample_crops.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def save_crop_check(items, boxes, people, n=8):
    """Original images with the crop box in red."""
    picks = spread(list(range(len(items))), n)
    fig, axes = plt.subplots(2, (len(picks) + 1) // 2, figsize=(12, 5), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, picks):
        path, label = items[i]
        x, y, side = boxes[i]
        ax.imshow(load_grey(path), cmap="gray")
        ax.add_patch(plt.Rectangle((x, y), side, side, fill=False, edgecolor="red", linewidth=1.5))
        ax.set_title(f"{people[label]} / {path.name}", fontsize=8)
    fig.tight_layout()
    path = config.FIGURES_DIR / "crop_check.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return path


def prepare():
    names = people()
    items = find_images(names)
    labels = np.array([label for _, label in items])
    counts = [int((labels == i).sum()) for i in range(len(names))]
    groups = np.concatenate([split_groups(n) for n in counts])
    positions = np.concatenate([np.arange(n) for n in counts])  # place in the person's name order
    keep = groups != ""  # drop the gap images
    items = [it for it, k in zip(items, keep) if k]
    labels, groups, positions = labels[keep], groups[keep].astype(str), positions[keep]

    images, boxes = [], []
    for path, _ in items:
        grey = load_grey(path)
        box = find_face_box(grey)
        images.append(to_input(grey, box))
        boxes.append(box)
    images = np.stack(images)
    sources = np.array([p.relative_to(config.DATASET_DIR).as_posix() for p, _ in items])

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.NPZ_PATH, images=images, labels=labels, groups=groups,
                        sources=sources, positions=positions, people=np.array(names))

    table = counts_table(labels, groups, names)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.REPORTS_DIR / "counts.csv")
    print("Images per person in each group:")
    print(table, "\n")
    for person in names:
        for group in GROUPS:
            if table.loc[person, group] == 0:
                print(f"Warning: {person} has no {group} images.")

    print("Saved", config.NPZ_PATH.relative_to(config.ROOT), images.shape)
    print("Saved", save_sample_crops(images, labels, groups, sources, names).relative_to(config.ROOT))
    print("Saved", save_crop_check(items, boxes, names).relative_to(config.ROOT))


def load_data(path=config.NPZ_PATH):
    """Return ({"train": (X, y), "val": (X, y), "test": (X, y)}, people)."""
    d = np.load(path)
    split = {g: (d["images"][d["groups"] == g], d["labels"][d["groups"] == g]) for g in GROUPS}
    return split, [str(p) for p in d["people"]]


if __name__ == "__main__":
    prepare()
