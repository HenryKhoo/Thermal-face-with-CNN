"""Gradio app. Train tab runs the steps in README order, Test tab checks one face."""
import math
import shutil
import gradio as gr
import numpy as np

import config
import evaluate
import model
import prepare
import train

# Plain names for the step 1 table
GROUP_NAMES = {"train": "Training (learns)", "val": "Validation (checks)", "test": "Test (final score)",
               "total": "All"}


def run_prepare():
    """Step 1, same as python prepare.py."""
    try:
        prepare.prepare()
    except (SystemExit, FileNotFoundError) as e:
        return gr.Column(visible=False), f"Could not prepare the data: {e}", None, None, None
    d = np.load(config.NPZ_PATH)
    people = [str(p) for p in d["people"]]
    table = prepare.counts_table(d["labels"], d["groups"], people)
    n = table.loc["total"]
    status = (f"Saved `data/faces_64.npz`: {n['total']} faces of {len(people)} people.\n\n"
              f"**The model learns from {n['train']} images ({n['train'] / n['total']:.0%}).** "
              f"The other {n['val'] + n['test']} are never learned from: {n['val']} check it while training "
              f"(validation) and {n['test']} give the final score (test).")
    return (gr.Column(visible=True), status, table.rename(columns=GROUP_NAMES).reset_index(),
            str(config.FIGURES_DIR / "sample_crops.png"), str(config.FIGURES_DIR / "crop_check.png"))


def run_check_model():
    """Step 2, same as python model.py."""
    if not config.NPZ_PATH.exists():
        return gr.Column(visible=False), "No prepared data yet. Do step 1 first.", None
    text, loss = model.check_model()
    status = f"Saved `reports/model_summary.txt`. One training step OK, loss {loss:.3f}."
    return gr.Column(visible=True), status, text


def reset():
    """Clear the page. Saved files stay."""
    return (gr.Column(visible=False), "", None, None, None,
            gr.Column(visible=False), "", None,
            config.EPOCHS, config.LEARNING_RATE, config.DROPOUT, "", None, "",
            None, None, "",
            "", gr.Column(visible=False), None, None, None, None, None)


def clear_all():
    """Clear the page and delete the saved data, model and reports. Datasets/ stays."""
    config.NPZ_PATH.unlink(missing_ok=True)
    config.MODEL_PATH.unlink(missing_ok=True)
    shutil.rmtree(config.REPORTS_DIR, ignore_errors=True)
    gr.Info("Deleted the data, model and reports. Start again at step 1.")
    return reset()


def train_model(epochs, learning_rate, dropout):
    if not config.NPZ_PATH.exists():
        return "No prepared data yet. Do step 1 first.", None, ""
    history, fig = train.train(epochs, learning_rate, dropout)
    rows = [f"epoch {i + 1}: train accuracy {a:.3f}, val accuracy {v:.3f}"
            for i, (a, v) in enumerate(zip(history["accuracy"], history["val_accuracy"]))]
    return "Saved models/model.keras.\n" + "\n".join(rows), fig, train.describe(history)


def run_evaluate():
    """Test tab results on all test faces, same as python evaluate.py."""
    if not (config.MODEL_PATH.exists() and config.NPZ_PATH.exists()):
        return gr.Column(visible=False), "No model yet. Do step 1, then Train.", None, None, None, None, None
    r = evaluate.evaluate("test")
    return (gr.Column(visible=True), "\n\n".join(r["summary"]), r["per_person"], r["cutoffs"],
            str(r["confusion"]), str(r["reliability"]), str(r["wrong"]) if r["wrong"] else None)


def result_card(person, score):
    """Recognised person and confidence in a coloured card: green sure, orange fairly sure, red unsure."""
    color = "#1e8e3e" if score >= 0.9 else "#e37400" if score >= 0.7 else "#d93025"
    return (f'<div style="border-left: 8px solid {color}; background: {color}22; border-radius: 8px; '
            f'padding: 14px 18px">'
            f'<div style="font-size: 14px; opacity: 0.7">Recognised as</div>'
            f'<div style="font-size: 36px; font-weight: 700; color: {color}">{person}</div>'
            f'<div style="font-size: 22px; font-weight: 600">Confidence {score:.1%}</div>'
            f'<div style="font-size: 12px; opacity: 0.7">Green 90% or more, orange 70 to 90%, red below 70%</div>'
            f'</div>')


def score_text(p):
    """Score in %, tiny ones written out in full (0.000000000000011%) instead of rounded to 0%."""
    if p <= 0:
        return "0% (too small for the computer to store)"
    pct = p * 100
    places = max(2, 1 - math.floor(math.log10(pct)))  # enough places to show 2 digits
    return f"{pct:.{places}f}%"


def score_table(probs):
    """All people, highest first."""
    cell = 'style="padding: 4px 12px"'
    rows = "".join(f'<tr><td {cell}>{person}</td><td {cell}>{score_text(p)}</td></tr>'
                   for person, p in sorted(probs.items(), key=lambda item: item[1], reverse=True))
    return (f'<table style="width: 100%; font-family: monospace">'
            f'<tr><th {cell} align="left">person</th><th {cell} align="left">score</th></tr>{rows}</table>')


def predict_face(image):
    if image is None:
        return None, "<p>Upload a thermal image first.</p>"
    if not (config.MODEL_PATH.exists() and config.NPZ_PATH.exists()):
        return None, "<p>No model yet. Do step 1, then Train.</p>"
    probs = model.predict(image)
    return score_table(probs), result_card(*model.confidence(probs))


# Default font, grey and black only
THEME = gr.themes.Default(primary_hue="neutral", neutral_hue="neutral").set(
    button_primary_background_fill="*neutral_800",
    button_primary_background_fill_hover="*neutral_700",
    button_primary_text_color="white",
    slider_color="*neutral_700",
)

with gr.Blocks(title="Thermal face CNN") as app:
    with gr.Row():
        gr.Markdown("# Thermal face recognition")
        reset_btn = gr.Button("Reset", size="sm", scale=0)
        clear_btn = gr.Button("Clear all", size="sm", scale=0)

    with gr.Tab("Train"):
        gr.Markdown("### 1. Prepare data\nThe raw images are already in `Datasets/train`, `val` and `test`, "
                    "one folder per person. This step crops every face and saves them in one file.")
        with gr.Row():
            prepare_btn = gr.Button("Prepare data", variant="primary", scale=0)
        prep_status = gr.Markdown()
        with gr.Column(visible=False) as prep_out:
            counts = gr.Dataframe(label="Images per person and group", interactive=False)
            with gr.Row():
                crops = gr.Image(label="Sample crops", type="filepath", interactive=False)
                check = gr.Image(label="Crop check (red box = crop)", type="filepath", interactive=False)

        gr.Markdown("### 2. Check model\nBuild the CNN and train it on one batch.")
        with gr.Row():
            model_btn = gr.Button("Check model", variant="primary", scale=0)
        model_status = gr.Markdown()
        with gr.Column(visible=False) as model_out:
            layers = gr.Code(label="Layers", language=None, interactive=False)

        gr.Markdown("### 3. Train")
        with gr.Row():
            epochs = gr.Slider(1, 50, value=config.EPOCHS, step=1, label="Epochs")
            learning_rate = gr.Slider(0.0001, 0.01, value=config.LEARNING_RATE, label="Learning rate")
            dropout = gr.Slider(0.0, 0.8, value=config.DROPOUT, step=0.05, label="Dropout")
        with gr.Row():
            train_btn = gr.Button("Train", variant="primary", scale=0)
        summary = gr.Markdown()
        log = gr.Textbox(label="Log", lines=6)
        curves = gr.Plot(label="Accuracy and loss")

    with gr.Tab("Test"):
        gr.Markdown("### One face")
        with gr.Row():
            upload = gr.Image(label="Thermal face", type="numpy", image_mode="L", scale=2)
            with gr.Column(scale=3):  # result side a bit wider than the image
                verdict = gr.HTML()
                with gr.Accordion("Scores for all people", open=False):
                    gr.Markdown("Each person's share of the vote, highest first.")
                    result = gr.HTML()
        with gr.Row():
            predict_btn = gr.Button("Predict", variant="primary", scale=0)

        with gr.Accordion("Evaluate all test faces", open=False):
            gr.Markdown("Score the trained model on every test image. It never learned from them.")
            with gr.Row():
                eval_btn = gr.Button("Evaluate", variant="primary", scale=0)
            eval_status = gr.Markdown()
            with gr.Column(visible=False) as eval_out:
                with gr.Row():
                    per_person = gr.Dataframe(label="Precision, recall and F1 per person", interactive=False)
                    with gr.Column():
                        cutoffs = gr.Dataframe(label="Trust only answers at or above the cutoff",
                                               interactive=False)
                        reliability = gr.Image(label="Reliability", type="filepath", interactive=False,
                                               height=450)
                confusion = gr.Image(label="Confusion matrix", type="filepath", interactive=False, height=750)
                wrong = gr.Image(label="Wrong faces (empty = none)", type="filepath", interactive=False)

    prepare_btn.click(run_prepare, outputs=[prep_out, prep_status, counts, crops, check])
    model_btn.click(run_check_model, outputs=[model_out, model_status, layers])
    train_btn.click(train_model, inputs=[epochs, learning_rate, dropout], outputs=[log, curves, summary])
    eval_btn.click(run_evaluate,
                   outputs=[eval_out, eval_status, per_person, cutoffs, confusion, reliability, wrong])
    predict_btn.click(predict_face, inputs=upload, outputs=[result, verdict])
    page = [prep_out, prep_status, counts, crops, check, model_out, model_status, layers,
            epochs, learning_rate, dropout, log, curves, summary, upload, result, verdict,
            eval_status, eval_out, per_person, cutoffs, confusion, reliability, wrong]
    reset_btn.click(reset, outputs=page)
    clear_btn.click(clear_all, outputs=page)


if __name__ == "__main__":
    app.launch(theme=THEME)
