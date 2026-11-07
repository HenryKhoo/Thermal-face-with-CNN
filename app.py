"""Gradio app. Train tab runs the steps in README order, Test tab checks one face."""
import shutil

import gradio as gr
import numpy as np

import config
import model
import prepare
import train


def run_prepare():
    """Step 1, same as python prepare.py."""
    try:
        prepare.prepare()
    except (SystemExit, FileNotFoundError) as e:
        return gr.Column(visible=False), f"Could not prepare the data: {e}", None, None, None
    d = np.load(config.NPZ_PATH)
    people = [str(p) for p in d["people"]]
    table = prepare.counts_table(d["labels"], d["groups"], people).reset_index()
    status = f"Saved `data/faces_64.npz`: {len(d['labels'])} faces of {len(people)} people."
    return (gr.Column(visible=True), status, table,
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
            None, None)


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


def predict_face(image):
    if image is None:
        return "Upload a thermal image first."
    if not (config.MODEL_PATH.exists() and config.NPZ_PATH.exists()):
        return "No model yet. Do step 1, then Train."
    return model.predict(image)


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
        with gr.Row():
            upload = gr.Image(label="Thermal face", type="numpy", image_mode="L")
            result = gr.Label(label="Who is it?", num_top_classes=3)
        with gr.Row():
            predict_btn = gr.Button("Predict", variant="primary", scale=0)

    prepare_btn.click(run_prepare, outputs=[prep_out, prep_status, counts, crops, check])
    model_btn.click(run_check_model, outputs=[model_out, model_status, layers])
    train_btn.click(train_model, inputs=[epochs, learning_rate, dropout], outputs=[log, curves, summary])
    predict_btn.click(predict_face, inputs=upload, outputs=result)
    page = [prep_out, prep_status, counts, crops, check, model_out, model_status, layers,
            epochs, learning_rate, dropout, log, curves, summary, upload, result]
    reset_btn.click(reset, outputs=page)
    clear_btn.click(clear_all, outputs=page)


if __name__ == "__main__":
    app.launch(theme=THEME)
