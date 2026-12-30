"""Gradio interface of the Garfield comic generator.

This module contains only the interface and the command line; the models are loaded
and run in `garfield_comic.pipeline`. A CUDA GPU is needed for practical speed.

Usage:
    garfield-comic \
        --config configs/sdxl/lora_v3.yaml \
        --lora-dir outputs/garfield_sdxl_lora_v3/epoch_5

    --font FILE.ttf    font of the dialogue
    --share            create a public Gradio link
"""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import gradio as gr

import gradio_client.utils as _gcu

from garfield_comic import pipeline
from garfield_comic import schema as cs

# gradio_client 1.3 (used by Gradio 4.44) fails on JSON schemas that contain booleans,
# which prevents the page from loading. Treat such schemas as "Any".
_gcu_get_type = _gcu.get_type
_gcu_js2pt = _gcu._json_schema_to_python_type


def _safe_get_type(schema):
    return _gcu_get_type(schema) if isinstance(schema, dict) else "Any"


def _safe_js2pt(schema, defs=None):
    if isinstance(schema, bool):
        return "Any"
    return _gcu_js2pt(schema, defs)


_gcu.get_type = _safe_get_type
_gcu._json_schema_to_python_type = _safe_js2pt

DEFAULT_STEPS = 50
DEFAULT_GUIDANCE = 7.0


def _schema_json(schema) -> str:
    return json.dumps(schema, ensure_ascii=False, indent=2)


def generate_comic(idea, seed, sampling_rate, use_clipseg):
    """Button callback: idea -> (strip, schema as JSON, status message)."""
    if not idea or not idea.strip():
        return None, gr.update(), "Type a comic idea first."
    try:
        strip, schema = pipeline.render(idea, seed, DEFAULT_STEPS, DEFAULT_GUIDANCE, sampling_rate, use_clipseg)
        return strip, _schema_json(schema), "Done. Edit the schema below and press “Render from schema” to change the strip."
    except Exception as e:
        traceback.print_exc()
        return None, gr.update(), f"Error: {e}"


def render_from_schema(schema_text, seed, sampling_rate, use_clipseg):
    """Button callback: draw an edited schema without running the language model.

    The schema is validated again (known characters, expressions from the menu) and the
    corrected version is written back to the editor.
    """
    if not schema_text or not schema_text.strip():
        return None, gr.update(), "Generate a comic first (or paste a schema) before rendering from it."
    try:
        raw = json.loads(schema_text)
    except json.JSONDecodeError as e:
        return None, gr.update(), f"Schema is not valid JSON: {e}"
    try:
        n = len(raw.get("panels") or []) or 3
        schema = cs.validate_schema(raw, n_panels=n)
        if not schema["panels"]:
            return None, gr.update(), "Schema has no usable panels (need at least one with a known character)."
        strip = pipeline.render_from_schema(schema, seed, DEFAULT_STEPS, DEFAULT_GUIDANCE, sampling_rate, use_clipseg)
        return strip, _schema_json(schema), "Rendered from your edited schema."
    except Exception as e:
        traceback.print_exc()
        return None, gr.update(), f"Error: {e}"


# Folder with one picture per character, named <name>.png or <name>_<n>.png.
ROSTER_DIR = Path("assets/roster")


def _roster_thumb(name: str):
    """Picture of a character as a PIL image, or None if there is no file for it."""
    from PIL import Image
    low = name.lower()
    matches = []
    for ext in ("png", "jpg", "jpeg", "webp"):
        matches += sorted(ROSTER_DIR.glob(f"{low}.{ext}"))
        matches += sorted(ROSTER_DIR.glob(f"{low}_*.{ext}"))
    for p in matches:
        try:
            return Image.open(p).convert("RGB")
        except Exception:
            pass
    return None


def _build_roster() -> None:
    """Show the characters the model knows."""
    gr.Markdown("**Meet Garfield and his friends!**")
    with gr.Row():
        for name in cs.CAST:
            with gr.Column(min_width=110):
                thumb = _roster_thumb(name)
                if thumb is not None:
                    gr.Image(value=thumb, show_label=False, interactive=False, container=False,
                             height=130, show_download_button=False)
                gr.Markdown(f"<div style='text-align:center'><b>{name}</b></div>")


def build_ui():
    with gr.Blocks(title="Garfield Comic Generator") as demo:
        gr.Markdown("# Garfield Comic Generator\n"
                    "Type an idea and get a 3-panel Garfield strip.")
        with gr.Row():
            with gr.Column(scale=2):
                idea = gr.Textbox(label="Comic idea", lines=2,
                                  placeholder="e.g. Garfield refuses to exercise")
                btn = gr.Button("Generate comic", variant="primary")
                gr.Examples(["Garfield refuses to exercise",
                             "Jon tries to put Garfield on a diet",
                             "Garfield steals Jon's lasagna while Odie watches"], inputs=idea)
                _build_roster()
                with gr.Accordion("Advanced", open=False):
                    seed = gr.Slider(0, 9999, value=42, step=1, label="Seed")
                    rate = gr.Slider(0.0, 1.0, value=0.5, step=0.1,
                                     label="Cross-panel consistency (CSA rate, 0.5 recommended)")
                    clip = gr.Checkbox(value=True,
                                       label="CLIPSeg bubble placement (off = simple heuristic)")
                status = gr.Markdown("")
            with gr.Column(scale=3):
                out_img = gr.Image(label="Your comic", type="pil")
                with gr.Accordion("Schema: edit and re-render", open=False):
                    gr.Markdown("The generated schema appears here. Edit the characters, expressions, "
                                "action, or dialogue and hit **Render from schema** to redraw without "
                                "re-running the writer. Expressions snap to the trained menu and each "
                                "panel's prompt is rebuilt from its fields, so edits stay in-distribution.")
                    out_json = gr.Code(label="comic schema (editable JSON)", language="json",
                                       interactive=True)
                    rerender = gr.Button("Render from schema")
        btn.click(generate_comic, [idea, seed, rate, clip],
                  [out_img, out_json, status])
        rerender.click(render_from_schema, [out_json, seed, rate, clip],
                       [out_img, out_json, status])
    return demo


def main():
    global ROSTER_DIR
    ap = argparse.ArgumentParser(description="Garfield comic generator (web app)")
    ap.add_argument("--config", default="configs/sdxl/lora_v3.yaml")
    ap.add_argument("--lora-dir", default="outputs/garfield_sdxl_lora_v3/epoch_5")
    ap.add_argument("--font", default=None, help="TrueType font of the dialogue")
    ap.add_argument("--roster-dir", default=str(ROSTER_DIR),
                    help="folder with one picture per character")
    ap.add_argument("--share", action="store_true", help="create a public Gradio link")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    ROSTER_DIR = Path(args.roster_dir)
    pipeline.configure(config=args.config, lora_dir=args.lora_dir, font=args.font)
    build_ui().launch(share=args.share, server_port=args.port, server_name="0.0.0.0",
                      show_api=False)


if __name__ == "__main__":
    main()
