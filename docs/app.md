# The application

The app turns a short idea into a finished three-panel strip. Three models are loaded once and kept in memory.

| Step | Model | Module |
|---|---|---|
| Idea → script of the strip | Qwen2.5-7B-Instruct | [`garfield_comic/schema.py`](../garfield_comic/schema.py) |
| Script → three panels | SDXL + Garfield LoRA + Consistent Self-Attention | [`garfield_comic/pipeline.py`](../garfield_comic/pipeline.py) |
| Panels → dialogue bubbles | CLIPSeg (finds the speaker) + Pillow (draws the bubble) | [`garfield_comic/bubbles.py`](../garfield_comic/bubbles.py) |
| Interface | Gradio | [`garfield_comic/app.py`](../garfield_comic/app.py) |

## 1. Script

The language model answers with JSON. Each panel has the characters, their expressions, the action and the dialogue:

```json
{
  "characters": ["Garfield", "Odie"],
  "action": "Garfield sitting on the floor, Odie standing",
  "dialogue": [{"speaker": "Garfield", "text": "Odie, prepare to lose."}],
  "prompt": "grfld, Garfield, a fat orange cat, with half-lidded eyes and neutral, ..."
}
```

The answer is never used directly. `validate_schema` corrects every field first:

- **Characters:** only the six known characters are kept, at most three in a panel. If the idea says "only Garfield", nobody else appears.
- **Expressions:** each one is mapped to the closed menu used in training (`expression_taxonomy.py`).
- **Dialogue:** a line can only belong to a character present in that panel.
- **Prompt:** it is rebuilt from the other fields with the same function that writes the training captions (`caption_builder.py`), so the image model always receives the format it was trained on.

The action stays free text. This lets the user ask for things that never appear in the comic.

## 2. Panels

The three prompts are rendered as one batch at 768×768, with 50 steps and guidance 7.

- All panels start from the same noise, which keeps the framing and the background similar.
- [Consistent Self-Attention](https://arxiv.org/abs/2405.01434) lets each panel look at image tokens of the other panels. It starts after 5 steps, so the composition of each panel is decided first.
- The model is asked for panels without text. All text is added in the next step.

## 3. Dialogue

Animals think and people speak, as in the comic: Garfield, Odie, Arlene and Nermal get thought clouds, Jon and Liz get speech bubbles.

CLIPSeg receives the finished panel and a short description of the speaker ("an orange cat") and returns a heat map. The tail of the bubble points to its maximum, moved up towards the head. If CLIPSeg is switched off or fails, the panel is divided into equal columns, one for each speaker.

## Options in the interface

| Option | Default | Effect |
|---|---|---|
| Seed | 42 | the same idea and seed give the same strip |
| Cross-panel consistency | 0.5 | share of tokens exchanged between panels |
| CLIPSeg bubble placement | on | off = placement by columns |
| Schema (editable JSON) | – | change the script and press **Render from schema** to draw it again without the language model |
