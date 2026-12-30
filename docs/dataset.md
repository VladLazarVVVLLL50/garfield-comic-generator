# The dataset

| Stage | Result | Code |
|---|---|---|
| Collection | 17,397 daily and Sunday strips, 1978–2026 | [`scrape_strips.py`](../scripts/dataset/scrape_strips.py) |
| Exploration | sizes, colours, strips per year | [`01_eda_dataset_overview.ipynb`](../notebooks/01_eda_dataset_overview.ipynb) |
| Filtering | 3 clusters + strips without a cluster | [`02_visual_pattern_clustering.ipynb`](../notebooks/02_visual_pattern_clustering.ipynb) |
| Slicing | 20,445 square panels, 768×768 | [`build_panel_dataset.py`](../scripts/dataset/build_panel_dataset.py) |
| Captioning | one caption for each panel | [`caption_panels_qwen3vl.py`](../scripts/captioning/caption_panels_qwen3vl.py) |

The strips are protected by copyright, so the dataset is not part of this repository.

## Filtering

The layout of the strips changed often in 48 years. Every strip was encoded with CLIP ViT-B/32, and the vectors were grouped with HDBSCAN:

| Group | Strips | Content |
|---|---|---|
| Cluster 0 | 339 | Garfield watching TV |
| Cluster 1 | 6,484 | the classic layout with three panels |
| Cluster 2 | 879 | Sunday strips |
| No cluster | 9,695 | all other layouts |

Clusters 0 and 1 have three panels of equal size, so they can be cut without errors. They were used for training.

## Captions

Qwen3-VL-8B describes every panel in JSON: the visible figures, the known characters with their expressions, the dialogue and the action. Listing the figures before the names reduces the number of characters that are named without being in the picture.

```
grfld, Garfield looks half-lidded, smiling; Garfield lounging on a blue chair, arms crossed, speech bubble
```

- `grfld` is the trigger word of the LoRA.
- `speech bubble` is present only if the panel has dialogue. It is left out in generation, so the model draws panels without text.

**Expressions.** In the first version, expressions were free text. The captions had 2,785 different expressions for Garfield alone, and the model learned to ignore them. The final version uses a closed menu with a state of the eyes (closed, wide-eyed, half-lidded) and a state of the mouth (smiling, neutral, angry, open).

**Variation.** During training, [`caption_builder.py`](../garfield_diffusion/data/caption_builder.py) changes the order of the characters and adds short descriptions ("a slim pink cat with red lips"), so the model sees a slightly different caption every epoch.

## Imbalance

| Character | Panels | Share |
|---|---|---|
| Garfield | 19,486 | 95.3% |
| Jon | 12,195 | 59.6% |
| Odie | 1,253 | 6.1% |
| Liz | 912 | 4.5% |
| Arlene | 488 | 2.4% |
| Nermal | 240 | 1.2% |

Panels with rare characters are drawn more often in training, up to 15 times.

## Format

`data/sdxl_panels/metadata.full.jsonl` has one JSON object per panel: `file_name`, `text` (caption), `visual` (caption without the trigger word and the bubble tag), `dialogue`, `characters`, `n_characters`, `panel` (1–3), `cluster`, `date`.
