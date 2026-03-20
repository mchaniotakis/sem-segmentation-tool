# Interactive Feature Segmentation Tool

Interactive image segmentation using DINOv2/DINOv3 features, AnyUp upsampling, and Random Forest or CatBoost classification. Paint brush strokes on an image and get real-time segmentation masks.

## Supported Models

- **DINOv2-B/14**, **DINOv3-B/16**, **DINOv3-L/16** — general-purpose vision transformers
- **Hibou-L**, **Virchow2**, **UNI2-H** — pathology-specific models
- **SAM2.1 Hiera-T/L** — Segment Anything 2 encoders

## Setup

```bash
pip install -r requirements.txt
```

A HuggingFace token is required for gated models (Virchow2, UNI2-H). Add it to a `.env` file:

```
HF_TOKEN=hf_your_token_here
```

The [AnyUp](https://github.com/naver/anyup) repo must be cloned to `/root/workspace/anyup`.

## Usage

```bash
./run.sh
```

Then open http://localhost:8666 in your browser.

1. Select a model and image size, then upload an image
2. Paint **positive** (green) strokes on the region you want to segment
3. Paint **negative** (red) strokes on the background
4. The segmentation mask updates automatically after each stroke

### Keyboard Shortcuts

| Key | Action              |
|-----|---------------------|
| P   | Positive brush mode |
| N   | Negative brush mode |
| E   | Toggle PCA embedding view |
