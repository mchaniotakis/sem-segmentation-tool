"""Interactive Feature Segmentation Tool — FastAPI backend.

Combines DINOv2 feature extraction, AnyUp upsampling, and Random Forest
classification for interactive image segmentation via brush strokes.
"""

import sys
import os
import uuid
import base64
import io

from dotenv import load_dotenv
load_dotenv()

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Polyfill torch.nn.RMSNorm (missing in PyTorch < 2.4, required by AnyUp)
# ---------------------------------------------------------------------------
if not hasattr(nn, "RMSNorm"):

    class _RMSNorm(nn.Module):
        def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True, **kwargs):
            super().__init__()
            if isinstance(normalized_shape, int):
                normalized_shape = (normalized_shape,)
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(normalized_shape))

        def forward(self, x):
            rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return x / rms * self.weight

    nn.RMSNorm = _RMSNorm

# Add AnyUp repo so we can import from hubconf / anyup package
sys.path.insert(0, "/root/workspace/anyup")

from fastapi import FastAPI, UploadFile, File, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional
from torchvision import transforms
from sklearn.model_selection import train_test_split
from hubconf import anyup as load_anyup

# ── HF token for gated models ─────────────────────────────────────────────
_hf_token = os.environ.get("HF_TOKEN")
if _hf_token:
    from huggingface_hub import login
    login(token=_hf_token)

# ── Model registry ────────────────────────────────────────────────────────
MODEL_REGISTRY = {
    "dinov2-base": {
        "hf_id": "facebook/dinov2-base",
        "loader": "transformers",
        "patch_size": 14,
        "hidden_dim": 768,
        "skip_tokens": 1,
        "display_name": "DINOv2-B/14",
        "kwargs": {},
    },
    "dinov3-vitb16": {
        "hf_id": "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "loader": "transformers",
        "patch_size": 16,
        "hidden_dim": 768,
        "skip_tokens": 5,
        "display_name": "DINOv3-B/16",
        "kwargs": {},
    },
    "dinov3-vitl16": {
        "hf_id": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "loader": "transformers",
        "patch_size": 16,
        "hidden_dim": 1024,
        "skip_tokens": 5,
        "display_name": "DINOv3-L/16",
        "kwargs": {},
    },
    "hibou-l": {
        "hf_id": "histai/hibou-L",
        "loader": "transformers",
        "patch_size": 14,
        "hidden_dim": 1024,
        "skip_tokens": 5,
        "display_name": "Hibou-L (pathology)",
        "kwargs": {"trust_remote_code": True},
    },
    "virchow2": {
        "hf_id": "paige-ai/Virchow2",
        "loader": "timm",
        "patch_size": 14,
        "hidden_dim": 1280,
        "skip_tokens": 5,
        "display_name": "Virchow2 (pathology)",
        "kwargs": {},
    },
    "uni2-h": {
        "hf_id": "MahmoodLab/UNI2-h",
        "loader": "timm",
        "patch_size": 14,
        "hidden_dim": 1536,
        "skip_tokens": 9,
        "display_name": "UNI2-H (pathology)",
        "kwargs": {
            "img_size": 224,
            "patch_size": 14,
            "depth": 24,
            "num_heads": 24,
            "init_values": 1e-5,
            "embed_dim": 1536,
            "mlp_ratio": 2.66667 * 2,
            "num_classes": 0,
            "no_embed_class": True,
            "reg_tokens": 8,
            "dynamic_img_size": True,
        },
    },
    "sam2-hiera-t": {
        "hf_id": "facebook/sam2.1-hiera-tiny",
        "loader": "sam2",
        "patch_size": 16,
        "hidden_dim": 256,
        "skip_tokens": 0,
        "display_name": "SAM2.1 Hiera-T",
        "kwargs": {},
    },
    "sam2-hiera-l": {
        "hf_id": "facebook/sam2.1-hiera-large",
        "loader": "sam2",
        "patch_size": 16,
        "hidden_dim": 256,
        "skip_tokens": 0,
        "display_name": "SAM2.1 Hiera-L",
        "kwargs": {},
    },
}

# Try GPU-accelerated RF, fall back to sklearn
try:
    from cuml.ensemble import RandomForestClassifier

    _RF_KWARGS = {"n_estimators": 100, "max_depth": 12, "random_state": 42}
    _RF_NAME = "cuML Random Forest"
except ImportError:
    from sklearn.ensemble import RandomForestClassifier

    _RF_KWARGS = {"n_estimators": 100, "max_depth": 12, "random_state": 42, "n_jobs": -1}
    _RF_NAME = "sklearn Random Forest"

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

CLASSIFIER_OPTIONS = {
    "random-forest": {"display_name": _RF_NAME, "available": True},
    "catboost": {"display_name": "CatBoost (GPU)", "available": CatBoostClassifier is not None},
}

# ── Config ──────────────────────────────────────────────────────────────────
ALLOWED_IMG_SIZES = {224, 336, 448, 560, 672}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── FastAPI app ─────────────────────────────────────────────────────────────
app = FastAPI()
_here = os.path.dirname(os.path.abspath(__file__))
app.mount("/static", StaticFiles(directory=os.path.join(_here, "static")), name="static")

# ── Global state ────────────────────────────────────────────────────────────
sessions: dict = {}
loaded_models: dict[str, nn.Module] = {}
anyup_model = None
_normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
)


def get_vit_model(model_id: str) -> nn.Module:
    """Load and cache a ViT model on first use."""
    if model_id in loaded_models:
        return loaded_models[model_id]
    cfg = MODEL_REGISTRY[model_id]
    if cfg["loader"] == "transformers":
        from transformers import AutoModel
        model = AutoModel.from_pretrained(cfg["hf_id"], **cfg["kwargs"]).to(DEVICE).eval()
    elif cfg["loader"] == "timm":
        import timm
        extra = dict(cfg["kwargs"])
        if model_id in ("virchow2", "uni2-h"):
            from timm.layers import SwiGLUPacked
            extra["mlp_layer"] = SwiGLUPacked
            extra["act_layer"] = torch.nn.SiLU
        extra.setdefault("dynamic_img_size", True)
        model = timm.create_model(
            "hf-hub:" + cfg["hf_id"], pretrained=True, **extra
        ).to(DEVICE).eval()
    elif cfg["loader"] == "sam2":
        from transformers import Sam2Model
        model = Sam2Model.from_pretrained(cfg["hf_id"], **cfg["kwargs"]).to(DEVICE).eval()
    loaded_models[model_id] = model
    return model


def extract_features(model, img_tensor, model_cfg, img_size):
    """Run ViT and return spatial feature grid (1, C, h_p, w_p)."""
    if model_cfg["loader"] == "sam2":
        # SAM2 Hiera expects 1024x1024; outputs FPN maps already in (B,C,H,W)
        sam_input = F.interpolate(img_tensor, size=(1024, 1024), mode="bilinear", align_corners=False)
        out = model.vision_encoder(sam_input)
        # Stride-16 FPN features: (B, 256, 64, 64)
        return out.fpn_hidden_states[2]

    skip = model_cfg["skip_tokens"]
    ps = model_cfg["patch_size"]
    h_p = w_p = img_size // ps

    if model_cfg["loader"] == "transformers":
        out = model(pixel_values=img_tensor)
        tokens = out.last_hidden_state[:, skip:, :]
    else:  # timm
        tokens = model.forward_features(img_tensor)[:, skip:, :]

    return tokens.permute(0, 2, 1).reshape(1, -1, h_p, w_p)


@app.on_event("startup")
async def _load_models():
    global anyup_model
    print("[startup] Loading AnyUp …")
    anyup_model = load_anyup(pretrained=True, device=DEVICE)
    anyup_model.eval()
    print(f"[startup] AnyUp ready on {DEVICE}")


def make_pca_rgb(features, c0=0, c1=1, c2=2):
    """Build a base64-encoded JPEG from 3 PCA component channels."""
    pca_rgb = features[:, :, [c0, c1, c2]].cpu().numpy()
    for ch in range(3):
        ch_min, ch_max = pca_rgb[:, :, ch].min(), pca_rgb[:, :, ch].max()
        if ch_max - ch_min > 0:
            pca_rgb[:, :, ch] = (pca_rgb[:, :, ch] - ch_min) / (ch_max - ch_min) * 255
        else:
            pca_rgb[:, :, ch] = 0
    emb_img = Image.fromarray(pca_rgb.astype(np.uint8), mode="RGB")
    emb_buf = io.BytesIO()
    emb_img.save(emb_buf, format="JPEG", quality=90)
    return base64.b64encode(emb_buf.getvalue()).decode()


def _sample_points(points: list[tuple[int, int]], max_points: int = 256) -> list[tuple[int, int]]:
    if len(points) <= max_points:
        return points
    idx = np.linspace(0, len(points) - 1, num=max_points, dtype=int)
    return [points[i] for i in idx]


def _chunked_min_distances(coords: torch.Tensor, points: torch.Tensor, chunk_size: int = 65536) -> torch.Tensor:
    mins = []
    for start in range(0, coords.shape[0], chunk_size):
        chunk = coords[start:start + chunk_size]
        dists = torch.cdist(chunk, points)
        mins.append(dists.min(dim=1).values)
    return torch.cat(mins, dim=0)


def build_spatial_priors(
    pos: list[tuple[int, int]],
    neg: list[tuple[int, int]],
    height: int,
    width: int,
    device: torch.device | str,
) -> torch.Tensor:
    pos_points = _sample_points(pos)
    neg_points = _sample_points(neg)

    ys = torch.arange(height, device=device, dtype=torch.float32)
    xs = torch.arange(width, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)

    pos_tensor = torch.tensor(pos_points, dtype=torch.float32, device=device)
    neg_tensor = torch.tensor(neg_points, dtype=torch.float32, device=device)

    pos_dist = _chunked_min_distances(coords, pos_tensor).reshape(height, width)
    neg_dist = _chunked_min_distances(coords, neg_tensor).reshape(height, width)

    diag = float(np.hypot(height, width)) or 1.0
    sigma = max(diag * 0.1, 1.0)
    pos_affinity = torch.exp(-pos_dist / sigma)
    neg_affinity = torch.exp(-neg_dist / sigma)
    return torch.stack([pos_affinity, neg_affinity], dim=-1)


def balance_labeled_pixels(pos: list[tuple[int, int]], neg: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    sample_size = min(len(pos), len(neg))
    if sample_size == 0:
        return [], []

    if len(pos) > sample_size:
        pos_idx = np.linspace(0, len(pos) - 1, num=sample_size, dtype=int)
        pos = [pos[i] for i in pos_idx]
    if len(neg) > sample_size:
        neg_idx = np.linspace(0, len(neg) - 1, num=sample_size, dtype=int)
        neg = [neg[i] for i in neg_idx]
    return pos, neg


def build_classifier(name: str, n_estimators: Optional[int], max_depth: Optional[int]):
    if name not in CLASSIFIER_OPTIONS:
        raise ValueError(f"Unknown classifier: {name}")
    if not CLASSIFIER_OPTIONS[name]["available"]:
        raise ValueError(f"Classifier unavailable: {CLASSIFIER_OPTIONS[name]['display_name']}")

    if name == "random-forest":
        rf_kwargs = dict(_RF_KWARGS)
        if n_estimators is not None:
            rf_kwargs["n_estimators"] = max(50, min(500, n_estimators))
        if max_depth is not None:
            rf_kwargs["max_depth"] = max(4, min(30, max_depth))
        return RandomForestClassifier(**rf_kwargs)

    cb_kwargs = {
        "iterations": max(50, min(500, n_estimators if n_estimators is not None else 200)),
        "depth": max(4, min(12, max_depth if max_depth is not None else 8)),
        "loss_function": "Logloss",
        "verbose": False,
        "random_seed": 42,
        "allow_writing_files": False,
    }
    if DEVICE == "cuda":
        cb_kwargs["task_type"] = "GPU"
    return CatBoostClassifier(**cb_kwargs)


# ── Routes ──────────────────────────────────────────────────────────────────


@app.get("/")
async def index():
    return FileResponse(os.path.join(_here, "static", "index.html"))


@app.get("/api/models")
async def list_models():
    return [
        {"id": k, "display_name": v["display_name"]}
        for k, v in MODEL_REGISTRY.items()
    ]


@app.get("/api/classifiers")
async def list_classifiers():
    return [
        {"id": k, "display_name": v["display_name"], "available": v["available"]}
        for k, v in CLASSIFIER_OPTIONS.items()
    ]


class SegmentRequest(BaseModel):
    session_id: str
    positive_pixels: List[List[int]]
    negative_pixels: List[List[int]]
    classifier: Optional[str] = "random-forest"
    n_estimators: Optional[int] = None
    max_depth: Optional[int] = None


@app.post("/api/upload")
async def upload_image(
    file: UploadFile = File(...),
    model_id: str = Query("dinov2-base"),
    img_size: int = Query(448),
    pca_dim: int = Query(64),
):
    if model_id not in MODEL_REGISTRY:
        return JSONResponse({"error": f"Unknown model: {model_id}"}, status_code=400)
    if img_size not in ALLOWED_IMG_SIZES:
        return JSONResponse({"error": f"Invalid img_size: {img_size}"}, status_code=400)
    pca_dim = max(3, min(128, pca_dim))
    cfg = MODEL_REGISTRY[model_id]

    try:
        vit = get_vit_model(model_id)
    except Exception as e:
        return JSONResponse(
            {"error": f"Failed to load {cfg['display_name']}: {e}"}, status_code=500
        )

    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    image = image.resize((img_size, img_size), Image.LANCZOS)

    # Base-64 display image
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    display_b64 = base64.b64encode(buf.getvalue()).decode()

    # Tensor
    img_tensor = transforms.ToTensor()(image).unsqueeze(0).to(DEVICE)
    dino_input = _normalize(img_tensor)

    with torch.no_grad():
        # ViT → patch tokens → spatial feature grid
        features = extract_features(vit, dino_input, cfg, img_size)

        # AnyUp → dense upsampled features
        upsampled = anyup_model(
            dino_input, features, output_size=(img_size, img_size), q_chunk_size=256
        )

    # Keep dense AnyUp features for segmentation, and derive PCA only for visualization.
    dense_features = upsampled.squeeze(0).permute(1, 2, 0).contiguous()

    # PCA  (covariance on GPU, cheap for C×C matrix)
    C = upsampled.shape[1]
    feat_flat = dense_features.reshape(-1, C)
    mean = feat_flat.mean(0)
    centered = feat_flat - mean
    cov = (centered.T @ centered) / (feat_flat.shape[0] - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    components = eigenvectors[:, -pca_dim:].flip(-1)
    pca_features = (centered @ components).reshape(img_size, img_size, pca_dim)

    # PCA-3 RGB visualization
    emb_b64 = make_pca_rgb(pca_features)

    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "dense_features": dense_features,
        "viz_features": pca_features,
        "pca_dim": pca_dim,
        "feature_dim": C,
        "width": img_size,
        "height": img_size,
    }

    return JSONResponse(
        {
            "session_id": session_id,
            "display_image": display_b64,
            "embedding_image": emb_b64,
            "width": img_size,
            "height": img_size,
        }
    )


@app.post("/api/segment")
async def segment(req: SegmentRequest):
    session = sessions.get(req.session_id)
    if session is None:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    features = session["dense_features"]
    H, W = session["height"], session["width"]

    pos = [(x, y) for x, y in req.positive_pixels if 0 <= x < W and 0 <= y < H]
    neg = [(x, y) for x, y in req.negative_pixels if 0 <= x < W and 0 <= y < H]
    if not pos or not neg:
        return JSONResponse(
            {"error": "Need both positive and negative pixels"}, status_code=400
        )

    classifier_name = req.classifier or "random-forest"

    spatial_priors = build_spatial_priors(pos, neg, H, W, features.device)
    augmented_features = torch.cat([features, spatial_priors], dim=-1)

    train_pos, train_neg = balance_labeled_pixels(pos, neg)
    pos_t = torch.tensor(train_pos, dtype=torch.long, device=features.device)
    neg_t = torch.tensor(train_neg, dtype=torch.long, device=features.device)

    X = torch.cat(
        [
            augmented_features[pos_t[:, 1], pos_t[:, 0]],
            augmented_features[neg_t[:, 1], neg_t[:, 0]],
        ]
    ).cpu().numpy()
    y = np.concatenate([np.ones(len(train_pos)), np.zeros(len(train_neg))])

    # Train / val split (with safe fallback)
    try:
        if len(X) >= 10 and min(len(train_pos), len(train_neg)) >= 2:
            X_tr, X_va, y_tr, y_va = train_test_split(
                X, y, test_size=0.15, random_state=42, stratify=y
            )
        else:
            raise ValueError("too few")
    except ValueError:
        X_tr, X_va, y_tr, y_va = X, X, y, y

    try:
        clf = build_classifier(classifier_name, req.n_estimators, req.max_depth)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    clf.fit(X_tr, y_tr)

    train_acc = float(clf.score(X_tr, y_tr))
    val_acc = float(clf.score(X_va, y_va))

    # Predict entire image
    all_feats = augmented_features.reshape(-1, augmented_features.shape[-1]).cpu().numpy()
    probs = clf.predict_proba(all_feats)
    # Ensure we get the positive-class column
    pos_idx = list(clf.classes_).index(1.0)
    prob_map = (probs[:, pos_idx] * 255).astype(np.uint8).reshape(H, W)

    mask_img = Image.fromarray(prob_map, mode="L")
    buf = io.BytesIO()
    mask_img.save(buf, format="PNG")
    mask_b64 = base64.b64encode(buf.getvalue()).decode()

    return JSONResponse(
        {
            "mask_image": mask_b64,
            "train_acc": round(train_acc, 4),
            "val_acc": round(val_acc, 4),
        }
    )


@app.get("/api/pca-viz")
async def pca_viz(
    session_id: str = Query(...),
    c0: int = Query(0),
    c1: int = Query(1),
    c2: int = Query(2),
):
    session = sessions.get(session_id)
    if session is None:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    pca_dim = session["pca_dim"]
    for c in (c0, c1, c2):
        if not (0 <= c < pca_dim):
            return JSONResponse(
                {"error": f"Component {c} out of range [0, {pca_dim})"}, status_code=400
            )
    emb_b64 = make_pca_rgb(session["viz_features"], c0, c1, c2)
    return JSONResponse({"embedding_image": emb_b64})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8666)
