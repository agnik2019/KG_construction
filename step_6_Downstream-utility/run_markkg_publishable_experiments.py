#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publishable MarkKG downstream utility experiments.

Goal
----
Run paper-style multimodal + KG experiments for Kickstarter success prediction:
  1) ResNet152 + RoBERTa baseline without KG
  2) ResNet152 + RoBERTa + MarkKG-TransE
  3) ResNet152 + RoBERTa + MarkKG-RotatE
  4) ResNet152 + RoBERTa + MarkKG-DistMult

This script adapts the mechanism from knowledge-infused multimodal learning:
  - text encoder: RoBERTa
  - image encoder: ResNet152
  - KG: YOUR CUSTOM MarkKG, not ConceptNet
  - KG embedding models: TransE / RotatE / DistMult / ComplEx trained directly on MarkKG
  - retrieval: top-k MarkKG triples by SBERT semantic search or TF-IDF
  - fusion: projection + multi-head cross-attention over multimodal and KG tokens

It is designed for large Kickstarter CSVs. It caches expensive features so repeated
KGE/seed runs are much faster.

Expected CSV columns
--------------------
Kickstarter CSV must contain at least:
  project_id, name, blurb, category, success_label
Optional columns:
  image_path, blip_caption, image_caption, generated_caption, caption

MarkKG CSV must contain one equivalent set:
  head, relation, tail
or source/predicate/target, src/rel/dst, subject/predicate/object.

Install
-------
pip install pandas numpy tqdm pillow scikit-learn sentence-transformers transformers torchvision torch pykeen

Example
-------
CUDA_VISIBLE_DEVICES=0 nohup python -u run_markkg_publishable_experiments.py \
  --kickstarter_csv /home/asaha8/Adobe_phase_2/downstream-utility/kickstarter_2025_clean.csv \
  --kg_csv /home/asaha8/Adobe_phase_2/Journal-submission/markKG.csv \
  --image_dir /home/asaha8/Adobe_phase_2/downstream-utility/kickstarter_2025_images \
  --out_dir /home/asaha8/Adobe_phase_2/downstream-utility/markkg_publishable_runs \
  --require_images \
  --top_k 10 \
  --retrieval_mode sbert \
  --kge_models TransE RotatE DistMult \
  --kg_embedding_dimension 256 \
  --kg_epochs 200 \
  --seeds 42 \
  --fusion_epochs 15 \
  --fusion_batch_size 256 \
  > /home/asaha8/Adobe_phase_2/downstream-utility/markkg_publishable_runs.log 2>&1 &
"""

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ============================================================
# General helpers
# ============================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def clean_project_id(x) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", str(x))


def truncate_words(text, max_words: int = 160) -> str:
    text = "" if pd.isna(text) else str(text)
    words = text.split()
    return " ".join(words[:max_words])


def normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ============================================================
# Data loading
# ============================================================


def load_kickstarter_data(
    csv_path: str,
    image_dir: str,
    require_images: bool = True,
    max_rows: Optional[int] = None,
    seed: int = 42,
    text_max_words: int = 160,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required_cols = ["project_id", "name", "blurb", "category", "success_label"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required Kickstarter columns: {missing}. Available columns: {list(df.columns)}")

    df = df.dropna(subset=["project_id", "success_label"]).copy()
    df = df.drop_duplicates("project_id").reset_index(drop=True)
    df["success_label"] = df["success_label"].astype(int)

    df["campaign_text"] = (
        df["name"].fillna("").astype(str) + " "
        + df["blurb"].fillna("").astype(str) + " "
        + df["category"].fillna("").astype(str)
    ).apply(lambda x: truncate_words(x, max_words=text_max_words))

    # Use image captions for retrieval if available. This follows the paper mechanism,
    # but does not require you to generate captions before running this script.
    caption_cols = [
        "blip_caption",
        "image_caption",
        "generated_caption",
        "caption",
        "generated_image_caption",
    ]
    existing_caption_cols = [c for c in caption_cols if c in df.columns]
    if existing_caption_cols:
        cap_col = existing_caption_cols[0]
        print(f"[{now()}] Using optional image caption column for KG retrieval: {cap_col}")
        df["retrieval_query"] = (
            df["campaign_text"].fillna("").astype(str) + " " + df[cap_col].fillna("").astype(str)
        ).apply(lambda x: truncate_words(x, max_words=text_max_words + 80))
    else:
        print(f"[{now()}] No BLIP/image caption column found. KG retrieval uses campaign_text only.")
        df["retrieval_query"] = df["campaign_text"]

    image_dir = Path(image_dir)
    if "image_path" not in df.columns:
        df["image_path"] = df["project_id"].apply(lambda x: str(image_dir / f"{clean_project_id(x)}.jpg"))

    df["image_exists"] = df["image_path"].apply(lambda p: os.path.exists(str(p)))
    print("\nImage availability:")
    print(df["image_exists"].value_counts())

    if require_images:
        before = len(df)
        df = df[df["image_exists"]].copy().reset_index(drop=True)
        print(f"[{now()}] Keeping only rows with downloaded images: {len(df):,}/{before:,}")

    if max_rows is not None:
        df = df.sample(n=min(max_rows, len(df)), random_state=seed).reset_index(drop=True)
        print(f"[{now()}] Using max_rows sample: {len(df):,}")

    return df


def standardize_kg(kg_path: str) -> pd.DataFrame:
    kg = pd.read_csv(kg_path)
    kg = kg.rename(
        columns={
            "source": "head",
            "src": "head",
            "subject": "head",
            "target": "tail",
            "dst": "tail",
            "object": "tail",
            "predicate": "relation",
            "rel": "relation",
        }
    )

    required = {"head", "relation", "tail"}
    missing = required - set(kg.columns)
    if missing:
        raise ValueError(
            f"KG must contain columns equivalent to head, relation, tail. Missing: {missing}. "
            f"Available columns: {list(kg.columns)}"
        )

    kg = kg[["head", "relation", "tail"]].dropna().drop_duplicates()
    for col in ["head", "relation", "tail"]:
        kg[col] = kg[col].astype(str).str.lower().str.strip()

    kg = kg[(kg["head"] != "") & (kg["relation"] != "") & (kg["tail"] != "")].copy()
    kg["triple_text"] = (
        kg["head"].astype(str) + " " + kg["relation"].astype(str) + " " + kg["tail"].astype(str)
    ).apply(lambda x: truncate_words(x, max_words=80))
    return kg.reset_index(drop=True)


def make_train_val_test_split(df: pd.DataFrame, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = df["success_label"].values.astype(int)
    train_val_idx, test_idx = train_test_split(
        df.index.values,
        test_size=0.20,
        random_state=seed,
        stratify=y,
    )
    y_train_val = y[train_val_idx]
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.125,  # 0.125 of 80% = 10% total
        random_state=seed,
        stratify=y_train_val,
    )
    return np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx)


# ============================================================
# Feature extraction: RoBERTa text and ResNet152 image
# ============================================================


def encode_roberta_texts(
    texts: Sequence[str],
    out_path: Path,
    model_name: str = "roberta-base",
    batch_size: int = 64,
    max_length: int = 160,
    device: str = "cuda",
    overwrite: bool = False,
) -> np.ndarray:
    if out_path.exists() and not overwrite:
        print(f"[{now()}] Loading cached RoBERTa text features: {out_path}")
        return np.load(out_path, mmap_mode="r")

    from transformers import AutoModel, AutoTokenizer

    print(f"[{now()}] Encoding text with {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    all_embs = []
    with torch.no_grad():
        for start in tqdm(range(0, len(texts), batch_size), desc="RoBERTa text encoding"):
            batch_texts = list(texts[start : start + batch_size])
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            cls = out.last_hidden_state[:, 0, :]
            cls = F.normalize(cls, p=2, dim=1)
            all_embs.append(cls.detach().cpu().numpy().astype(np.float32))

    arr = np.vstack(all_embs).astype(np.float32)
    np.save(out_path, arr)
    print(f"[{now()}] Saved text features: {out_path}, shape={arr.shape}")
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return np.load(out_path, mmap_mode="r")


def load_image_or_blank(path: str, size: int = 224) -> Image.Image:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return Image.new("RGB", (size, size), color=(128, 128, 128))


def encode_resnet152_images(
    image_paths: Sequence[str],
    out_path: Path,
    batch_size: int = 64,
    device: str = "cuda",
    overwrite: bool = False,
) -> np.ndarray:
    if out_path.exists() and not overwrite:
        print(f"[{now()}] Loading cached ResNet152 image features: {out_path}")
        return np.load(out_path, mmap_mode="r")

    import torchvision.transforms as T
    from torchvision.models import ResNet152_Weights, resnet152

    print(f"[{now()}] Encoding images with ResNet152 ...")
    weights = ResNet152_Weights.DEFAULT
    model = resnet152(weights=weights)
    # Remove final classification layer; keep avgpool output as 2048-d feature.
    model.fc = nn.Identity()
    model.to(device)
    model.eval()

    # Use ImageNet normalization. This is stable across torchvision versions.
    transform = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    all_embs = []
    with torch.no_grad():
        for start in tqdm(range(0, len(image_paths), batch_size), desc="ResNet152 image encoding"):
            paths = image_paths[start : start + batch_size]
            imgs = torch.stack([transform(load_image_or_blank(p)) for p in paths]).to(device)
            feats = model(imgs)
            feats = F.normalize(feats, p=2, dim=1)
            all_embs.append(feats.detach().cpu().numpy().astype(np.float32))

    arr = np.vstack(all_embs).astype(np.float32)
    np.save(out_path, arr)
    print(f"[{now()}] Saved image features: {out_path}, shape={arr.shape}")
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return np.load(out_path, mmap_mode="r")


# ============================================================
# KG embeddings on custom MarkKG using PyKEEN
# ============================================================


def _to_numpy_rep(x: torch.Tensor) -> np.ndarray:
    x = x.detach().cpu()
    if torch.is_complex(x):
        x = torch.cat([x.real, x.imag], dim=-1)
    arr = x.numpy()
    arr = np.asarray(arr)
    if np.iscomplexobj(arr):
        arr = np.concatenate([arr.real, arr.imag], axis=-1)
    return arr.astype(np.float32)


def train_or_load_kge_triple_tokens(
    kg: pd.DataFrame,
    model_name: str,
    embedding_dim: int,
    epochs: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
    device: str,
    overwrite: bool = False,
) -> np.ndarray:
    safe_model = model_name.replace("/", "_")
    out_path = out_dir / f"markkg_{safe_model}_triple_tokens_dim{embedding_dim}_epochs{epochs}_seed{seed}.npy"
    map_path = out_dir / f"markkg_{safe_model}_pykeen_mappings.json"

    if out_path.exists() and not overwrite:
        print(f"[{now()}] Loading cached MarkKG {model_name} triple tokens: {out_path}")
        return np.load(out_path, mmap_mode="r")

    from pykeen.pipeline import pipeline
    from pykeen.triples import TriplesFactory

    print(f"[{now()}] Training {model_name} directly on custom MarkKG ...")
    triples = kg[["head", "relation", "tail"]].astype(str).values
    tf = TriplesFactory.from_labeled_triples(triples)

    result = pipeline(
        training=tf,
        testing=tf,
        validation=tf,
        model=model_name,
        model_kwargs=dict(embedding_dim=embedding_dim),
        training_kwargs=dict(num_epochs=epochs, batch_size=batch_size),
        optimizer_kwargs=dict(lr=1e-3),
        random_seed=seed,
        device=device if torch.cuda.is_available() else "cpu",
    )

    model = result.model
    entity_emb = _to_numpy_rep(model.entity_representations[0](indices=None))
    relation_emb = _to_numpy_rep(model.relation_representations[0](indices=None))

    entity_to_id = tf.entity_to_id
    relation_to_id = tf.relation_to_id

    triple_tokens = []
    for _, row in tqdm(kg.iterrows(), total=len(kg), desc=f"Building {model_name} triple tokens"):
        h = row["head"]
        r = row["relation"]
        t = row["tail"]
        h_vec = entity_emb[entity_to_id[h]]
        r_vec = relation_emb[relation_to_id[r]]
        t_vec = entity_emb[entity_to_id[t]]
        triple_vec = np.concatenate([h_vec, r_vec, t_vec], axis=0)
        triple_tokens.append(triple_vec)

    triple_tokens = normalize_np(np.vstack(triple_tokens)).astype(np.float32)
    np.save(out_path, triple_tokens)
    save_json(
        {
            "model": model_name,
            "embedding_dim_requested": embedding_dim,
            "triple_token_dim": int(triple_tokens.shape[1]),
            "num_entities": len(entity_to_id),
            "num_relations": len(relation_to_id),
            "num_triples": len(kg),
        },
        map_path,
    )
    print(f"[{now()}] Saved {model_name} triple tokens: {out_path}, shape={triple_tokens.shape}")
    del result, model
    torch.cuda.empty_cache()
    gc.collect()
    return np.load(out_path, mmap_mode="r")


# ============================================================
# Retrieval: top-k MarkKG triples
# ============================================================


def retrieve_topk_tfidf(
    queries: Sequence[str],
    kg_texts: Sequence[str],
    top_k: int,
    out_indices_path: Path,
    out_scores_path: Path,
    overwrite: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    if out_indices_path.exists() and out_scores_path.exists() and not overwrite:
        print(f"[{now()}] Loading cached TF-IDF retrieval indices/scores")
        return np.load(out_indices_path, mmap_mode="r"), np.load(out_scores_path, mmap_mode="r")

    print(f"[{now()}] Retrieving top-{top_k} MarkKG triples with TF-IDF ...")
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=250000)
    vectorizer.fit(list(kg_texts) + list(queries))
    kg_tfidf = vectorizer.transform(kg_texts)
    q_tfidf = vectorizer.transform(queries)
    scores_mat = q_tfidf @ kg_tfidf.T

    n = len(queries)
    k = min(top_k, len(kg_texts))
    indices = np.zeros((n, k), dtype=np.int64)
    scores = np.zeros((n, k), dtype=np.float32)

    for i in tqdm(range(n), desc="TF-IDF top-k"):
        row = scores_mat.getrow(i)
        if row.nnz == 0:
            idx = np.arange(k)
            vals = np.zeros(k, dtype=np.float32)
        else:
            dense = row.toarray().ravel()
            idx = np.argsort(dense)[-k:][::-1]
            vals = dense[idx].astype(np.float32)
        indices[i] = idx
        scores[i] = vals

    np.save(out_indices_path, indices)
    np.save(out_scores_path, scores)
    return np.load(out_indices_path, mmap_mode="r"), np.load(out_scores_path, mmap_mode="r")


def retrieve_topk_sbert(
    queries: Sequence[str],
    kg_texts: Sequence[str],
    top_k: int,
    out_indices_path: Path,
    out_scores_path: Path,
    sbert_model_name: str,
    batch_size: int,
    device: str,
    overwrite: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    if out_indices_path.exists() and out_scores_path.exists() and not overwrite:
        print(f"[{now()}] Loading cached SBERT retrieval indices/scores")
        return np.load(out_indices_path, mmap_mode="r"), np.load(out_scores_path, mmap_mode="r")

    from sentence_transformers import SentenceTransformer

    print(f"[{now()}] Retrieving top-{top_k} MarkKG triples with SBERT semantic search ...")
    model = SentenceTransformer(sbert_model_name, device=device)
    kg_emb = model.encode(
        list(kg_texts),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    n = len(queries)
    k = min(top_k, len(kg_texts))
    indices = np.zeros((n, k), dtype=np.int64)
    scores = np.zeros((n, k), dtype=np.float32)
    kg_tensor = torch.tensor(kg_emb, dtype=torch.float32, device=device)

    for start in tqdm(range(0, n, batch_size), desc="SBERT query top-k"):
        q_batch = model.encode(
            list(queries[start : start + batch_size]),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        q_tensor = torch.tensor(q_batch, dtype=torch.float32, device=device)
        sim = q_tensor @ kg_tensor.T
        vals, idx = torch.topk(sim, k=k, dim=1)
        end = start + q_batch.shape[0]
        indices[start:end] = idx.detach().cpu().numpy().astype(np.int64)
        scores[start:end] = vals.detach().cpu().numpy().astype(np.float32)

    np.save(out_indices_path, indices)
    np.save(out_scores_path, scores)
    del model, kg_tensor
    torch.cuda.empty_cache()
    gc.collect()
    return np.load(out_indices_path, mmap_mode="r"), np.load(out_scores_path, mmap_mode="r")


def save_retrieved_csv(
    df: pd.DataFrame,
    kg_texts: Sequence[str],
    indices: np.ndarray,
    scores: np.ndarray,
    out_path: Path,
) -> None:
    if out_path.exists():
        return
    rows = []
    for i in tqdm(range(len(df)), desc="Saving retrieved KG CSV"):
        idx_list = [int(x) for x in indices[i].tolist()]
        score_list = [float(x) for x in scores[i].tolist()]
        rows.append(
            {
                "project_id": df.loc[i, "project_id"],
                "success_label": int(df.loc[i, "success_label"]),
                "retrieved_indices": json.dumps(idx_list),
                "retrieved_scores": json.dumps(score_list),
                "retrieved_markkg_text": " [SEP] ".join([kg_texts[j] for j in idx_list]),
            }
        )
    pd.DataFrame(rows).to_csv(out_path, index=False)


# ============================================================
# Torch dataset and fusion models
# ============================================================


class FeatureDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        text_features: np.ndarray,
        image_features: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        kg_triple_tokens: Optional[np.ndarray] = None,
        retrieval_indices: Optional[np.ndarray] = None,
        retrieval_scores: Optional[np.ndarray] = None,
        use_kg: bool = False,
    ):
        self.text_features = text_features
        self.image_features = image_features
        self.y = y.astype(np.int64)
        self.indices = np.asarray(indices)
        self.kg_triple_tokens = kg_triple_tokens
        self.retrieval_indices = retrieval_indices
        self.retrieval_scores = retrieval_scores
        self.use_kg = use_kg

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, j: int):
        i = int(self.indices[j])
        text = torch.tensor(np.asarray(self.text_features[i]), dtype=torch.float32)
        image = torch.tensor(np.asarray(self.image_features[i]), dtype=torch.float32)
        label = torch.tensor(int(self.y[i]), dtype=torch.long)
        if not self.use_kg:
            return text, image, label

        assert self.kg_triple_tokens is not None
        assert self.retrieval_indices is not None
        kg_idx = np.asarray(self.retrieval_indices[i]).astype(np.int64)
        kg = np.asarray(self.kg_triple_tokens[kg_idx]).astype(np.float32)

        # Weight tokens by non-negative retrieval scores. This keeps top-k tokens but
        # emphasizes the more relevant retrieved triples.
        if self.retrieval_scores is not None:
            s = np.asarray(self.retrieval_scores[i]).astype(np.float32)
            s = np.maximum(s, 0.0)
            if float(s.sum()) > 0:
                s = s / s.sum()
                kg = kg * s[:, None]
        kg = torch.tensor(kg, dtype=torch.float32)
        return text, image, kg, label


class NoKGFusionClassifier(nn.Module):
    def __init__(self, text_dim: int, image_dim: int, hidden_dim: int = 768, dropout: float = 0.2):
        super().__init__()
        self.text_proj = nn.Sequential(nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.image_proj = nn.Sequential(nn.Linear(image_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads=8, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, text, image):
        t = self.text_proj(text).unsqueeze(1)
        v = self.image_proj(image).unsqueeze(1)
        tokens = torch.cat([t, v], dim=1)
        attn, _ = self.self_attn(tokens, tokens, tokens)
        tokens = self.norm(tokens + attn)
        pooled = tokens.mean(dim=1)
        return self.classifier(pooled)


class KGCrossAttentionClassifier(nn.Module):
    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        kg_dim: int,
        hidden_dim: int = 768,
        num_heads: int = 8,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.text_proj = nn.Sequential(nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.image_proj = nn.Sequential(nn.Linear(image_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.kg_proj = nn.Sequential(nn.Linear(kg_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.cross_attn_mm_to_kg = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.cross_attn_mm_self = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, text, image, kg_tokens):
        t = self.text_proj(text).unsqueeze(1)   # B x 1 x H
        v = self.image_proj(image).unsqueeze(1) # B x 1 x H
        mm = torch.cat([t, v], dim=1)           # B x 2 x H
        kg = self.kg_proj(kg_tokens)            # B x K x H

        # Multimodal tokens query the retrieved KG tokens.
        kg_ctx, _ = self.cross_attn_mm_to_kg(query=mm, key=kg, value=kg)
        mm = self.norm1(mm + kg_ctx)

        # Let text/image tokens interact after KG infusion.
        mm_ctx, _ = self.cross_attn_mm_self(query=mm, key=mm, value=mm)
        mm = self.norm2(mm + mm_ctx)

        pooled = mm.mean(dim=1)
        return self.classifier(pooled)


# ============================================================
# Training/evaluation
# ============================================================


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": float(auc),
    }


def evaluate_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
    use_kg: bool,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_probs, all_preds, all_true = [], [], []
    with torch.no_grad():
        for batch in loader:
            if use_kg:
                text, image, kg, y = batch
                text, image, kg = text.to(device), image.to(device), kg.to(device)
                logits = model(text, image, kg)
            else:
                text, image, y = batch
                text, image = text.to(device), image.to(device)
                logits = model(text, image)
            prob = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            pred = (prob >= 0.5).astype(int)
            all_probs.append(prob)
            all_preds.append(pred)
            all_true.append(y.numpy())
    y_prob = np.concatenate(all_probs)
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_true)
    return compute_metrics(y_true, y_pred, y_prob), y_true, y_pred, y_prob


def train_one_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    device: str,
    use_kg: bool,
    out_dir: Path,
    model_name: str,
    project_ids: np.ndarray,
    test_indices: np.ndarray,
    seed: int,
    epochs: int = 15,
    lr: float = 5e-5,
    patience: int = 4,
    weight_decay: float = 0.01,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, Dict[str, float]]:
    print(f"\n[{now()}] Training model: {model_name}, seed={seed}")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(0.1 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)

    best_val_auc = -1.0
    best_state = None
    no_improve = 0
    global_step = 0

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in tqdm(train_loader, desc=f"{model_name} epoch {epoch}/{epochs}"):
            optimizer.zero_grad(set_to_none=True)
            if use_kg:
                text, image, kg, y = batch
                text, image, kg, y = text.to(device), image.to(device), kg.to(device), y.to(device)
                logits = model(text, image, kg)
            else:
                text, image, y = batch
                text, image, y = text.to(device), image.to(device), y.to(device)
                logits = model(text, image)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            losses.append(float(loss.item()))

        val_metrics, _, _, _ = evaluate_model(model, val_loader, device, use_kg)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(f"[{now()}] {model_name} epoch={epoch} loss={row['train_loss']:.4f} val={val_metrics}")

        tuning_metric = val_metrics.get("auc", val_metrics.get("f1", 0.0))
        if tuning_metric > best_val_auc:
            best_val_auc = tuning_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{now()}] Early stopping {model_name} at epoch {epoch}")
                break

    pd.DataFrame(history).to_csv(out_dir / f"history_{model_name}_seed{seed}.csv", index=False)
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_dir / f"model_best_{model_name}_seed{seed}.pt")

    val_metrics, _, _, _ = evaluate_model(model, val_loader, device, use_kg)
    test_metrics, y_true, y_pred, y_prob = evaluate_model(model, test_loader, device, use_kg)

    pred_df = pd.DataFrame(
        {
            "project_id": project_ids[test_indices],
            "true_label": y_true,
            "pred_label": y_pred,
            "pred_success_prob": y_prob,
        }
    )
    pred_df.to_csv(out_dir / f"predictions_{model_name}_test_seed{seed}.csv", index=False)

    with open(out_dir / f"classification_report_{model_name}_test_seed{seed}.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, digits=4))
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(confusion_matrix(y_true, y_pred)))

    results = {"val": val_metrics, "test": test_metrics}
    save_json(results, out_dir / f"metrics_{model_name}_seed{seed}.json")
    print(f"[{now()}] FINAL {model_name} seed={seed}: {results}")
    return results


# ============================================================
# Main experiment loop
# ============================================================


def parse_args():
    parser = argparse.ArgumentParser(description="Run publishable MarkKG multimodal utility experiments")
    parser.add_argument("--kickstarter_csv", type=str, required=True)
    parser.add_argument("--kg_csv", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--require_images", action="store_true")
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--text_max_words", type=int, default=160)

    parser.add_argument("--text_model", type=str, default="roberta-base")
    parser.add_argument("--text_batch_size", type=int, default=64)
    parser.add_argument("--text_max_length", type=int, default=160)
    parser.add_argument("--image_batch_size", type=int, default=64)

    parser.add_argument("--retrieval_mode", type=str, default="sbert", choices=["sbert", "tfidf"])
    parser.add_argument("--retrieval_sbert_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--retrieval_batch_size", type=int, default=256)
    parser.add_argument("--top_k", type=int, default=10)

    parser.add_argument("--kge_models", nargs="+", default=["TransE", "RotatE", "DistMult"])
    parser.add_argument("--kg_embedding_dimension", type=int, default=256)
    parser.add_argument("--kg_epochs", type=int, default=200)
    parser.add_argument("--kg_batch_size", type=int, default=1024)

    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--fusion_hidden_dim", type=int, default=768)
    parser.add_argument("--fusion_batch_size", type=int, default=256)
    parser.add_argument("--fusion_epochs", type=int, default=15)
    parser.add_argument("--fusion_lr", type=float, default=5e-5)
    parser.add_argument("--fusion_patience", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--no_class_weights", action="store_true")

    parser.add_argument("--overwrite_features", action="store_true")
    parser.add_argument("--overwrite_retrieval", action="store_true")
    parser.add_argument("--overwrite_kge", action="store_true")
    parser.add_argument("--skip_no_kg", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = ensure_dir(Path(args.out_dir))
    cache_dir = ensure_dir(out_dir / "cache")
    kge_dir = ensure_dir(out_dir / "kge")
    retrieval_dir = ensure_dir(out_dir / "retrieval")

    print("=" * 100)
    print("PUBLISHABLE MarkKG MULTIMODAL UTILITY EXPERIMENTS")
    print("=" * 100)
    print(json.dumps(vars(args), indent=2))
    save_json(vars(args), out_dir / "run_args.json")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        device = "cpu"
    print(f"[{now()}] Device: {device}")

    # -------------------- Load data --------------------
    df = load_kickstarter_data(
        args.kickstarter_csv,
        args.image_dir,
        require_images=args.require_images,
        max_rows=args.max_rows,
        seed=args.seeds[0],
        text_max_words=args.text_max_words,
    )
    y = df["success_label"].values.astype(int)
    project_ids = df["project_id"].values
    print("\nDataset shape:", df.shape)
    print("Label counts:\n", df["success_label"].value_counts())
    print("Label distribution:\n", df["success_label"].value_counts(normalize=True))

    kg = standardize_kg(args.kg_csv)
    kg_texts = kg["triple_text"].tolist()
    kg[["head", "relation", "tail"]].to_csv(out_dir / "markKG_standardized_triples.tsv", sep="\t", index=False)
    print(f"\nMarkKG triples: {len(kg):,}")
    print(kg.head(5).to_string(index=False))

    # -------------------- Extract/cache text and image features --------------------
    text_feat_path = cache_dir / f"text_roberta_{len(df)}_{args.text_max_length}.npy"
    image_feat_path = cache_dir / f"image_resnet152_{len(df)}.npy"

    text_features = encode_roberta_texts(
        df["campaign_text"].tolist(),
        out_path=text_feat_path,
        model_name=args.text_model,
        batch_size=args.text_batch_size,
        max_length=args.text_max_length,
        device=device,
        overwrite=args.overwrite_features,
    )
    image_features = encode_resnet152_images(
        df["image_path"].tolist(),
        out_path=image_feat_path,
        batch_size=args.image_batch_size,
        device=device,
        overwrite=args.overwrite_features,
    )

    text_dim = int(text_features.shape[1])
    image_dim = int(image_features.shape[1])
    print(f"\nFeature dimensions: text={text_features.shape}, image={image_features.shape}")

    # -------------------- Retrieve top-k MarkKG triples once --------------------
    retr_prefix = f"{args.retrieval_mode}_top{args.top_k}_{len(df)}"
    retr_idx_path = retrieval_dir / f"retrieval_indices_{retr_prefix}.npy"
    retr_score_path = retrieval_dir / f"retrieval_scores_{retr_prefix}.npy"
    if args.retrieval_mode == "tfidf":
        retrieval_indices, retrieval_scores = retrieve_topk_tfidf(
            df["retrieval_query"].tolist(),
            kg_texts,
            args.top_k,
            retr_idx_path,
            retr_score_path,
            overwrite=args.overwrite_retrieval,
        )
    else:
        retrieval_indices, retrieval_scores = retrieve_topk_sbert(
            df["retrieval_query"].tolist(),
            kg_texts,
            args.top_k,
            retr_idx_path,
            retr_score_path,
            sbert_model_name=args.retrieval_sbert_model,
            batch_size=args.retrieval_batch_size,
            device=device,
            overwrite=args.overwrite_retrieval,
        )

    save_retrieved_csv(
        df,
        kg_texts,
        retrieval_indices,
        retrieval_scores,
        out_dir / f"kickstarter_top{args.top_k}_retrieved_markkg_{args.retrieval_mode}.csv",
    )

    # -------------------- Run experiments --------------------
    all_rows = []

    for seed in args.seeds:
        set_seed(seed)
        seed_dir = ensure_dir(out_dir / f"seed_{seed}")
        train_idx, val_idx, test_idx = make_train_val_test_split(df, seed=seed)
        split_info = {
            "seed": seed,
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        }
        save_json(split_info, seed_dir / "split_info.json")
        print(f"\n[{now()}] Split for seed {seed}: {split_info}")

        # Class weights for imbalanced labels.
        class_weights = None
        if not args.no_class_weights:
            counts = np.bincount(y[train_idx], minlength=2).astype(np.float32)
            weights = counts.sum() / np.maximum(counts, 1.0)
            weights = weights / weights.mean()
            class_weights = torch.tensor(weights, dtype=torch.float32)
            print(f"Class weights: {weights}")

        # Baseline: ResNet152 + RoBERTa without KG.
        if not args.skip_no_kg:
            train_ds = FeatureDataset(text_features, image_features, y, train_idx, use_kg=False)
            val_ds = FeatureDataset(text_features, image_features, y, val_idx, use_kg=False)
            test_ds = FeatureDataset(text_features, image_features, y, test_idx, use_kg=False)
            train_loader = torch.utils.data.DataLoader(
                train_ds,
                batch_size=args.fusion_batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            val_loader = torch.utils.data.DataLoader(
                val_ds,
                batch_size=args.fusion_batch_size * 2,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            test_loader = torch.utils.data.DataLoader(
                test_ds,
                batch_size=args.fusion_batch_size * 2,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            model = NoKGFusionClassifier(
                text_dim=text_dim,
                image_dim=image_dim,
                hidden_dim=args.fusion_hidden_dim,
                dropout=args.dropout,
            )
            model_name = "ResNet152_RoBERTa_NoKG"
            results = train_one_model(
                model,
                train_loader,
                val_loader,
                test_loader,
                device,
                use_kg=False,
                out_dir=seed_dir,
                model_name=model_name,
                project_ids=project_ids,
                test_indices=test_idx,
                seed=seed,
                epochs=args.fusion_epochs,
                lr=args.fusion_lr,
                patience=args.fusion_patience,
                class_weights=class_weights,
            )
            for split_name, metrics in results.items():
                all_rows.append(
                    {
                        "seed": seed,
                        "split": split_name,
                        "vision": "ResNet152",
                        "language": "RoBERTa",
                        "knowledge": "None",
                        "model": model_name,
                        **metrics,
                    }
                )
            del model, train_loader, val_loader, test_loader, train_ds, val_ds, test_ds
            torch.cuda.empty_cache()
            gc.collect()

        # KG-enhanced models.
        for kge_model in args.kge_models:
            kg_tokens = train_or_load_kge_triple_tokens(
                kg=kg,
                model_name=kge_model,
                embedding_dim=args.kg_embedding_dimension,
                epochs=args.kg_epochs,
                batch_size=args.kg_batch_size,
                seed=seed,
                out_dir=kge_dir,
                device=device,
                overwrite=args.overwrite_kge,
            )
            kg_dim = int(kg_tokens.shape[1])
            print(f"[{now()}] KG token dim for {kge_model}: {kg_dim}")

            train_ds = FeatureDataset(
                text_features,
                image_features,
                y,
                train_idx,
                kg_triple_tokens=kg_tokens,
                retrieval_indices=retrieval_indices,
                retrieval_scores=retrieval_scores,
                use_kg=True,
            )
            val_ds = FeatureDataset(
                text_features,
                image_features,
                y,
                val_idx,
                kg_triple_tokens=kg_tokens,
                retrieval_indices=retrieval_indices,
                retrieval_scores=retrieval_scores,
                use_kg=True,
            )
            test_ds = FeatureDataset(
                text_features,
                image_features,
                y,
                test_idx,
                kg_triple_tokens=kg_tokens,
                retrieval_indices=retrieval_indices,
                retrieval_scores=retrieval_scores,
                use_kg=True,
            )
            train_loader = torch.utils.data.DataLoader(
                train_ds,
                batch_size=args.fusion_batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            val_loader = torch.utils.data.DataLoader(
                val_ds,
                batch_size=args.fusion_batch_size * 2,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            test_loader = torch.utils.data.DataLoader(
                test_ds,
                batch_size=args.fusion_batch_size * 2,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            model = KGCrossAttentionClassifier(
                text_dim=text_dim,
                image_dim=image_dim,
                kg_dim=kg_dim,
                hidden_dim=args.fusion_hidden_dim,
                num_heads=8,
                dropout=args.dropout,
            )
            model_name = f"ResNet152_RoBERTa_MarkKG_{kge_model}"
            results = train_one_model(
                model,
                train_loader,
                val_loader,
                test_loader,
                device,
                use_kg=True,
                out_dir=seed_dir,
                model_name=model_name,
                project_ids=project_ids,
                test_indices=test_idx,
                seed=seed,
                epochs=args.fusion_epochs,
                lr=args.fusion_lr,
                patience=args.fusion_patience,
                class_weights=class_weights,
            )
            for split_name, metrics in results.items():
                all_rows.append(
                    {
                        "seed": seed,
                        "split": split_name,
                        "vision": "ResNet152",
                        "language": "RoBERTa",
                        "knowledge": f"MarkKG-{kge_model}",
                        "model": model_name,
                        **metrics,
                    }
                )

            results_df = pd.DataFrame(all_rows)
            results_df.to_csv(out_dir / "publishable_experiment_results_all_rows.csv", index=False)
            del model, train_loader, val_loader, test_loader, train_ds, val_ds, test_ds
            torch.cuda.empty_cache()
            gc.collect()

    results_df = pd.DataFrame(all_rows)
    results_path = out_dir / "publishable_experiment_results_all_rows.csv"
    results_df.to_csv(results_path, index=False)

    # Aggregate over seeds.
    metric_cols = ["accuracy", "precision", "recall", "f1", "auc"]
    if len(results_df) > 0:
        agg = (
            results_df.groupby(["split", "vision", "language", "knowledge", "model"])[metric_cols]
            .agg(["mean", "std"])
            .reset_index()
        )
        agg.columns = ["_".join([str(x) for x in col if x != ""]).strip("_") for col in agg.columns.values]
        agg_path = out_dir / "publishable_experiment_results_mean_std.csv"
        agg.to_csv(agg_path, index=False)
        print("\n" + "=" * 100)
        print("FINAL RESULTS ALL ROWS")
        print("=" * 100)
        print(results_df.to_string(index=False))
        print("\n" + "=" * 100)
        print("MEAN ± STD OVER SEEDS")
        print("=" * 100)
        print(agg.to_string(index=False))
        print(f"\nSaved: {results_path}")
        print(f"Saved: {agg_path}")

        # Delta table against no-KG for each seed/split.
        delta_rows = []
        for seed in sorted(results_df["seed"].unique()):
            for split in sorted(results_df["split"].unique()):
                base_rows = results_df[(results_df.seed == seed) & (results_df.split == split) & (results_df.knowledge == "None")]
                if len(base_rows) == 0:
                    continue
                base = base_rows.iloc[0]
                kg_rows = results_df[(results_df.seed == seed) & (results_df.split == split) & (results_df.knowledge != "None")]
                for _, kgrow in kg_rows.iterrows():
                    row = {
                        "seed": seed,
                        "split": split,
                        "kg_model": kgrow["knowledge"],
                    }
                    for m in metric_cols:
                        row[f"{m}_without_kg"] = float(base[m])
                        row[f"{m}_with_kg"] = float(kgrow[m])
                        row[f"{m}_delta"] = float(kgrow[m] - base[m])
                    delta_rows.append(row)
        if delta_rows:
            delta_df = pd.DataFrame(delta_rows)
            delta_path = out_dir / "publishable_experiment_delta_vs_no_kg.csv"
            delta_df.to_csv(delta_path, index=False)
            print(f"Saved: {delta_path}")

    print(f"\n[{now()}] Done.")


if __name__ == "__main__":
    main()
