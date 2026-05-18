from argparse import ArgumentParser
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


SPLITS = ("train", "val", "test")
ALIGNMENT_KEYS = ("y", "sample_index", "start", "end", "speaker")


def parse_args():
    parser = ArgumentParser("Fuse event-level CPC and text features")
    parser.add_argument("--cpc_dir", type=str, required=True)
    parser.add_argument("--text_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--allow_mismatch",
        type=int,
        default=0,
        help="0: require row-wise event alignment, 1: inner-join by metadata keys.",
    )
    return parser.parse_args()


def resolve_feature_path(feature_dir: Path, split: str, modality: str) -> Path:
    if modality == "cpc":
        candidates = [feature_dir / f"features_{split}.npz"]
    elif modality == "text":
        candidates = [
            feature_dir / f"features_{split}.npz",
            feature_dir / f"text_embeddings_{split}.npz",
        ]
    else:
        raise ValueError(f"Unsupported modality: {modality}")

    for path in candidates:
        if path.exists():
            return path

    expected = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Missing {modality} {split} feature file. Expected one of: {expected}")


def load_split(feature_dir: Path, split: str, modality: str) -> Dict[str, np.ndarray]:
    path = resolve_feature_path(feature_dir, split, modality)
    data = np.load(path)
    required = ("X", *ALIGNMENT_KEYS)
    missing = [key for key in required if key not in data.files]
    if missing:
        raise KeyError(f"{path} is missing required keys: {missing}")

    out = {key: data[key] for key in required}
    if out["X"].ndim != 2:
        raise ValueError(f"Expected 2D X in {path}, got {out['X'].shape}")
    n = out["X"].shape[0]
    for key in ALIGNMENT_KEYS:
        if out[key].shape[0] != n:
            raise ValueError(
                f"{path} has inconsistent length for {key}: {out[key].shape[0]} != {n}"
            )
    return out


def assert_rowwise_alignment(cpc: Dict[str, np.ndarray], text: Dict[str, np.ndarray], split: str):
    if cpc["X"].shape[0] != text["X"].shape[0]:
        raise ValueError(
            f"{split}: event count mismatch: cpc={cpc['X'].shape[0]} text={text['X'].shape[0]}"
        )

    for key in ALIGNMENT_KEYS:
        if not np.array_equal(cpc[key], text[key]):
            diff = np.where(cpc[key] != text[key])[0]
            i = int(diff[0]) if len(diff) else -1
            raise ValueError(
                f"{split}: row-wise alignment failed for {key} at index {i}: "
                f"cpc={cpc[key][i] if i >= 0 else 'NA'} text={text[key][i] if i >= 0 else 'NA'}"
            )


def structured_keys(data: Dict[str, np.ndarray]) -> np.ndarray:
    dtype = [(key, data[key].dtype) for key in ALIGNMENT_KEYS]
    keys = np.empty(data["X"].shape[0], dtype=dtype)
    for key in ALIGNMENT_KEYS:
        keys[key] = data[key]
    return keys


def inner_join_by_keys(
    cpc: Dict[str, np.ndarray], text: Dict[str, np.ndarray], split: str
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, int]]:
    cpc_keys = structured_keys(cpc)
    text_keys = structured_keys(text)

    cpc_order = np.argsort(cpc_keys, order=ALIGNMENT_KEYS)
    text_order = np.argsort(text_keys, order=ALIGNMENT_KEYS)
    cpc_sorted = cpc_keys[cpc_order]
    text_sorted = text_keys[text_order]

    common, cpc_pos, text_pos = np.intersect1d(
        cpc_sorted, text_sorted, assume_unique=False, return_indices=True
    )
    if common.shape[0] == 0:
        raise ValueError(f"{split}: no matching events found between CPC and text features")

    cpc_idx = cpc_order[cpc_pos]
    text_idx = text_order[text_pos]

    joined_cpc = {key: value[cpc_idx] for key, value in cpc.items()}
    joined_text = {key: value[text_idx] for key, value in text.items()}
    stats = {
        "matched_events": int(common.shape[0]),
        "cpc_events": int(cpc["X"].shape[0]),
        "text_events": int(text["X"].shape[0]),
        "dropped_cpc": int(cpc["X"].shape[0] - common.shape[0]),
        "dropped_text": int(text["X"].shape[0] - common.shape[0]),
    }
    return joined_cpc, joined_text, stats


def fuse_split(
    cpc_dir: Path, text_dir: Path, output_dir: Path, split: str, allow_mismatch: bool
) -> Dict[str, int]:
    cpc = load_split(cpc_dir, split, "cpc")
    text = load_split(text_dir, split, "text")

    if allow_mismatch:
        cpc, text, join_stats = inner_join_by_keys(cpc, text, split)
    else:
        assert_rowwise_alignment(cpc, text, split)
        join_stats = {
            "matched_events": int(cpc["X"].shape[0]),
            "cpc_events": int(cpc["X"].shape[0]),
            "text_events": int(text["X"].shape[0]),
            "dropped_cpc": 0,
            "dropped_text": 0,
        }

    # Alignment is required after optional join.
    assert_rowwise_alignment(cpc, text, split)

    X = np.concatenate([cpc["X"].astype(np.float32), text["X"].astype(np.float32)], axis=1)
    out_path = output_dir / f"features_{split}.npz"
    np.savez_compressed(
        out_path,
        X=X,
        y=cpc["y"],
        sample_index=cpc["sample_index"],
        start=cpc["start"],
        end=cpc["end"],
        speaker=cpc["speaker"],
    )

    return {
        "split": split,
        "cpc_dim": int(cpc["X"].shape[1]),
        "text_dim": int(text["X"].shape[1]),
        "fused_dim": int(X.shape[1]),
        "num_events": int(X.shape[0]),
        "num_positive": int((cpc["y"] == 1).sum()),
        "num_negative": int((cpc["y"] == 0).sum()),
        **join_stats,
    }


def main():
    args = parse_args()
    cpc_dir = Path(args.cpc_dir)
    text_dir = Path(args.text_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_stats = {}
    for split in SPLITS:
        print(f"=== Fusing {split} ===")
        stats = fuse_split(
            cpc_dir=cpc_dir,
            text_dir=text_dir,
            output_dir=output_dir,
            split=split,
            allow_mismatch=(args.allow_mismatch == 1),
        )
        split_stats[split] = stats
        print(stats)

    manifest = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "cpc_dir": str(cpc_dir),
        "text_dir": str(text_dir),
        "output_dir": str(output_dir),
        "allow_mismatch": int(args.allow_mismatch),
        "alignment_keys": list(ALIGNMENT_KEYS),
        "split_stats": split_stats,
        "output_files": {
            split: str(output_dir / f"features_{split}.npz") for split in SPLITS
        },
    }
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
