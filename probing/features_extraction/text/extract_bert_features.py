from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate

from dataset import load_df
from events import EventConfig, HoldShift, TurnTakingEvents
from utils import vad_list_to_onehot
from utils import everything_deterministic


# ─────────────────────────────────────────────────────────────────────────────
# Data config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    train_path: str = "../vap_dataset/data/sliding_train.csv"
    val_path:   str = "../vap_dataset/data/sliding_val.csv"
    test_path:  str = "../vap_dataset/data/sliding_test.csv"
    batch_size: int = 8
    num_workers: int = 2

    @staticmethod
    def add_argparse_args(parser):
        for k, v in DataConfig.__dataclass_fields__.items():
            parser.add_argument(f"--data_{k}", type=v.type, default=v.default)
        return parser

    @staticmethod
    def args_to_conf(args):
        return DataConfig(
            **{
                k.replace("data_", ""): v
                for k, v in vars(args).items()
                if k.startswith("data_")
            }
        )


# ─────────────────────────────────────────────────────────────────────────────
# BERT text encoder
# ─────────────────────────────────────────────────────────────────────────────

class BERTTextEncoder:
    """
    Encodes a list of strings with BERT and returns the [CLS] token embedding.

    Stereo text pipeline (mirrors the original CPC stereo pipeline):
        encode(text_spk0) → v_A  (768,)
        encode(text_spk1) → v_B  (768,)
        np.concatenate([v_A, v_B]) → v_event  (1536,)
    """

    BERT_DIM   = 768
    OUTPUT_DIM = 2 * BERT_DIM  # 1536 after stereo concatenation

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        device: torch.device = torch.device("cpu"),
    ):
        try:
            from transformers import AutoTokenizer, AutoModel
        except ImportError as exc:
            raise ImportError(
                "transformers is required. Install with: pip install transformers"
            ) from exc

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.model.to(device)
        print(f"[BERT] Loaded '{model_name}' on {device}")

    @torch.no_grad()
    def encode_batch(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Encode a list of strings → (N, 768) numpy array."""
        all_cls: List[np.ndarray] = []

        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            encoded = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            outputs = self.model(**encoded)
            cls_embeddings = outputs.last_hidden_state[:, 0, :]  # (B, 768)
            all_cls.append(cls_embeddings.cpu().numpy().astype(np.float32))

        return np.concatenate(all_cls, axis=0)  # (N, 768)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class VapTextDataset:
    def __init__(
        self,
        path,
        horizon: float = 2,
        frame_hz: int = 50,
    ):
        self.path = path
        self.df = load_df(path)
        self.horizon = horizon
        self.frame_hz = frame_hz

        if "aligned_transcript" in self.df.columns:
            self.df["aligned_transcript"] = self.df["aligned_transcript"].apply(
                lambda x: json.loads(x) if isinstance(x, str) else x
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        d = self.df.iloc[idx]
        dur = round(d["end"] - d["start"])
        vad = vad_list_to_onehot(
            d["vad_list"], duration=dur + self.horizon, frame_hz=self.frame_hz
        )

        return {
            "session": d["session"],
            "vad": vad,
            "dataset": d["dataset"],
            "aligned_transcript": d.get("aligned_transcript", [[], []]),
            "audio_path": str(d["audio_path"]),
            "start": float(d["start"]),
            "end": float(d["end"]),
        }


def collate_with_aligned_transcript(batch):
    collated = {"aligned_transcript": [sample["aligned_transcript"] for sample in batch]}
    for key in batch[0]:
        if key == "aligned_transcript":
            continue
        collated[key] = default_collate([sample[key] for sample in batch])
    return collated


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = ArgumentParser("Extract event-level speaker-separated BERT text embeddings")
    parser.add_argument("--seed",        type=int, default=1)
    parser.add_argument("--output_dir",  type=str, required=True)
    parser.add_argument("--devices",     type=str, default="0")
    parser.add_argument(
        "--balance_pred_shift_neg",
        type=int,
        default=0,
        help="0: pred_hold as negatives  |  1: balanced pred_shift_neg",
    )
    parser.add_argument(
        "--bert_model",
        type=str,
        default="bert-base-uncased",
        help="HuggingFace model name (default: bert-base-uncased)",
    )
    parser.add_argument(
        "--bert_batch_size",
        type=int,
        default=64,
        help="Mini-batch size used when encoding texts with BERT",
    )

    parser = DataConfig.add_argparse_args(parser)
    fields_added = []
    parser, fields_added = EventConfig.add_argparse_args(parser, fields_added)

    args = parser.parse_args()
    data_conf = DataConfig.args_to_conf(args)
    event_conf = EventConfig.args_to_conf(args)

    return args, data_conf, event_conf


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def get_device(devices: str) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if not devices or devices.strip() == "":
        return torch.device("cuda:0")
    ids = [int(d.strip()) for d in devices.split(",") if d.strip()]
    return torch.device(f"cuda:{ids[0]}" if ids else "cuda:0")


def build_loader(
    csv_path: str,
    batch_size: int,
    num_workers: int,
    frame_hz: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = VapTextDataset(
        path=csv_path,
        horizon=0,
        frame_hz=frame_hz,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        collate_fn=collate_with_aligned_transcript,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Text extraction helpers
# ─────────────────────────────────────────────────────────────────────────────

def _token_overlaps_window(token: dict, start_sec: float, end_sec: float) -> bool:
    return float(token.get("end", -1.0)) > start_sec and \
           float(token.get("start", -1.0)) < end_sec


def _normalize_token(token: str) -> str:
    token = str(token).strip()
    return "" if token in ("[silence]", "") else token


def _build_single_speaker_text(
    speaker_words: List[dict], start_sec: float, end_sec: float
) -> Tuple[str, int]:
    pieces = []
    for word_info in speaker_words:
        token = _normalize_token(word_info.get("token", ""))
        if token and _token_overlaps_window(word_info, start_sec, end_sec):
            pieces.append((float(word_info["start"]), token))

    pieces.sort(key=lambda x: x[0])
    tokens = [t for _, t in pieces]

    if not tokens:
        return "[NO_WORDS]", 1
    return " ".join(tokens), 0


def _build_speaker_separated_texts(
    aligned_transcript: List[List[dict]], start_sec: float, end_sec: float
) -> Tuple[str, str, int, int]:
    spk0_words = aligned_transcript[0] if len(aligned_transcript) > 0 else []
    spk1_words = aligned_transcript[1] if len(aligned_transcript) > 1 else []

    text_spk0, empty_0 = _build_single_speaker_text(spk0_words, start_sec, end_sec)
    text_spk1, empty_1 = _build_single_speaker_text(spk1_words, start_sec, end_sec)

    return text_spk0, text_spk1, empty_0, empty_1


# ─────────────────────────────────────────────────────────────────────────────
# extract_speaker_texts()
# Collects per-event speaker-separated texts across a whole batch.
# ─────────────────────────────────────────────────────────────────────────────

def extract_speaker_texts(
    events: Dict,
    aligned_transcripts: List,
    pool_context_time: float,
    frame_hz: int,
    pos_key: str,
    neg_key: str,
) -> Optional[Dict]:
    """
    For every event return the words spoken by each speaker inside the
    context window [end - pool_context_time, end].

    Returns a dict with:
        text_spk0 / text_spk1   : List[str]
        y / start / end / speaker / batch_row  : np.ndarray
        ctx_start_sec / ctx_end_sec            : np.ndarray
        empty_text_flag / spk0_empty_flag / spk1_empty_flag : np.ndarray
    or None if no events were found.
    """
    ctx_frames = int(pool_context_time * frame_hz)

    text_spk0:        List[str]   = []
    text_spk1:        List[str]   = []
    labels:           List[int]   = []
    starts:           List[int]   = []
    ends:             List[int]   = []
    speakers:         List[int]   = []
    batch_rows:       List[int]   = []
    ctx_start_secs:   List[float] = []
    ctx_end_secs:     List[float] = []
    empty_flags:      List[int]   = []
    spk0_empty_flags: List[int]   = []
    spk1_empty_flags: List[int]   = []

    for b, aligned_transcript in enumerate(aligned_transcripts):
        for key, label in ((pos_key, 1), (neg_key, 0)):
            for ev in events[key][b]:
                start   = int(ev[0])
                end     = int(ev[1])
                speaker = int(ev[2]) if len(ev) > 2 else -1

                ctx_start_sec = max(0, end - ctx_frames) / frame_hz
                ctx_end_sec   = end / frame_hz

                spk0_text, spk1_text, spk0_empty, spk1_empty = \
                    _build_speaker_separated_texts(
                        aligned_transcript, ctx_start_sec, ctx_end_sec
                    )

                text_spk0.append(spk0_text)
                text_spk1.append(spk1_text)
                labels.append(label)
                starts.append(start)
                ends.append(end)
                speakers.append(speaker)
                batch_rows.append(b)
                ctx_start_secs.append(ctx_start_sec)
                ctx_end_secs.append(ctx_end_sec)
                empty_flags.append(int(spk0_empty == 1 and spk1_empty == 1))
                spk0_empty_flags.append(spk0_empty)
                spk1_empty_flags.append(spk1_empty)

    if not text_spk0:
        return None

    return {
        "text_spk0":       text_spk0,
        "text_spk1":       text_spk1,
        "y":               np.asarray(labels,           dtype=np.int64),
        "start":           np.asarray(starts,           dtype=np.int64),
        "end":             np.asarray(ends,             dtype=np.int64),
        "speaker":         np.asarray(speakers,         dtype=np.int64),
        "batch_row":       np.asarray(batch_rows,       dtype=np.int64),
        "ctx_start_sec":   np.asarray(ctx_start_secs,   dtype=np.float32),
        "ctx_end_sec":     np.asarray(ctx_end_secs,     dtype=np.float32),
        "empty_text_flag": np.asarray(empty_flags,      dtype=np.int64),
        "spk0_empty_flag": np.asarray(spk0_empty_flags, dtype=np.int64),
        "spk1_empty_flag": np.asarray(spk1_empty_flags, dtype=np.int64),
    }


# ─────────────────────────────────────────────────────────────────────────────
# encode_text_with_bert()
# ─────────────────────────────────────────────────────────────────────────────

def encode_text_with_bert(
    text_spk0_all: List[str],
    text_spk1_all: List[str],
    bert_encoder: BERTTextEncoder,
    bert_batch_size: int = 64,
) -> np.ndarray:
    """
    Encode each speaker independently then concatenate:

        v_A    = BERT_CLS(text_spk0)     (N, 768)
        v_B    = BERT_CLS(text_spk1)     (N, 768)
        X      = [v_A || v_B]            (N, 1536)
    """
    print(f"  [BERT] Encoding {len(text_spk0_all)} SPK0 texts …")
    v_A = bert_encoder.encode_batch(text_spk0_all, batch_size=bert_batch_size)

    print(f"  [BERT] Encoding {len(text_spk1_all)} SPK1 texts …")
    v_B = bert_encoder.encode_batch(text_spk1_all, batch_size=bert_batch_size)

    return np.concatenate([v_A, v_B], axis=-1)  # (N, 1536)


# ─────────────────────────────────────────────────────────────────────────────
# save helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_split_text_embeddings(
    output_dir: Path,
    split_name: str,
    X: np.ndarray,
    y: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    speaker: np.ndarray,
    sample_index: np.ndarray,
) -> Path:
    """
    Save BERT embeddings to text_embeddings_{split}.npz.

    Fields:
        X            (N, 1536)  – concatenated [v_A || v_B]
        y            (N,)       – 1 = shift, 0 = hold
        start        (N,)       – event start frame
        end          (N,)       – event end frame
        speaker      (N,)       – active speaker index
        sample_index (N,)       – index into the original CSV rows
    """
    out_path = output_dir / f"text_embeddings_{split_name}.npz"
    np.savez_compressed(
        out_path,
        X=X,
        y=y,
        start=start,
        end=end,
        speaker=speaker,
        sample_index=sample_index,
    )
    return out_path


def save_split_audit_csv(
    output_dir: Path,
    split_name: str,
    data: Dict,
    sample_index: np.ndarray,
) -> Path:
    """Save a human-readable CSV for auditing the extracted texts."""
    import csv

    out_path = output_dir / f"texts_{split_name}.csv"
    fieldnames = [
        "sample_index", "label", "start_frame", "end_frame", "speaker",
        "ctx_start_sec", "ctx_end_sec",
        "empty_text_flag", "spk0_empty_flag", "spk1_empty_flag",
        "text_spk0", "text_spk1",
    ]
    rows = [
        {
            "sample_index":    int(sample_index[i]),
            "label":           int(data["y"][i]),
            "start_frame":     int(data["start"][i]),
            "end_frame":       int(data["end"][i]),
            "speaker":         int(data["speaker"][i]),
            "ctx_start_sec":   float(data["ctx_start_sec"][i]),
            "ctx_end_sec":     float(data["ctx_end_sec"][i]),
            "empty_text_flag": int(data["empty_text_flag"][i]),
            "spk0_empty_flag": int(data["spk0_empty_flag"][i]),
            "spk1_empty_flag": int(data["spk1_empty_flag"][i]),
            "text_spk0":       data["text_spk0"][i],
            "text_spk1":       data["text_spk1"][i],
        }
        for i in range(len(data["text_spk0"]))
    ]

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# extract_split()
# ─────────────────────────────────────────────────────────────────────────────

def extract_split(
    split_name: str,
    csv_path: str,
    event_conf: EventConfig,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    balance_pred_shift_neg: bool,
    bert_encoder: BERTTextEncoder,
    bert_batch_size: int = 64,
) -> Dict:
    loader = build_loader(
        csv_path=csv_path,
        batch_size=batch_size,
        num_workers=num_workers,
        frame_hz=event_conf.frame_hz,
        pin_memory=(device.type == "cuda"),
    )

    if balance_pred_shift_neg:
        event_extractor = TurnTakingEvents(event_conf)
        pos_key, neg_key = "pred_shift", "pred_shift_neg"
    else:
        event_extractor = HoldShift(
            pre_cond_time=event_conf.sh_pre_cond_time,
            post_cond_time=event_conf.sh_post_cond_time,
            prediction_region_time=event_conf.prediction_region_time,
            prediction_region_on_active=event_conf.sh_prediction_region_on_active,
            long_onset_condition_time=event_conf.long_onset_condition_time,
            long_onset_region_time=event_conf.long_onset_region_time,
            min_silence_time=event_conf.metric_time + event_conf.metric_pad_time,
            min_context_time=event_conf.min_context_time,
            max_time=event_conf.max_time,
            frame_hz=event_conf.frame_hz,
        )
        pos_key, neg_key = "pred_shift", "pred_hold"

    # Accumulation buffers
    text_spk0_parts:      List[str]        = []
    text_spk1_parts:      List[str]        = []
    y_parts:              List[np.ndarray] = []
    start_parts:          List[np.ndarray] = []
    end_parts:            List[np.ndarray] = []
    speaker_parts:        List[np.ndarray] = []
    sample_index_parts:   List[np.ndarray] = []
    ctx_start_sec_parts:  List[np.ndarray] = []
    ctx_end_sec_parts:    List[np.ndarray] = []
    empty_flag_parts:     List[np.ndarray] = []
    spk0_empty_parts:     List[np.ndarray] = []
    spk1_empty_parts:     List[np.ndarray] = []

    sample_offset = 0

    for batch in loader:
        vad    = batch["vad"].to(device, non_blocking=True)
        events = event_extractor(vad)

        speaker_texts = extract_speaker_texts(
            events=events,
            aligned_transcripts=batch["aligned_transcript"],
            pool_context_time=event_conf.pool_context_time,
            frame_hz=event_conf.frame_hz,
            pos_key=pos_key,
            neg_key=neg_key,
        )

        if speaker_texts is not None:
            text_spk0_parts.extend(speaker_texts["text_spk0"])
            text_spk1_parts.extend(speaker_texts["text_spk1"])
            y_parts.append(speaker_texts["y"])
            start_parts.append(speaker_texts["start"])
            end_parts.append(speaker_texts["end"])
            speaker_parts.append(speaker_texts["speaker"])
            sample_index_parts.append(sample_offset + speaker_texts["batch_row"])
            ctx_start_sec_parts.append(speaker_texts["ctx_start_sec"])
            ctx_end_sec_parts.append(speaker_texts["ctx_end_sec"])
            empty_flag_parts.append(speaker_texts["empty_text_flag"])
            spk0_empty_parts.append(speaker_texts["spk0_empty_flag"])
            spk1_empty_parts.append(speaker_texts["spk1_empty_flag"])

        sample_offset += vad.size(0)

    # Concatenate
    if not y_parts:
        empty = np.empty((0,), dtype=np.int64)
        accumulated = {
            "text_spk0": [], "text_spk1": [],
            "y": empty, "start": empty, "end": empty,
            "speaker": empty, "sample_index": empty,
            "ctx_start_sec":   np.empty((0,), dtype=np.float32),
            "ctx_end_sec":     np.empty((0,), dtype=np.float32),
            "empty_text_flag": empty,
            "spk0_empty_flag": empty,
            "spk1_empty_flag": empty,
        }
    else:
        accumulated = {
            "text_spk0":       text_spk0_parts,
            "text_spk1":       text_spk1_parts,
            "y":               np.concatenate(y_parts),
            "start":           np.concatenate(start_parts),
            "end":             np.concatenate(end_parts),
            "speaker":         np.concatenate(speaker_parts),
            "sample_index":    np.concatenate(sample_index_parts),
            "ctx_start_sec":   np.concatenate(ctx_start_sec_parts),
            "ctx_end_sec":     np.concatenate(ctx_end_sec_parts),
            "empty_text_flag": np.concatenate(empty_flag_parts),
            "spk0_empty_flag": np.concatenate(spk0_empty_parts),
            "spk1_empty_flag": np.concatenate(spk1_empty_parts),
        }

    # Run BERT encoding in one efficient pass over all accumulated texts
    n_events = len(accumulated["text_spk0"])
    if n_events > 0:
        print(f"[{split_name}] Running BERT encoding ({n_events} events) …")
        X = encode_text_with_bert(
            text_spk0_all=accumulated["text_spk0"],
            text_spk1_all=accumulated["text_spk1"],
            bert_encoder=bert_encoder,
            bert_batch_size=bert_batch_size,
        )
    else:
        X = np.empty((0, BERTTextEncoder.OUTPUT_DIM), dtype=np.float32)

    stats = {
        "split":            split_name,
        "csv_path":         csv_path,
        "num_rows":         int(sample_offset),
        "num_events":       int(n_events),
        "num_positive":     int((accumulated["y"] == 1).sum()),
        "num_negative":     int((accumulated["y"] == 0).sum()),
        "num_empty_both":   int(accumulated["empty_text_flag"].sum()),
        "num_empty_spk0":   int(accumulated["spk0_empty_flag"].sum()),
        "num_empty_spk1":   int(accumulated["spk1_empty_flag"].sum()),
        "feature_dim":      int(BERTTextEncoder.OUTPUT_DIM),
    }

    return {
        "X":            X,
        "y":            accumulated["y"],
        "start":        accumulated["start"],
        "end":          accumulated["end"],
        "speaker":      accumulated["speaker"],
        "sample_index": accumulated["sample_index"],
        "text_data":    accumulated,   # kept for audit CSV
        "stats":        stats,
    }


# ─────────────────────────────────────────────────────────────────────────────
# main()
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args, data_conf, event_conf = parse_args()

    pl.seed_everything(args.seed)
    everything_deterministic()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.devices)

    bert_encoder = BERTTextEncoder(model_name=args.bert_model, device=device)

    print(f"Using device:          {device}")
    print(f"BERT model:            {args.bert_model}")
    print(f"BERT feature dim:      {BERTTextEncoder.OUTPUT_DIM}")
    print(f"Pool context time:     {event_conf.pool_context_time}")
    print(f"Frame Hz:              {event_conf.frame_hz}")
    print(f"Output dir:            {output_dir}")

    splits = {
        "train": data_conf.train_path,
        "val":   data_conf.val_path,
        "test":  data_conf.test_path,
    }

    split_stats = {}
    for split_name, csv_path in splits.items():
        print(f"\n[{split_name}] extracting from {csv_path}")
        split_data = extract_split(
            split_name=split_name,
            csv_path=csv_path,
            event_conf=event_conf,
            device=device,
            batch_size=data_conf.batch_size,
            num_workers=data_conf.num_workers,
            balance_pred_shift_neg=(args.balance_pred_shift_neg == 1),
            bert_encoder=bert_encoder,
            bert_batch_size=args.bert_batch_size,
        )

        emb_path = save_split_text_embeddings(
            output_dir=output_dir,
            split_name=split_name,
            X=split_data["X"],
            y=split_data["y"],
            start=split_data["start"],
            end=split_data["end"],
            speaker=split_data["speaker"],
            sample_index=split_data["sample_index"],
        )
        audit_path = save_split_audit_csv(
            output_dir=output_dir,
            split_name=split_name,
            data=split_data["text_data"],
            sample_index=split_data["sample_index"],
        )

        split_stats[split_name] = split_data["stats"]
        print(f"[{split_name}] embeddings saved: {emb_path}  shape={split_data['X'].shape}")
        print(f"[{split_name}] audit CSV saved:  {audit_path}")
        print(f"[{split_name}] stats: {split_data['stats']}")

    if split_stats["train"]["num_events"] == 0:
        raise RuntimeError(
            "Train split produced zero events. Check event parameters and CSV data."
        )

    manifest = {
        "created_at":    datetime.utcnow().isoformat() + "Z",
        "device":        str(device),
        "seed":          args.seed,
        "bert_model":    args.bert_model,
        "bert_batch_size": args.bert_batch_size,
        "feature_dim":   BERTTextEncoder.OUTPUT_DIM,
        "balance_pred_shift_neg": int(args.balance_pred_shift_neg),
        "event_conf":    asdict(event_conf),
        "data_conf":     asdict(data_conf),
        "split_stats":   split_stats,
        "output_files": {
            "train_embeddings": str(output_dir / "text_embeddings_train.npz"),
            "val_embeddings":   str(output_dir / "text_embeddings_val.npz"),
            "test_embeddings":  str(output_dir / "text_embeddings_test.npz"),
            "train_audit":      str(output_dir / "texts_train.csv"),
            "val_audit":        str(output_dir / "texts_val.csv"),
            "test_audit":       str(output_dir / "texts_test.csv"),
        },
    }

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
