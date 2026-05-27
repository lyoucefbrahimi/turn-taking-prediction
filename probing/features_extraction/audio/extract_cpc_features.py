import os
import random

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from dataset import VapDataset
from encoder import EncoderCPC
from events import EventConfig, HoldShift, TurnTakingEvents
from model import ModelConfig
from utils import everything_deterministic


torch.set_float32_matmul_precision("medium")


@dataclass
class DataConfig:
    train_path: str = "../vap_dataset/data/sliding_train.csv"
    val_path: str = "../vap_dataset/data/sliding_val.csv"
    test_path: str = "../vap_dataset/data/sliding_test.csv"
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

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    
class CPCFeatureExtractor(nn.Module):
    def __init__(self, conf: Optional[ModelConfig] = None):
        super().__init__()

        if conf is None:
            conf = ModelConfig()

        self.conf = conf
        self.sample_rate = conf.sample_rate
        self.frame_hz = conf.frame_hz

        self.encoder = EncoderCPC(
            cpc_model_pt=self.conf.cpc_model_pt,
            load_pretrained=True if conf.load_pretrained == 1 else False,
            freeze=conf.freeze_encoder,
            lim_context_sec=conf.context_limit_cpc_sec,
            frame_hz=self.conf.frame_hz,
        )
        self.output_dim = 2 * self.encoder.output_dim

    def encode_audio(self, audio: torch.Tensor) -> Tuple[Tensor, Tensor]:
        assert (
            audio.shape[1] == 2
        ), f"audio CPC FEATURE EXTRACTOR: {audio.shape} != (B, 2, n_samples)"

        x1 = self.encoder(
            audio[:, :1],
            only_feature_extractor=self.conf.only_feature_extraction,
        )
        x2 = self.encoder(
            audio[:, 1:],
            only_feature_extractor=self.conf.only_feature_extraction,
        )
        return x1, x2

    def forward(self, waveform: torch.Tensor) -> Tensor:
        x1, x2 = self.encode_audio(waveform)
        return torch.cat([x1, x2], dim=-1)


def parse_args():
    parser = ArgumentParser("Extract event-level pooled CPC features")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--devices", type=str, default="0")
    parser.add_argument(
        "--balance_pred_shift_neg",
        type=int,
        default=0,
        help="0: use natural pred_hold counts, 1: use balanced pred_shift_neg",
    )

    parser = DataConfig.add_argparse_args(parser)
    parser, fields_added = ModelConfig.add_argparse_args(parser)
    parser, fields_added = EventConfig.add_argparse_args(parser, fields_added)

    args = parser.parse_args()

    model_conf = ModelConfig.args_to_conf(args)
    data_conf = DataConfig.args_to_conf(args)
    event_conf = EventConfig.args_to_conf(args)

    # This script probes pretrained CPC features only.
    model_conf.load_pretrained = 1
    model_conf.freeze_encoder = 1

    return args, model_conf, data_conf, event_conf


def get_device(devices: str) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if devices is None or devices.strip() == "":
        return torch.device("cuda:0")

    device_ids = [int(d.strip()) for d in devices.split(",") if d.strip() != ""]
    if len(device_ids) == 0:
        return torch.device("cuda:0")
    return torch.device(f"cuda:{device_ids[0]}")


def build_loader(
    csv_path: str,
    batch_size: int,
    num_workers: int,
    sample_rate: int,
    frame_hz: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = VapDataset(
        path=csv_path,
        horizon=0,
        sample_rate=sample_rate,
        frame_hz=frame_hz,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False if num_workers == 0 else True,
    )


def pool_events_with_metadata(
    feats: Tensor,
    events: Dict[str, List[List[Tuple[int, int, int]]]],
    ratio: float,
    pool_context_time: float,
    frame_hz: int,
    pos_key: str,
    neg_key: str,
):
    pooled: List[Tensor] = []
    labels: List[int] = []
    starts: List[int] = []
    ends: List[int] = []
    speakers: List[int] = []
    batch_rows: List[int] = []

    ctx_frames = int(pool_context_time * frame_hz)
    num_feat_frames = feats.size(1)

    for b in range(feats.size(0)):
        for key, label in ((pos_key, 1), (neg_key, 0)):
            for ev in events[key][b]:
                start = int(ev[0])
                end = int(ev[1])
                speaker = int(ev[2]) if len(ev) > 2 else -1

                ctx_start = max(0, end - ctx_frames)
                ctx_end = end

                c_start = int(ctx_start * ratio)
                c_end = int(ctx_end * ratio)
                c_end = min(c_end, num_feat_frames)

                if c_end <= c_start:
                    continue

                pooled.append(feats[b, c_start:c_end].mean(dim=0))
                labels.append(label)
                starts.append(start)
                ends.append(end)
                speakers.append(speaker)
                batch_rows.append(b)

    if len(pooled) == 0:
        return None

    return {
        "X": torch.stack(pooled, dim=0),
        "y": torch.tensor(labels, dtype=torch.int64, device=feats.device),
        "start": np.asarray(starts, dtype=np.int64),
        "end": np.asarray(ends, dtype=np.int64),
        "speaker": np.asarray(speakers, dtype=np.int64),
        "batch_row": np.asarray(batch_rows, dtype=np.int64),
    }


@torch.no_grad()
def extract_split(
    split_name: str,
    csv_path: str,
    model: CPCFeatureExtractor,
    event_conf: EventConfig,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    balance_pred_shift_neg: bool,
):
    loader = build_loader(
        csv_path=csv_path,
        batch_size=batch_size,
        num_workers=num_workers,
        sample_rate=model.sample_rate,
        frame_hz=model.frame_hz,
        pin_memory=(device.type == "cuda"),
    )

    if balance_pred_shift_neg:
        event_extractor = TurnTakingEvents(event_conf)
        pos_key = "pred_shift"
        neg_key = "pred_shift_neg"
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
        pos_key = "pred_shift"
        neg_key = "pred_hold"

    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    start_parts: List[np.ndarray] = []
    end_parts: List[np.ndarray] = []
    speaker_parts: List[np.ndarray] = []
    sample_index_parts: List[np.ndarray] = []

    sample_offset = 0

    for batch in loader:
        waveform = batch["waveform"].to(device, non_blocking=True)
        vad = batch["vad"].to(device, non_blocking=True)
        feats = model(waveform)
        events = event_extractor(vad)
        ratio = feats.size(1) / vad.size(1)

        pooled = pool_events_with_metadata(
            feats=feats,
            events=events,
            ratio=ratio,
            pool_context_time=event_conf.pool_context_time,
            frame_hz=event_conf.frame_hz,
            pos_key=pos_key,
            neg_key=neg_key,
        )

        if pooled is not None:
            x_parts.append(pooled["X"].detach().cpu().numpy().astype(np.float32))
            y_parts.append(pooled["y"].detach().cpu().numpy().astype(np.int64))
            start_parts.append(pooled["start"])
            end_parts.append(pooled["end"])
            speaker_parts.append(pooled["speaker"])
            sample_index_parts.append(sample_offset + pooled["batch_row"])

        sample_offset += waveform.size(0)

    if len(x_parts) == 0:
        X = np.empty((0, model.output_dim), dtype=np.float32)
        y = np.empty((0,), dtype=np.int64)
        start = np.empty((0,), dtype=np.int64)
        end = np.empty((0,), dtype=np.int64)
        speaker = np.empty((0,), dtype=np.int64)
        sample_index = np.empty((0,), dtype=np.int64)
    else:
        X = np.concatenate(x_parts, axis=0)
        y = np.concatenate(y_parts, axis=0)
        start = np.concatenate(start_parts, axis=0)
        end = np.concatenate(end_parts, axis=0)
        speaker = np.concatenate(speaker_parts, axis=0)
        sample_index = np.concatenate(sample_index_parts, axis=0)

    stats = {
        "split": split_name,
        "csv_path": csv_path,
        "num_rows": int(sample_offset),
        "num_events": int(y.shape[0]),
        "num_positive": int((y == 1).sum()),
        "num_negative": int((y == 0).sum()),
        "feature_dim": int(model.output_dim),
    }
    return {
        "X": X,
        "y": y,
        "start": start,
        "end": end,
        "speaker": speaker,
        "sample_index": sample_index,
        "stats": stats,
    }


def save_split(output_dir: Path, split_name: str, data: Dict[str, np.ndarray]):
    out_path = output_dir / f"features_{split_name}.npz"
    np.savez_compressed(
        out_path,
        X=data["X"],
        y=data["y"],
        start=data["start"],
        end=data["end"],
        speaker=data["speaker"],
        sample_index=data["sample_index"],
    )
    return out_path


def main():
    args, model_conf, data_conf, event_conf = parse_args()

    seed_everything(args.seed)
    everything_deterministic()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.devices)
    model = CPCFeatureExtractor(conf=model_conf)
    model.eval()
    model.to(device)

    print(f"Using device: {device}")
    print(f"CPC checkpoint: {model_conf.cpc_model_pt}")
    print(f"Encoder frozen: {model_conf.freeze_encoder}")
    print(f"Load pretrained CPC: {model_conf.load_pretrained}")
    print(f"Frame Hz: {model_conf.frame_hz}")
    print(f"Pool context time: {event_conf.pool_context_time}")
    print(f"Feature dim: {model.output_dim}")
    print(f"Output dir: {output_dir}")

    splits = {
        "train": data_conf.train_path,
        "val": data_conf.val_path,
        "test": data_conf.test_path,
    }

    split_stats = {}
    for split_name, csv_path in splits.items():
        print(f"[{split_name}] extracting from {csv_path}")
        split_data = extract_split(
            split_name=split_name,
            csv_path=csv_path,
            model=model,
            event_conf=event_conf,
            device=device,
            batch_size=data_conf.batch_size,
            num_workers=data_conf.num_workers,
            balance_pred_shift_neg=(args.balance_pred_shift_neg == 1),
        )
        out_path = save_split(output_dir, split_name, split_data)
        split_stats[split_name] = split_data["stats"]
        print(f"[{split_name}] saved: {out_path}")
        print(f"[{split_name}] stats: {split_data['stats']}")

    if split_stats["train"]["num_events"] == 0:
        raise RuntimeError(
            "Train split produced zero pooled events. Check event parameters and CSV data."
        )

    manifest = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "device": str(device),
        "seed": args.seed,
        "balance_pred_shift_neg": int(args.balance_pred_shift_neg),
        "model_conf": asdict(model_conf),
        "event_conf": asdict(event_conf),
        "data_conf": asdict(data_conf),
        "split_stats": split_stats,
        "output_files": {
            "train": str(output_dir / "features_train.npz"),
            "val": str(output_dir / "features_val.npz"),
            "test": str(output_dir / "features_test.npz"),
        },
    }

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
