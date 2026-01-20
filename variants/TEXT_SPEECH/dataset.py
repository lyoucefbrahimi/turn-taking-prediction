import math
import json
from glob import glob
from os.path import join
from typing import Dict, List, Optional, Union

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel

from audio import load_waveform
from utils import vad_list_to_onehot

DATASETS = ["fisher", "switchboard", "candor", "callhome", "callfriend", "maptask"]

# Load only once when the dataset is imported
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert_model = BertModel.from_pretrained("bert-base-uncased")
bert_model.eval()


def load_df(path):
    def _vl(x):
        return json.loads(x)
        # if isinstance(x, str):
        #     if len(x) > 0:
        #         return json.loads(x)
        # return x

    def _session(x):
        return str(x)

    converters = {
        "vad_list": _vl,
        "session": _session,
    }
    return pd.read_csv(path, converters=converters)


def combine_dsets(root):
    splits = {}
    for split in ["train", "val", "test"]:
        tmp = []
        for file in glob(join(root, f"{split}*")):
            tmp.append(load_df(file))
        splits[split] = pd.concat(tmp)

    new_name = basename(root)
    splits["train"].to_csv(f"data/{new_name}_train.csv", index=False)
    splits["val"].to_csv(f"data/{new_name}_val.csv", index=False)
    splits["test"].to_csv(f"data/{new_name}_test.csv", index=False)
    print(f"Saved splits to data/{new_name}_[train/val/test].csv")


class VapDataset(Dataset):
    def __init__(
        self,
        path,
        horizon: float = 2,
        sample_rate: int = 16_000,
        frame_hz: int = 50,
        mono: bool = False,
        text_embed_mode: str = "per_speaker",
    ):
        self.path = path
        self.df = load_df(path)

        self.sample_rate = sample_rate
        self.frame_hz = frame_hz
        self.horizon = horizon
        self.mono = mono
        assert text_embed_mode == "per_speaker", "Only per_speaker text embeddings are supported."
        self.text_embed_mode = text_embed_mode

        self.audio_path_conv_cash = {}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Union[Tensor, str, int, float]]:
        d = self.df.iloc[idx]
        # Duration can be 19.99999999999997 for some clips and result in wrong vad-shape
        # so we round it to nearest second
        audio_path = str(d["audio_path"])

        dur = round(d["end"] - d["start"])
        w, _ = load_waveform(
            audio_path,
            start_time=d["start"],
            end_time=d["end"],
            sample_rate=self.sample_rate,
            mono=self.mono,
        )
        
        n_frames = int((dur + self.horizon) * self.frame_hz)
        vad = vad_list_to_onehot(
            d["vad_list"], duration=dur + self.horizon, frame_hz=self.frame_hz
        )

        def _parse_json_field(value: Optional[Union[str, List]]) -> Optional[List]:
            if isinstance(value, list):
                return value
            if isinstance(value, str) and value.strip():
                try:
                    return json.loads(value)
                except json.JSONDecodeError:
                    return None
            return None

        aligned_transcript = _parse_json_field(d.get("aligned_transcript"))

        def _encode_tokens(tokens):
            if len(tokens) == 0:
                tokens = ["[PAD]"]
            encoding = tokenizer(
                tokens,
                is_split_into_words=True,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            with torch.no_grad():
                output = bert_model(**encoding)
            return output.last_hidden_state[0, 1 : 1 + len(tokens)]

        def _spread_exact(
            alignments: List[Dict[str, Union[str, float]]],
            embeddings: torch.Tensor,
        ) -> torch.Tensor:
            bert_dim = embeddings.shape[-1] if embeddings.ndim > 1 else bert_model.config.hidden_size
            speaker_embed = torch.zeros((n_frames, bert_dim))
            if not alignments or embeddings.shape[0] == 0:
                return speaker_embed

            for align, embedding in zip(alignments, embeddings):
                start_time = float(align.get("start", 0.0))
                end_time = float(align.get("end", start_time))

                start_idx = max(0, int(math.floor(start_time * self.frame_hz)))
                end_idx = min(n_frames, int(math.ceil(end_time * self.frame_hz)))
                if end_idx <= start_idx:
                    end_idx = min(n_frames, start_idx + 1)

                speaker_embed[start_idx:end_idx] = embedding

            return speaker_embed

        sample = {
            "session": d["session"],
            "waveform": w,
            "vad": vad,
            "dataset": d["dataset"],
        }

        num_speakers = vad.shape[1]
        bert_dim = bert_model.config.hidden_size
        per_speaker_embeds = []
        for speaker_idx in range(num_speakers):
            speaker_alignment = (
                aligned_transcript[speaker_idx]
                if isinstance(aligned_transcript, list)
                and len(aligned_transcript) > speaker_idx
                and isinstance(aligned_transcript[speaker_idx], list)
                else None
            )
            if speaker_alignment is None or len(speaker_alignment) == 0:
                raise ValueError(
                    f"Missing word-level alignment for speaker {speaker_idx} "
                    f"in session {d.get('session', f'sample_{idx}') }"
                )
            tokens = [str(entry.get("token", "[PAD]")) for entry in speaker_alignment]
            token_embeddings = _encode_tokens(tokens)
            aligned = _spread_exact(speaker_alignment, token_embeddings)
            per_speaker_embeds.append(aligned)
        sample["bert_embeds_per_speaker"] = torch.stack(per_speaker_embeds, dim=0)
        
        return sample

if __name__ == "__main__":
    from os.path import basename

    # root = "data/sliding_window_ad20_ov1_ho2"
    # splits = combine_dsets(root)

    dset = VapDataset(path="data/sliding_window_ad20_ov1_ho2_val.csv")

    d = dset[0]

    dloader = DataLoader(dset, batch_size=4, num_workers=4, shuffle=True)

    batch = next(iter(dloader))
