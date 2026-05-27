
from torch import Tensor
from torch.utils.data import Dataset
import pandas as pd

import json
from typing import Dict, Union

from audio import load_waveform
from utils import vad_list_to_onehot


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


class VapDataset(Dataset):
    def __init__(
        self,
        path,
        horizon: float = 2,
        sample_rate: int = 16_000,
        frame_hz: int = 50,
        mono: bool = False,
    ):
        self.path = path
        self.df = load_df(path)

        self.sample_rate = sample_rate
        self.frame_hz = frame_hz
        self.horizon = horizon
        self.mono = mono

        self.audio_path_conv_cash = {}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Union[Tensor, str, int, float]]:
        d = self.df.iloc[idx]
        # Duration can be 19.99999999999997 for some clips and result in wrong vad-shape
        # so we round it to nearest second
        
        # print(os.uname()[1])
        # print(d["audio_path"])
        audio_path = str(d["audio_path"])

        dur = round(d["end"] - d["start"])
        w, _ = load_waveform(
            audio_path,
            start_time=d["start"],
            end_time=d["end"],
            sample_rate=self.sample_rate,
            mono=self.mono,
        )
        vad = vad_list_to_onehot(
            d["vad_list"], duration=dur + self.horizon, frame_hz=self.frame_hz
        )

        return {
            "session": d["session"],
            "waveform": w,
            "vad": vad,
            "dataset": d["dataset"],
        }
