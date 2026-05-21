
import pandas as pd
import json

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
