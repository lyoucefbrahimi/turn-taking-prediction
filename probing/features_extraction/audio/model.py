
from dataclasses import dataclass
from utils import everything_deterministic

everything_deterministic()

@dataclass
class ModelConfig:
    
    sample_rate: int = 16000
    frame_hz: int = 50
    
    context_limit_sec: float = -1.0
    cpc_model_pt: str = "default"
    freeze_encoder: int = 1
    only_feature_extraction: int = 0
    context_limit: int = -1 # in frames (-1: unlimited)
    dim: int = 256
    context_limit_cpc_sec: float = -1
    load_pretrained: int = 1  
    
    dropout: float = 0.1
    classifier_out_dim: int = 1  # shift/hold: 2-class      

    
    @staticmethod
    def add_argparse_args(parser, fields_added=[]):
        for k, v in ModelConfig.__dataclass_fields__.items():
            
            parser.add_argument(f"--SH_{k}", type=v.type, default=v.default)
            fields_added.append(k)
            
        return parser, fields_added

    @staticmethod
    def args_to_conf(args):
        return ModelConfig(
            **{
                k.replace("SH_", ""): v
                for k, v in vars(args).items()
                if k.startswith("SH_")
            }
        )
