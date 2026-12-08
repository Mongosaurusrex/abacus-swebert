from .parallel_europarl import load_europarl_en_sv
from .parallel_opus100 import load_opus100_en_sv
from .superlim_eval import load_superlim_eval_datasets

__all__ = [
    "load_opus100_en_sv",
    "load_europarl_en_sv",
    "load_superlim_eval_datasets",
]
