"""Data subpackage: paired jsonl loading + OPD collator."""
from opd.data.load_paired import load_paired_dataset
from opd.data.collator import DataCollatorForOPD

__all__ = ["load_paired_dataset", "DataCollatorForOPD"]
