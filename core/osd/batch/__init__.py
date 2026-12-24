"""Several versions of a model side by side, each in its own process."""
from osd.batch.options import DEFAULT_YAML, OptionError, load_options
from osd.batch.runner import Outcome, run_batch
from osd.batch.worker import evaluate, summary

__all__ = ["DEFAULT_YAML", "OptionError", "Outcome", "evaluate", "load_options", "run_batch", "summary"]
