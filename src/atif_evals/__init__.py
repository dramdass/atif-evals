"""Get agent runs into ATIF, and turn them into calibrated evals and benchmarks."""
import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

__version__ = "0.1.11"
