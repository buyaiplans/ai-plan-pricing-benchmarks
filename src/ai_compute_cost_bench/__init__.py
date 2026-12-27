"""ai-compute-cost-bench: Open-source AI subscription & Cloud GPU cost benchmark CLI."""

from .engine import (
    API_MODEL_RATES,
    calculate_breakeven,
    evaluate_gpu_workload,
    load_ai_plans,
    load_cloud_gpus,
)

__version__ = "2026.12.2"
__all__ = [
    "__version__",
    "API_MODEL_RATES",
    "calculate_breakeven",
    "evaluate_gpu_workload",
    "load_ai_plans",
    "load_cloud_gpus",
]
