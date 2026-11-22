# -*- coding: utf-8 -*-
"""评测层（A 负责）：唯一指标实现。

约定（见《04_分工与交付全流程.md》第二节「评测脚本的唯一入口」行）：
``dualpath3d/eval/metrics.py`` 是唯一指标实现，任何人不得另写一份指标；
唯一入口是 ``scripts/evaluate.py``。
"""

from .metrics import (  # noqa: F401
    aggregate,
    dice_macro,
    dice_micro,
    hd95_for_instance,
    metric_record,
    per_case_metrics,
    recall_localization,
    surface_distances,
)

__all__ = [
    "aggregate",
    "dice_macro",
    "dice_micro",
    "hd95_for_instance",
    "metric_record",
    "per_case_metrics",
    "recall_localization",
    "surface_distances",
]
