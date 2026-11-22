# -*- coding: utf-8 -*-
"""环境自检（A 负责，04 第 2 阶段产出物）。

三项必须全过（04 第 2 阶段判据）：
1. 打印 PyTorch 版本；
2. 打印 CUDA 是否可用；
3. 跑一次**三维张量前向**并打印输出形状。

另外顺手检查 A 自己的交付物在不在位：仓库骨架、configs 能否解析、splits 是否已生成。

退出码：0 = 三项全过；2 = torch 缺失或前向失败；3 = 仓库骨架/配置有问题。

用法::

    python scripts/check_env.py
    python scripts/check_env.py --json       # 机器可读输出
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dp3d import REPO_ROOT, config_hash, git_commit, load_config, repo_path  # noqa: E402

REQUIRED_DIRS = (
    "dp3d/data",
    "dp3d/eval",
    "dp3d/fastpath",
    "dp3d/slowpath",
    "dp3d/fusion",
    "scripts",
    "configs",
    "checkpoints",
    "data/raw",
    "data/interim",
    "data/processed",
    "data/splits",
    "results/roi",
    "results/mask",
    "results/measure",
    "results/pred",
    "results/figures",
    "results/failure_cases",
    "reports",
    "dist",
    "docs",
)

THREE_DS = (16, 16, 16)


def probe_modules() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for name in ("numpy", "scipy", "yaml", "torch", "trimesh", "matplotlib"):
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            spec = None
        if spec is None:
            out[name] = None
            continue
        try:
            mod = __import__(name)
            out[name] = str(getattr(mod, "__version__", "已安装"))
        except Exception as exc:
            out[name] = "已安装但导入失败（%s）" % exc
    return out


def check_torch() -> Tuple[Dict[str, Any], List[str]]:
    """三项里的三项：版本 / CUDA / 三维张量前向形状。"""
    info: Dict[str, Any] = {"available": False, "version": None, "cuda_available": None, "forward_shape": None}
    failures: List[str] = []
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:
        failures.append("PyTorch 未安装或导入失败：%s" % exc)
        failures.append("装 GPU 版： pip install torch --index-url https://download.pytorch.org/whl/cu121")
        return info, failures

    info["available"] = True
    info["version"] = str(torch.__version__)
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["cuda_device"] = torch.cuda.get_device_name(0) if info["cuda_available"] else None
    try:
        net = nn.Sequential(
            nn.Conv3d(1, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(4, 1, kernel_size=3, padding=1),
        )
        x = torch.zeros(1, 1, *THREE_DS)
        with torch.no_grad():
            y = net(x)
        info["forward_shape"] = list(y.shape)
    except Exception as exc:
        failures.append("三维张量前向失败：%s" % exc)
    if not info["cuda_available"]:
        failures.append(
            "CUDA 不可用：CPU 也能跑通数据与评测链路，但 B/C 的训练会非常慢；"
            "先确认显卡驱动与 torch 的 CUDA 版本是否匹配"
        )
    return info, failures


def check_repo() -> Tuple[Dict[str, Any], List[str]]:
    info: Dict[str, Any] = {"missing_dirs": [], "configs": {}, "splits": {}}
    problems: List[str] = []
    for rel in REQUIRED_DIRS:
        if not (REPO_ROOT / rel).is_dir():
            info["missing_dirs"].append(rel)
    if info["missing_dirs"]:
        problems.append("缺少目录：%s" % ", ".join(info["missing_dirs"]))
    for name in ("configs/data.yaml", "configs/eval.yaml"):
        try:
            cfg = load_config(name)
            info["configs"][name] = {"keys": len(cfg), "config_hash": config_hash(name)}
            if not cfg:
                problems.append("%s 解析出来是空的" % name)
        except Exception as exc:
            info["configs"][name] = {"error": str(exc)}
            problems.append("%s 解析失败：%s" % (name, exc))
    for name in ("data/splits/patient_split.json", "data/splits/frozen_testset.csv"):
        p = repo_path(name)
        info["splits"][name] = p.exists()
        if not p.exists():
            problems.append(
                "%s 尚未生成 —— 先在 W1 第一天完成数据下载实测，"
                "再跑 python scripts/prepare_data.py --config configs/data.yaml" % name
            )
    return info, problems


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DualPath-3D 环境自检")
    parser.add_argument("--json", action="store_true", help="输出 JSON，便于流水线消费")
    args = parser.parse_args(argv)

    modules = probe_modules()
    torch_info, torch_failures = check_torch()
    repo_info, repo_problems = check_repo()
    usage = shutil.disk_usage(str(REPO_ROOT))

    report = {
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "modules": modules,
        "torch": torch_info,
        "repo": repo_info,
        "disk_free_gb": round(usage.free / (1024 ** 3), 2),
        "commit": git_commit(),
        "environment": {
            "virtual_env": os.environ.get("VIRTUAL_ENV") or os.environ.get("CONDA_PREFIX") or None
        },
        "failures": torch_failures + repo_problems,
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("=" * 74)
        print("DualPath-3D 环境自检")
        print("=" * 74)
        print("Python        : %s" % report["python"]["version"])
        print("解释器        : %s" % report["python"]["executable"])
        print("系统          : %s" % report["python"]["platform"])
        print("虚拟环境      : %s" % (report["environment"]["virtual_env"] or "（未激活，建议用 venv/conda）"))
        print("-" * 74)
        print("依赖状态：")
        for name, version in modules.items():
            if version is None:
                tag = "缺失" if name in ("numpy", "torch") else "缺失（可选）"
            else:
                tag = version
            print("  %-12s %s" % (name, tag))
        print("-" * 74)
        print("三项必须全过：")
        print("  1) PyTorch 版本     : %s" % (torch_info["version"] or "未安装"))
        print("  2) CUDA 是否可用    : %s%s" % (
            torch_info["cuda_available"],
            ("（%s）" % torch_info.get("cuda_device")) if torch_info.get("cuda_device") else "",
        ))
        print("  3) 三维张量前向形状 : %s" % (torch_info["forward_shape"] or "未执行"))
        print("-" * 74)
        print("仓库结构：")
        print("  必需目录           : %s" % ("齐全" if not repo_info["missing_dirs"] else "缺 %d 个" % len(repo_info["missing_dirs"])))
        for name, detail in repo_info["configs"].items():
            print("  %-18s %s" % (name, detail))
        print("  splits 已生成      : %s" % repo_info["splits"])
        print("  仓库剩余磁盘       : %.2f GB" % report["disk_free_gb"])
        print("  代码版本           : %s" % report["commit"])
        print("-" * 74)
        if report["failures"]:
            print("未通过项：")
            for item in report["failures"]:
                print("  ✗ %s" % item)
        else:
            print("全部通过：环境可以开始跑 prepare_data.py 与 evaluate.py。")

    torch_ok = torch_info["available"] and not [
        f for f in torch_failures if "前向" in f or "未安装" in f
    ]
    if not torch_ok:
        return 2
    if repo_problems:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
