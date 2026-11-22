"""Run semantic inference, geometry/FDI and evaluation in one command."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(script: str, *args: str) -> None:
    command = [sys.executable, str(SCRIPTS / script), *args]
    print("\n$", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="DualPath-3D end-to-end pipeline")
    parser.add_argument("--split", default="frozen", choices=("val", "frozen"))
    parser.add_argument("--config", default="configs/fastpath_binary.yaml")
    parser.add_argument("--ckpt", default="checkpoints/fastpath_binary/best.pt")
    parser.add_argument("--skip-fast", action="store_true", help="reuse existing masks")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    if not args.skip_fast:
        run(
            "infer_fast.py",
            "--config",
            args.config,
            "--ckpt",
            args.ckpt,
            "--split",
            args.split,
        )

    geometry_split = "frozen_test" if args.split == "frozen" else "val"
    run("run_geometry.py", "--split", geometry_split)
    if not args.skip_eval:
        run("evaluate_geometry.py", "--split", geometry_split, "-v")


if __name__ == "__main__":
    main()
