# -*- coding: utf-8 -*-
"""DualPath-3D unified Python package.

The package groups the semantic fast path, the geometry/FDI stage, the shared
data loaders and the single evaluation implementation under one import name.
All command-line entry points live in the repository-level ``scripts/`` folder.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

__version__ = "1.0.0"

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"
DOCS_DIR = REPO_ROOT / "docs"
RESULTS_DIR = REPO_ROOT / "results"
SRC_DIR = REPO_ROOT / "src"

__all__ = [
    "CONFIGS_DIR",
    "DATA_DIR",
    "DOCS_DIR",
    "REPO_ROOT",
    "RESULTS_DIR",
    "SRC_DIR",
]


# ---------------------------------------------------------------------------
# 路径工具
# ---------------------------------------------------------------------------
def repo_path(*parts: str) -> Path:
    """把相对路径解析到仓库根下；已是绝对路径则原样返回。"""
    p = Path(*parts)
    return p if p.is_absolute() else (REPO_ROOT / p)


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def utc_now() -> str:
    """结果 JSON 里的 timestamp 统一用 UTC 秒级 ISO8601，避免跨机器时区差异。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def round6(value: Any) -> Any:
    """数值一律 round 到 6 位小数后落盘，保证换机器重跑逐位一致。"""
    if value is None:
        return None
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return value


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    text = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 配置读取
#   优先 PyYAML；没装 PyYAML 时退到本文件内的极小 YAML 子集解析器，保证
#   「只装了 numpy 的干净机器」也能把整条链路跑通（04 第 2 阶段的降级预案：
#   编译型/第三方依赖装不上时改用 CPU 最小依赖集）。
#   子集解析器只支持本仓库 configs/ 实际用到的形态：
#     顶层 `key: value`、`key:` + 缩进子键、行内列表 `[a, b]`、`#` 注释。
# ---------------------------------------------------------------------------
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")


def _coerce_scalar(text: str) -> Any:
    t = text.strip()
    if t == "" or t in ("null", "~", "None"):
        return None
    if t in ("true", "True", "yes"):
        return True
    if t in ("false", "False", "no"):
        return False
    if len(t) >= 2 and t[0] == "[" and t[-1] == "]":
        inner = t[1:-1].strip()
        return [] if not inner else [_coerce_scalar(x) for x in inner.split(",")]
    if len(t) >= 2 and t[0] == t[-1] and t[0] in ("'", '"'):
        return t[1:-1]
    if _INT_RE.match(t):
        return int(t)
    if _FLOAT_RE.match(t):
        return float(t)
    return t


class _Pending:
    """YAML 里 `key:` 后面是字典还是列表，要看到下一行才知道，先挂一个占位。"""

    __slots__ = ()


def _mini_yaml_load(text: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    top_key: Optional[str] = None
    sub_key: Optional[str] = None

    def _resolve(node: Any, as_list: bool) -> Any:
        if isinstance(node, _Pending):
            return [] if as_list else {}
        return node

    for raw in text.splitlines():
        # 去注释：整行注释与「前置空格的」行尾注释都去掉；值里的 #（如 URL 片段）不受影响
        line = re.sub(r"(^|\s)#.*$", "", raw.rstrip())
        if not line.strip():
            continue
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))

        if indent == 0:
            if stripped.startswith("- "):
                raise ValueError("mini-yaml: 不支持顶层列表: %r" % stripped)
            if ":" not in stripped:
                raise ValueError("mini-yaml: 无法解析的行: %r" % raw)
            key, _, value = stripped.partition(":")
            key = key.strip()
            if value.strip() == "":
                root[key] = _Pending()
                top_key, sub_key = key, None
            else:
                root[key] = _coerce_scalar(value)
                top_key = sub_key = None
            continue

        if top_key is None:
            raise ValueError("mini-yaml: 缩进行缺少所属键: %r" % raw)

        if stripped.startswith("- "):
            if sub_key is not None:
                box = _resolve(root[top_key], as_list=False)
                root[top_key] = box
                if not isinstance(box, dict):
                    raise ValueError("mini-yaml: %r 不是字典，装不下子键" % top_key)
                cur = _resolve(box.get(sub_key), as_list=True)
                box[sub_key] = cur
                if not isinstance(cur, list):
                    raise ValueError("mini-yaml: %r.%r 既不是列表也不是空块" % (top_key, sub_key))
                cur.append(_coerce_scalar(stripped[2:]))
            else:
                seq = _resolve(root[top_key], as_list=True)
                root[top_key] = seq
                if not isinstance(seq, list):
                    raise ValueError("mini-yaml: %r 不是列表" % top_key)
                seq.append(_coerce_scalar(stripped[2:]))
            continue

        if ":" not in stripped:
            raise ValueError("mini-yaml: 无法解析的行: %r" % raw)
        key, _, value = stripped.partition(":")
        key = key.strip()
        box = _resolve(root[top_key], as_list=False)
        root[top_key] = box
        if not isinstance(box, dict):
            raise ValueError("mini-yaml: %r 已是标量/列表，不能再挂子键 %r" % (top_key, key))
        if value.strip() == "":
            box[key] = _Pending()
            sub_key = key
        else:
            box[key] = _coerce_scalar(value)
            sub_key = None

    for key, value in list(root.items()):
        if isinstance(value, _Pending):
            root[key] = None
        elif isinstance(value, dict):
            for sk, sv in list(value.items()):
                if isinstance(sv, _Pending):
                    value[sk] = None
    return root


def load_config(path: Any) -> Dict[str, Any]:
    """读 configs/*.yaml。返回 dict；不可用时返回空 dict 而不抛异常。"""
    p = repo_path(str(path))
    if not p.exists():
        raise FileNotFoundError("配置文件不存在: %s" % p)
    text = p.read_text(encoding="utf-8")
    try:  # PyYAML 可用就走它
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        return _mini_yaml_load(text)


def config_hash(*paths: Any) -> str:
    """对配置文件字节做 sha256（取前 16 位）。同一份配置在任何机器上哈希相同。"""
    h = hashlib.sha256()
    for path in paths:
        p = repo_path(str(path))
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes() if p.exists() else b"<missing>")
    return h.hexdigest()[:16]


def git_commit(short: bool = True) -> str:
    """结果 JSON 里登记产生该结果的代码版本；非 git 目录返回 no-git。"""
    args = ["git", "rev-parse", "HEAD"]
    if short:
        args = ["git", "rev-parse", "--short", "HEAD"]
    try:
        out = subprocess.run(
            args, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "no-git"


def load_paths(paths: Iterable[Any]) -> list:
    return [repo_path(str(p)) for p in paths]
