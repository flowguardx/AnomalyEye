"""Device 解析（auto / cuda / cpu）。"""
from __future__ import annotations


def resolve_device(preference: str = "auto") -> str:
    """根據設定回傳實際裝置字串。"""
    pref = (preference or "auto").lower()
    if pref == "cpu":
        return "cpu"

    try:
        import torch

        if pref == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        # auto
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
