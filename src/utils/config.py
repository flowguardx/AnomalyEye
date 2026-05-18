"""簡易 dict-as-attribute 設定容器，支援 YAML 載入。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


class Config(dict):
    """以屬性方式存取的設定 dict（遞迴包裝巢狀結構）。"""

    def __init__(self, data: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        if data:
            for key, value in data.items():
                self[key] = self._wrap(value)

    @classmethod
    def _wrap(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(v) for v in value]
        return value

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = self._wrap(value)

    def get_path(self, key: str, root: Path | None = None) -> Path:
        """讀取設定中的路徑字串，並轉為（可選）相對於 root 的 Path。"""
        raw = self[key]
        path = Path(raw)
        if root is not None and not path.is_absolute():
            path = root / path
        return path


def load_config(path: str | Path) -> Config:
    """讀取 YAML 設定檔。"""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Config(data)
