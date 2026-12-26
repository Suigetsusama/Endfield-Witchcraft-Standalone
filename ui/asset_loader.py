from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap

from core.models import Card

PROJECT_ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent.parent
)
DEFAULT_ASSET_ROOT = PROJECT_ROOT / "assets" / "captured"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

_VALID_BACK_KINDS = frozenset({"gold", "kingdom", "wild", "rewind", "plain"})
_VALID_SHOP_CATEGORIES = frozenset({"blessings", "packs", "changes"})
_COVERAGE_CATEGORIES: Tuple[str, ...] = (
    "cards",
    "enchant_backs",
    "blessings",
    "packs",
    "changes",
)


def safe_asset_slug(text: str) -> str:
    """安全文件名片段（与抓取器规则一致：保留中文/字母/数字/_/-，截断至 40 字符）。"""
    raw = str(text or "").strip()
    out: List[str] = []
    for ch in raw:
        if ch.isalnum() or ch in ("_", "-") or ("\u4e00" <= ch <= "\u9fff"):
            out.append(ch)
        else:
            out.append("_")
    slug = "".join(out)[:40]
    return slug or "item"


class CapturedAssetLoader:
    """纯 PyQt6 只读官图素材管理器（支持中文路径、内存/缩放双缓存、缺失优雅降级）。"""

    def __init__(self, asset_root: Optional[Path] = None) -> None:
        self.asset_root: Path = Path(asset_root) if asset_root is not None else DEFAULT_ASSET_ROOT
        self._raw_cache: Dict[str, Optional[QPixmap]] = {}
        self._scaled_cache: Dict[Tuple[str, int, int], QPixmap] = {}

    def _load_raw(self, rel_path: str) -> Optional[QPixmap]:
        if rel_path in self._raw_cache:
            return self._raw_cache[rel_path]
        full_path = self.asset_root / rel_path
        if not full_path.is_file():
            self._raw_cache[rel_path] = None
            return None
        pixmap = QPixmap(str(full_path))
        if pixmap.isNull():
            self._raw_cache[rel_path] = None
            return None
        self._raw_cache[rel_path] = pixmap
        return pixmap

    def _get_scaled(self, rel_path: str, width: int, height: int) -> Optional[QPixmap]:
        w = max(1, int(width))
        h = max(1, int(height))
        cache_key = (rel_path, w, h)
        cached = self._scaled_cache.get(cache_key)
        if cached is not None:
            return cached
        raw = self._load_raw(rel_path)
        if raw is None:
            return None
        scaled = raw.scaled(
            w,
            h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._scaled_cache[cache_key] = scaled
        return scaled

    def get_card_pixmap(self, card: Card, width: int, height: int) -> Optional[QPixmap]:
        """精确查找牌面官方素材 cards/{suit}_{rank}_{ench or 'plain'}.png；未命中返回 None。"""
        ench = card.enchantment if card.enchantment else "plain"
        rel_path = f"cards/{card.suit.value}_{card.rank}_{ench}.png"
        return self._get_scaled(rel_path, width, height)

    def get_enchant_back_pixmap(
        self, enchantment: Optional[str], width: int, height: int
    ) -> Optional[QPixmap]:
        """查找附术牌背素材 enchant_backs/{kind}.png；未命中返回 None。"""
        kind = str(enchantment or "plain").strip().lower()
        if kind not in _VALID_BACK_KINDS:
            kind = "plain"
        rel_path = f"enchant_backs/{kind}.png"
        return self._get_scaled(rel_path, width, height)

    def get_shop_art_pixmap(
        self, category: str, slug: str, width: int, height: int
    ) -> Optional[QPixmap]:
        """查找商店商品插画 {category}/{slug}_art.png；未命中返回 None。"""
        cat = str(category or "").strip().lower()
        if cat not in _VALID_SHOP_CATEGORIES:
            return None
        clean_slug = str(slug or "").strip()
        if not clean_slug or "/" in clean_slug or "\\" in clean_slug or ".." in clean_slug:
            return None
        rel_path = f"{cat}/{clean_slug}_art.png"
        return self._get_scaled(rel_path, width, height)

    def coverage_summary(self) -> Dict[str, int]:
        """统计本地已抓取的 cards / enchant_backs / blessings / packs / changes PNG 数量。"""
        summary: Dict[str, int] = {}
        for cat in _COVERAGE_CATEGORIES:
            subdir = self.asset_root / cat
            if not subdir.is_dir():
                summary[cat] = 0
                continue
            summary[cat] = sum(
                1 for p in subdir.iterdir() if p.is_file() and p.suffix.lower() == ".png"
            )
        return summary

    def clear_cache(self) -> None:
        self._raw_cache.clear()
        self._scaled_cache.clear()


def discover_rl_checkpoints(models_dir: Optional[Path] = None) -> List[Path]:
    """扫描 models/*.npz 权重文件，按修改时间倒序排列（最新排最前）；目录不存在时返回 []。"""
    target_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    if not target_dir.is_dir():
        return []
    candidates = [
        p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() == ".npz"
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates


def _short_model_tag(path: Path) -> str:
    m = re.search(r"_(v\d+(?:\.\d+)?)", path.stem, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return path.stem[:10]


def discover_legacy_ai_pool(
    models_dir: Optional[Path] = None,
    exclude_path: Optional[str] = None,
) -> List[Tuple[str, Path]]:
    """扫描可用于「🧑 凡人」旧规速攻池的历史权重（v1~v7 / legacy_pool），返回 [(tag, Path), ...]。

    同时兼容源码运行（`models/` + `releases/legacy_ai_pool/`）与打包绿色版（`models/legacy_pool/`）。
    自动排除当前选中的主模型（如最新 v8），并按短标签去重。
    """
    base_models = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    excl_resolved: Optional[Path] = None
    if exclude_path:
        try:
            excl_resolved = Path(exclude_path).resolve()
        except Exception:
            excl_resolved = None

    search_dirs: List[Path] = [
        base_models / "legacy_pool",
        base_models.parent / "releases" / "legacy_ai_pool",
        base_models,
    ]
    seen_files: set[str] = set()
    seen_tags: set[str] = set()
    pool: List[Tuple[str, Path]] = []

    for d in search_dirs:
        if not d.is_dir():
            continue
        files = sorted(
            (p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".npz"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in files:
            try:
                rp = p.resolve()
            except Exception:
                rp = p
            if excl_resolved is not None and rp == excl_resolved:
                continue
            key_str = str(rp).lower()
            if key_str in seen_files:
                continue
            stem_l = p.stem.lower()
            # 跳过最新 v8+ 主模型（仅把历史旧规池 v1~v7 或显式放在 legacy_pool 目录里的纳入凡人池）
            in_legacy_dir = d.name.lower() in ("legacy_pool", "legacy_ai_pool")
            if not in_legacy_dir and (
                "_v8" in stem_l
                or "_v9" in stem_l
                or "_v10" in stem_l
                or "_v11" in stem_l
                or "full_v8" in stem_l
            ):
                continue
            tag = _short_model_tag(p)
            # 同版本如 v5 与 v5_final 只留最新一份，保持凡人老哥池风格均衡
            if tag in seen_tags:
                continue
            seen_files.add(key_str)
            seen_tags.add(tag)
            pool.append((tag, p))
    return pool
