from __future__ import annotations

"""《终末地 · 巫数乱斗》巫术乱斗Go 1:1 官方风格精装单机客户端。

设计目标：
- 所有对局规则 100% 复用 `sim/`（WitchcraftBrawlEnv / SimRulesConfig / ISMCTSBot /
  RLBot / WitchcraftGoCoach），本模块只负责 PyQt6 展示与交互。
- 不修改 `sim/` 任何文件，不修改旧 `ui/sim_playground.py`（保留作规则调试台）。
- 三页式干净界面：四方牌桌 / 5 槽商店 / 终局结算；顶栏 + 底栏极简资源条；
  牌库一览、战报、对手查牌与设置均以弹窗承载，避免信息堆叠。
"""

import argparse
from collections import Counter
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PyQt6.QtCore import QPoint, QRect, QRectF, QSize, Qt, QTimer, QUrl
from PyQt6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLayoutItem,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.models import Card, ShopItem, Suit
from core.shop_advisor import BlessingDB
from core.solver import solve_turn
from sim import (
    ALL_SUPPORTED_DIFFICULTY_KEYS,
    Action,
    ActionType,
    ActorCriticNet,
    CatBot,
    CoachAdvice,
    GodBot,
    HeuristicBot,
    ISMCTSBot,
    ISMCTSConfig,
    MasterBot,
    MortalBot,
    PERSONA_DIFFICULTY_KEYS,
    PERSONA_META,
    RLBot,
    RandomBot,
    SimRulesConfig,
    WitchcraftBrawlEnv,
    WitchcraftGoCoach,
    build_persona_bot,
    difficulty_badge_color,
    difficulty_short_badge,
    normalize_difficulty_key,
)
from sim.blessings_engine import CHOOSE_SUIT_ORDER, ensure_blessing_params
from ui.asset_loader import (
    CapturedAssetLoader,
    discover_legacy_ai_pool,
    discover_rl_checkpoints,
    safe_asset_slug,
)

_ROOT_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent.parent
)
_DEFAULT_BLESSINGS_PATH = _ROOT_DIR / "data" / "blessings.json"
APP_TITLE = "《终末地 · 巫数乱斗》巫术乱斗Go 单机版"
PROJECT_REPO_URL = "https://github.com/Suigetsusama/Endfield-Witchcraft-Standalone"
PROJECT_ISSUES_URL = f"{PROJECT_REPO_URL}/issues/new"
DEFAULT_WINDOW_SIZE = (1380, 840)
MIN_WINDOW_SIZE = (1180, 740)

_DIFFICULTY_CHOICES: Tuple[Tuple[str, str], ...] = (
    (PERSONA_META["god"]["label"], "god"),
    (PERSONA_META["master"]["label"], "master"),
    (PERSONA_META["mortal"]["label"], "mortal"),
    (PERSONA_META["cat"]["label"], "cat"),
)
_SEAT_DIFFICULTY_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("👑 神", "god"),
    ("⚔️ 大师", "master"),
    ("🧑 凡人", "mortal"),
    ("🐱 小能猫", "cat"),
)

_ENCHANT_CN: Dict[str, str] = {
    "gold": "黄金",
    "kingdom": "王国",
    "wild": "多彩",
    "rewind": "回溯",
}

_ENCHANT_SHORT: Dict[str, str] = {
    "gold": "金",
    "kingdom": "王",
    "wild": "彩",
    "rewind": "回",
}

_ENCHANT_COLORS: Dict[str, str] = {
    "gold": "#FACC15",
    "kingdom": "#38BDF8",
    "wild": "#E879F9",
    "rewind": "#34D399",
    "plain": "#2563EB",
}

_BLESSING_SUIT_PARAM_KEY: Dict[str, str] = {
    "morph_suit": "morph_suit",
    "converge_suit": "converge_suit",
    "grow_strong": "grow_strong_suit",
}

_BLESSING_SHORT_HINT: Dict[str, str] = {
    "siege_city": "夺城+4",
    "limit_expand": "容器扩张+4",
    "goliath": "歌莉娅+10",
    "revive_buff": "复生",
    "crimson_form": "绯色+1",
    "dark_humor": "黑色+1",
    "omen_mourning": "黑桃+1",
    "omen_unbridled": "梅花+1",
    "omen_order": "方片+1",
    "omen_sincerity": "红桃+1",
}

_SUIT_DISPLAY_CN: Dict[Suit, str] = {
    Suit.SPADES: "黑桃",
    Suit.HEARTS: "红桃",
    Suit.DIAMONDS: "方片",
    Suit.CLUBS: "梅花",
    Suit.WILD: "多彩",
}

_SUIT_ORDER: Tuple[Suit, ...] = (
    Suit.SPADES,
    Suit.HEARTS,
    Suit.DIAMONDS,
    Suit.CLUBS,
)

_STRICT60_COSTS: Dict[str, float] = {
    "lock": 0.5,
    "refresh": 1.8,
    "buy_blessing": 2.0,
    "buy_suit_blessing": 3.0,
    "buy_pack": 4.5,
    "buy_change": 6.5,
}

_DEFAULT_90_COSTS: Dict[str, float] = dict(SimRulesConfig().shop_action_time_costs)

SHOP_TIMER_PRESETS: Dict[str, Dict[str, Any]] = {
    "strict60": {
        "label": "实机严格 60s（推荐）",
        "shop_time_limit_enabled": True,
        "shop_time_budget_sec": 60.0,
        "max_shop_actions_per_round": 18,
        "shop_action_time_costs": dict(_STRICT60_COSTS),
    },
    "normal90": {
        "label": "宽松 90s（默认兼容）",
        "shop_time_limit_enabled": True,
        "shop_time_budget_sec": 90.0,
        "max_shop_actions_per_round": 30,
        "shop_action_time_costs": dict(_DEFAULT_90_COSTS),
    },
    "off": {
        "label": "不限时",
        "shop_time_limit_enabled": False,
        "shop_time_budget_sec": 90.0,
        "max_shop_actions_per_round": 30,
        "shop_action_time_costs": dict(_DEFAULT_90_COSTS),
    },
}


# ---------------------------------------------------------------------------
# 公共格式化/样式小工具
# ---------------------------------------------------------------------------


def _suit_color(suit: Suit) -> str:
    if suit in (Suit.HEARTS, Suit.DIAMONDS):
        return "#EC4899"
    if suit == Suit.WILD:
        return "#9333EA"
    return "#0F172A"


def _suit_badge_from_value(value: Any) -> str:
    if value is None:
        return ""
    try:
        s = Suit(str(value))
    except ValueError:
        return str(value)
    return f"{s.symbol}{_SUIT_DISPLAY_CN.get(s, s.cn_name)}"


def _bound_suit_badge(blessing_id: str, params: Dict[str, Any]) -> str:
    key = _BLESSING_SUIT_PARAM_KEY.get(blessing_id)
    if not key:
        return ""
    val = params.get(key)
    if not val:
        return ""
    return f" [主色: {_suit_badge_from_value(val)}]"


def _format_card_text(card: Card) -> str:
    base = f"{card.suit.symbol}{card.rank}"
    if card.enchantment and card.enchantment in _ENCHANT_CN:
        return f"{base}[{_ENCHANT_CN[card.enchantment]}]"
    if card.enchantment:
        return f"{base}[{card.enchantment}]"
    return base


def _format_card_plain(card: Card) -> str:
    return f"{card.suit.symbol}{card.rank}"


def build_rules_config(
    pool_mode: str = "full51",
    turn_mode: str = "turn_sync",
    shop_timer_preset: str = "strict60",
    pool_tiering: str = "official_r1_r2",
) -> SimRulesConfig:
    """按当前客户端设置构造 SimRulesConfig（不改动 sim/config.py 默认值）。"""
    preset = SHOP_TIMER_PRESETS.get(shop_timer_preset, SHOP_TIMER_PRESETS["strict60"])
    is_official = str(pool_tiering) == "official_r1_r2"
    return SimRulesConfig(
        table_turn_mode=str(turn_mode),
        blessing_pool_mode=str(pool_mode),
        blessing_pool_tiering=str(pool_tiering),
        m1_implemented_only=(str(pool_mode) == "m1"),
        shop_time_limit_enabled=bool(preset["shop_time_limit_enabled"]),
        shop_time_budget_sec=float(preset["shop_time_budget_sec"]),
        max_shop_actions_per_round=int(preset["max_shop_actions_per_round"]),
        shop_action_time_costs=dict(preset["shop_action_time_costs"]),
        shop_refresh_no_repeat=True,
        shop_archetype_synergy_slot=True,
        official_shop_weights_v2=is_official,
        # 77 局实锤：official_shop_weights_v2=True 时由 ShopEngine 按槽位分流（槽 4 50/50 花色/随机，满槽槽 2 1/3 附术/花色/随机）
        change_card_weights=None,
    )


def _card_bg_and_border(
    enchantment: Optional[str], selected: bool = False
) -> Tuple[str, str]:
    if enchantment == "gold":
        bg = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #FEF9C3, stop:1 #FDE047)"
        border = "#F59E0B"
    elif enchantment == "kingdom":
        bg = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #E0F2FE, stop:1 #93C5FD)"
        border = "#2563EB"
    elif enchantment == "wild":
        bg = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #F3E8FF, stop:1 #BFDBFE)"
        border = "#9333EA"
    elif enchantment == "rewind":
        bg = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #F8FAFC, stop:1 #CBD5E1)"
        border = "#64748B"
    else:
        bg = "#F8FAFC"
        border = "#CBD5E1"
    if selected:
        border = "#22D3EE"
    return bg, border


def _style_coach_badge_label(
    lbl: QLabel,
    text: str,
    recommended: bool = False,
    visible: Optional[bool] = None,
) -> None:
    lbl.setText(text)
    if visible is None:
        visible = bool(text)
    lbl.setVisible(bool(visible))
    if recommended:
        lbl.setStyleSheet(
            "background-color: #FACC15; color: #111827; border-radius: 6px; "
            "padding: 1px 6px; font-size: 11px; font-weight: bold; border: none;"
        )
    else:
        lbl.setStyleSheet(
            "background-color: #0E2233; color: #22D3EE; border: 1px solid #22D3EE; "
            "border-radius: 6px; padding: 1px 6px; font-size: 11px; font-weight: bold;"
        )


def _fmt_coach_pct(pct: Optional[float], decimals: int = 0) -> str:
    """统一概率百分比文案：非推荐项极低概率避免显示令人困惑的孤立 0%。"""
    if pct is None:
        return "--"
    value = float(pct)
    if value < 1.0:
        return "<1%"
    return f"{value:.{int(decimals)}f}%"


_GLOBAL_QSS = """
QMainWindow, QWidget#RootWidget {
    background-color: #0B0F17;
    color: #E2E8F0;
    font-family: "Microsoft YaHei UI", "PingFang SC", "SimHei", sans-serif;
    font-size: 13px;
}
QDialog {
    background-color: #0F172A;
    color: #E2E8F0;
    font-family: "Microsoft YaHei UI", "PingFang SC", "SimHei", sans-serif;
    font-size: 13px;
}
QLabel {
    background: transparent;
    color: #E2E8F0;
    border: none;
}
QPushButton {
    background-color: #111827;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover:enabled {
    border-color: #22D3EE;
    background-color: #1E293B;
}
QPushButton:pressed:enabled {
    background-color: #0F172A;
}
QPushButton:disabled {
    color: #475569;
    background-color: #0B0F17;
    border-color: #1E293B;
}
QComboBox, QSpinBox {
    background-color: #111827;
    color: #F1F5F9;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 24px;
}
QComboBox QAbstractItemView {
    background-color: #111827;
    color: #F1F5F9;
    selection-background-color: #2563EB;
}
QCheckBox {
    color: #E2E8F0;
    spacing: 8px;
}
QPlainTextEdit {
    background-color: #0B0F17;
    color: #E2E8F0;
    border: 1px solid #1E293B;
    border-radius: 8px;
    font-family: "Consolas", "Microsoft YaHei UI", monospace;
    font-size: 12px;
}
QTableWidget {
    background-color: #111827;
    color: #E2E8F0;
    gridline-color: #1E293B;
    border: 1px solid #1E293B;
    border-radius: 8px;
}
QHeaderView::section {
    background-color: #1E293B;
    color: #22D3EE;
    padding: 6px;
    border: 1px solid #1E293B;
    font-weight: bold;
}
QScrollArea {
    border: none;
    background: transparent;
}
QScrollBar:horizontal {
    background: #0B0F17;
    height: 8px;
    border: none;
}
QScrollBar::handle:horizontal {
    background: #334155;
    border-radius: 4px;
    min-width: 24px;
}
QScrollBar:vertical {
    background: #0B0F17;
    width: 8px;
    border: none;
}
QScrollBar::handle:vertical {
    background: #334155;
    border-radius: 4px;
    min-height: 24px;
}
"""


# ---------------------------------------------------------------------------
# 基础控件：流式布局 / 萝卜血条 / 亮白底扑克牌 / 按钮角标
# ---------------------------------------------------------------------------


class FlowLayout(QLayout):
    """自动换行流式布局（祝福标签、牌库弹窗列内平铺）。"""

    def __init__(
        self, parent: Optional[QWidget] = None, margin: int = 0, spacing: int = 6
    ) -> None:
        super().__init__(parent)
        self._item_list: List[QLayoutItem] = []
        self._spacing = spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def __del__(self) -> None:
        item = self.takeAt(0)
        while item is not None:
            item = self.takeAt(0)

    def addItem(self, item: QLayoutItem) -> None:
        self._item_list.append(item)

    def count(self) -> int:
        return len(self._item_list)

    def itemAt(self, index: int) -> Optional[QLayoutItem]:
        if 0 <= index < len(self._item_list):
            return self._item_list[index]
        return None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:
        if 0 <= index < len(self._item_list):
            return self._item_list.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._item_list:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(
            margins.left(), margins.top(), -margins.right(), -margins.bottom()
        )
        x = effective.x()
        y = effective.y()
        line_height = 0
        for item in self._item_list:
            sz = item.sizeHint()
            next_x = x + sz.width() + self._spacing
            if next_x - self._spacing > effective.right() and line_height > 0:
                x = effective.x()
                y = y + line_height + self._spacing
                next_x = x + sz.width() + self._spacing
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), sz))
            x = next_x
            line_height = max(line_height, sz.height())
        return y + line_height - rect.y() + margins.bottom()


def _clear_layout(layout: QLayout) -> None:
    while layout.count() > 0:
        item = layout.takeAt(0)
        if item is None:
            continue
        w = item.widget()
        if w is not None:
            w.setParent(None)
            w.deleteLater()
        sub = item.layout()
        if sub is not None:
            _clear_layout(sub)


class CarrotPipsWidget(QWidget):
    """橙色/灰色小萝卜块可视化血条（支持横向与官方对称竖向）。"""

    def __init__(
        self,
        count: int = 10,
        block_w: int = 12,
        block_h: int = 16,
        spacing: int = 3,
        orientation: str = "horizontal",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._count = max(1, int(count))
        self._value = self._count
        self._block_w = int(block_w)
        self._block_h = int(block_h)
        self._spacing = int(spacing)
        self.orientation = "vertical" if str(orientation).lower() == "vertical" else "horizontal"
        self._sync_size()

    def _sync_size(self) -> None:
        if self.orientation == "vertical":
            height = self._count * self._block_h + max(0, self._count - 1) * self._spacing
            self.setFixedSize(max(1, self._block_w), max(1, height))
        else:
            width = self._count * self._block_w + max(0, self._count - 1) * self._spacing
            self.setFixedSize(max(1, width), max(1, self._block_h))

    def set_value(self, value: int, max_value: Optional[int] = None) -> None:
        if max_value is not None and int(max_value) > 0:
            new_count = int(max_value)
            if new_count != self._count:
                self._count = new_count
                self._sync_size()
        self._value = max(0, min(self._count, int(value)))
        self.update()

    def value(self) -> int:
        return self._value

    def paintEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        for i in range(self._count):
            if i < self._value:
                color = QColor("#F97316")
            else:
                color = QColor("#334155")
            painter.setBrush(color)
            if self.orientation == "vertical":
                y = (self._count - 1 - i) * (self._block_h + self._spacing)
                painter.drawRoundedRect(
                    QRectF(0, y, self._block_w, self._block_h), 2.5, 2.5
                )
            else:
                x = i * (self._block_w + self._spacing)
                painter.drawRoundedRect(
                    QRectF(x, 0, self._block_w, self._block_h), 3.0, 3.0
                )
        painter.end()


class CardFaceWidget(QFrame):
    """高对比亮白底官方风格扑克牌（官图命中时直接贴官图）。"""

    def __init__(
        self,
        card: Card,
        width: int = 86,
        height: int = 122,
        asset_loader: Optional[CapturedAssetLoader] = None,
        parent: Optional[QWidget] = None,
        selected: bool = False,
    ) -> None:
        super().__init__(parent)
        self.card = card
        self._width = int(width)
        self._height = int(height)
        self._selected = bool(selected)
        self.setFixedSize(self._width, self._height)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setToolTip(_format_card_text(card))
        self._apply_frame_style()

        # 扑克牌面统一使用高对比矢量渲染（清晰大号点数 + 花色 + 附术渐变底色与角标），
        # 避免低清或异比例自动抓图切偏遮挡点数导致看不清是哪张牌。
        grid = QGridLayout(self)
        grid.setContentsMargins(6, 4, 6, 4)
        grid.setHorizontalSpacing(1)
        grid.setVerticalSpacing(0)
        color = _suit_color(card.suit)
        rank_px = max(12, int(self._height * 0.29))
        suit_big_px = max(12, int(self._height * 0.31))
        suit_small_px = max(9, int(self._height * 0.13))

        lbl_rank = QLabel(card.rank)
        lbl_rank.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        lbl_rank.setStyleSheet(
            f"color: {color}; font-size: {rank_px}px; font-weight: 900; "
            "background: transparent; border: none;"
        )

        if card.enchantment:
            ench_cn = _ENCHANT_CN.get(card.enchantment, str(card.enchantment))
            lbl_ench = QLabel(ench_cn)
            lbl_ench.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
            )
            ench_bg = {
                "gold": "#F59E0B",
                "kingdom": "#2563EB",
                "wild": "#9333EA",
                "rewind": "#475569",
            }.get(card.enchantment, "#334155")
            lbl_ench.setStyleSheet(
                f"background-color: {ench_bg}; color: #F8FAFC; border-radius: 4px; "
                "padding: 1px 3px; font-size: 9px; font-weight: bold; border: none;"
            )
            grid.addWidget(
                lbl_ench,
                0,
                1,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
            )

        lbl_small = QLabel(card.suit.symbol)
        lbl_small.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom
        )
        lbl_small.setStyleSheet(
            f"color: {color}; font-size: {suit_small_px}px; font-weight: bold; "
            "background: transparent; border: none;"
        )

        lbl_big = QLabel(card.suit.symbol)
        lbl_big.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom
        )
        lbl_big.setStyleSheet(
            f"color: {color}; font-size: {suit_big_px}px; font-weight: bold; "
            "background: transparent; border: none;"
        )

        grid.addWidget(
            lbl_rank, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        grid.addWidget(
            lbl_small, 1, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom
        )
        grid.addWidget(
            lbl_big, 1, 1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom
        )
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

    def _apply_frame_style(self) -> None:
        bg, border = _card_bg_and_border(self.card.enchantment, self._selected)
        radius = max(6, self._width // 14)
        border_w = 3 if self._selected else 2
        self.setStyleSheet(
            f"CardFaceWidget {{ background: {bg}; border: {border_w}px solid {border}; "
            f"border-radius: {radius}px; }}"
        )

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        self._apply_frame_style()


class CardChoiceButton(QPushButton):
    """可点击的大号高清白底牌面按钮（开卡包/入伍/变化卡目标通用）。"""

    def __init__(
        self,
        card: Card,
        width: int = 124,
        height: int = 176,
        asset_loader: Optional[CapturedAssetLoader] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.card = card
        self.setFixedSize(width, height)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet(
            "QPushButton { background: transparent; border: none; padding: 0px; } "
            "QPushButton:disabled { background: transparent; border: none; }"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.card_face = CardFaceWidget(
            card, width, height, asset_loader=asset_loader, parent=self
        )
        lay.addWidget(self.card_face)
        self.setToolTip(_format_card_text(card))
        self.setProperty("coachRec", False)

    def set_selected(self, selected: bool) -> None:
        self.card_face.set_selected(selected)


class ActionButton(QPushButton):
    """按钮右上角可叠加教练推荐角标的 QPushButton。"""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self._badge_label = QLabel(self)
        self._badge_label.setObjectName("CoachBadge")
        self._badge_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._badge_label.setStyleSheet(
            "background-color: #FACC15; color: #111827; border-radius: 6px; "
            "padding: 1px 5px; font-size: 10px; font-weight: bold; border: none;"
        )
        self._badge_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
        )
        self._badge_label.hide()
        self.setProperty("coachRec", False)

    @property
    def coach_badge(self) -> QLabel:
        return self._badge_label

    def set_coach_badge(self, text: str, visible: bool = True) -> None:
        self._badge_label.setText(str(text))
        self._badge_label.setVisible(bool(visible and text))
        self._reposition_badge()

    def _reposition_badge(self) -> None:
        if not self._badge_label.text():
            return
        fm = self._badge_label.fontMetrics()
        w = fm.horizontalAdvance(self._badge_label.text()) + 12
        h = max(16, fm.height() + 4)
        x = max(2, self.width() - w - 4)
        y = 3
        self._badge_label.setGeometry(x, y, w, h)
        self._badge_label.raise_()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._reposition_badge()


# ---------------------------------------------------------------------------
# 牌桌：对手席位卡 / 中央圆盘
# ---------------------------------------------------------------------------


class OpponentSeatWidget(QFrame):
    """四方牌桌对手席位卡（P1 左 / P2 上 / P3 右）：竖向官方血条 + 4 圆角祝福格 + 教练牌型简标。"""

    def __init__(self, seat: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.seat = int(seat)
        self.setObjectName(f"OpponentSeat{self.seat}")
        self.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred
        )
        self._ov: Any = None

        # 顶层外壳：P2 祝福放右侧整体居中；P1/P3 祝福放下方
        outer: Any
        if self.seat == 2:
            outer = QHBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            outer.setSpacing(8)
        else:
            outer = QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            outer.setSpacing(5)

        self.card_frame = QFrame()
        self.card_frame.setObjectName(f"OpponentCard{self.seat}")
        self.card_frame.setMinimumWidth(248)
        self.card_frame.setMaximumWidth(296)
        card_hbox = QHBoxLayout(self.card_frame)
        card_hbox.setContentsMargins(8, 7, 8, 7)
        card_hbox.setSpacing(8)

        # 官方对称竖向血条（P1/P2 放左侧，P3 放右侧）
        hp_col = QVBoxLayout()
        hp_col.setContentsMargins(0, 0, 0, 0)
        hp_col.setSpacing(3)
        hp_col.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hp_pips = CarrotPipsWidget(
            count=10, block_w=10, block_h=7, spacing=2, orientation="vertical"
        )
        self.lbl_hp = QLabel("10")
        self.lbl_hp.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_hp.setStyleSheet(
            "color: #FDBA74; font-size: 10px; font-weight: bold; border: none;"
        )
        hp_col.addWidget(self.hp_pips, alignment=Qt.AlignmentFlag.AlignHCenter)
        hp_col.addWidget(self.lbl_hp, alignment=Qt.AlignmentFlag.AlignHCenter)

        lay = QVBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self.lbl_name = QLabel(f"P{self.seat}")
        self.lbl_name.setStyleSheet(
            "color: #F8FAFC; font-size: 15px; font-weight: bold; border: none;"
        )
        self.lbl_diff_badge = QLabel("👑 神")
        self.lbl_diff_badge.setStyleSheet(
            "background-color: #111827; color: #FACC15; border: 1px solid #FACC15; "
            "border-radius: 5px; padding: 1px 5px; font-size: 10px; font-weight: bold;"
        )
        self.lbl_start = QLabel("⚑起始")
        self.lbl_start.setStyleSheet(
            "background-color: #F59E0B; color: #111827; border-radius: 4px; "
            "padding: 1px 5px; font-size: 10px; font-weight: bold; border: none;"
        )
        self.lbl_start.hide()
        self.lbl_status = QLabel("⏳ 思考中")
        self.lbl_status.setStyleSheet(
            "background-color: #334155; color: #CBD5E1; border-radius: 9px; "
            "padding: 2px 8px; font-size: 11px; font-weight: bold; border: none;"
        )
        top_row.addWidget(self.lbl_name)
        top_row.addWidget(self.lbl_diff_badge)
        top_row.addWidget(self.lbl_start)
        top_row.addStretch(1)
        top_row.addWidget(self.lbl_status)
        lay.addLayout(top_row)

        score_row = QHBoxLayout()
        score_row.setSpacing(8)
        self.lbl_score = QLabel("? / 21")
        self.lbl_score.setStyleSheet(
            "color: #F8FAFC; font-size: 25px; font-weight: 900; border: none;"
        )
        self.lbl_extra = QLabel("+0")
        self.lbl_extra.setStyleSheet(
            "background-color: #0E2233; color: #22D3EE; border: 1px solid #22D3EE; "
            "border-radius: 6px; padding: 2px 6px; font-size: 11px; font-weight: bold;"
        )
        self.lbl_extra.hide()
        score_row.addWidget(self.lbl_score)
        score_row.addWidget(self.lbl_extra)
        score_row.addStretch(1)
        lay.addLayout(score_row)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(5)
        self.lbl_gold = QLabel("🪙0")
        self.lbl_bless = QLabel("✨0")
        self.lbl_hand = QLabel("🃏0")
        for lbl in (self.lbl_gold, self.lbl_bless, self.lbl_hand):
            lbl.setStyleSheet(
                "color: #CBD5E1; font-size: 11px; font-weight: bold; border: none;"
            )
        self.skin_chip = QLabel("下张:普通背")
        self.skin_chip.setMinimumWidth(72)
        self.skin_chip.setFixedHeight(22)
        self.skin_chip.setSizePolicy(
            QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed
        )
        self.skin_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.skin_chip.setStyleSheet(
            "background-color: #2563EB; color: #FFFFFF; border-radius: 5px; "
            "min-width: 72px; height: 22px; padding: 0 6px; "
            "font-size: 10px; font-weight: bold; border: 1px solid #93C5FD;"
        )
        self.btn_inspect = QPushButton("🔍 查牌")
        self.btn_inspect.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_inspect.setStyleSheet(
            "QPushButton { background-color: #111827; color: #93C5FD; "
            "border: 1px solid #1E3A5F; border-radius: 5px; padding: 2px 6px; "
            "font-size: 10px; font-weight: bold; } "
            "QPushButton:hover:enabled { border-color: #22D3EE; color: #22D3EE; }"
        )
        bottom_row.addWidget(self.lbl_gold)
        bottom_row.addWidget(self.lbl_bless)
        bottom_row.addWidget(self.lbl_hand)
        bottom_row.addStretch(1)
        bottom_row.addWidget(self.skin_chip)
        bottom_row.addWidget(self.btn_inspect)
        lay.addLayout(bottom_row)

        # 开启教练模式后在席位直接简略标注该家牌型/流派/明牌（省去频繁点查牌）
        self.lbl_coach_brief = QLabel("")
        self.lbl_coach_brief.setWordWrap(True)
        self.lbl_coach_brief.setStyleSheet(
            "background-color: #0B1526; color: #7DD3FC; border: 1px solid #1E3A5F; "
            "border-radius: 6px; padding: 2px 6px; font-size: 10px; font-weight: 600;"
        )
        self.lbl_coach_brief.hide()
        lay.addWidget(self.lbl_coach_brief)

        self.lbl_god = QLabel("")
        self.lbl_god.setWordWrap(True)
        self.lbl_god.setStyleSheet(
            "color: #FDE047; font-size: 10px; border: none;"
        )
        self.lbl_god.hide()
        lay.addWidget(self.lbl_god)

        if self.seat == 3:
            card_hbox.addLayout(lay, 1)
            card_hbox.addLayout(hp_col)
        else:
            card_hbox.addLayout(hp_col)
            card_hbox.addLayout(lay, 1)

        # 电脑 4 个常规祝福圆角小框（悬停直接看完整官方词条；多余额外祝福附金色胶囊）
        self.blessings_box = QWidget()
        b_grid = QGridLayout(self.blessings_box)
        b_grid.setContentsMargins(0, 0, 0, 0)
        b_grid.setHorizontalSpacing(4)
        b_grid.setVerticalSpacing(4)
        self.blessing_chips: List[QLabel] = []
        for idx in range(4):
            chip = QLabel("—")
            chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
            chip.setFixedHeight(22)
            chip.setMinimumWidth(68 if self.seat == 2 else 60)
            chip.setStyleSheet(
                "background-color: #0D1320; color: #475569; border: 1px dashed #334155; "
                "border-radius: 7px; padding: 1px 5px; font-size: 10px; font-weight: bold;"
            )
            self.blessing_chips.append(chip)
            if self.seat == 2:
                b_grid.addWidget(chip, idx // 2, idx % 2)
            else:
                b_grid.addWidget(chip, 0, idx)
        self.lbl_extra_bless_chip = QLabel("")
        self.lbl_extra_bless_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_extra_bless_chip.setFixedHeight(20)
        self.lbl_extra_bless_chip.setStyleSheet(
            "background-color: #1F1300; color: #FACC15; border: 1px solid #F59E0B; "
            "border-radius: 7px; padding: 1px 6px; font-size: 10px; font-weight: bold;"
        )
        self.lbl_extra_bless_chip.hide()
        if self.seat == 2:
            b_grid.addWidget(self.lbl_extra_bless_chip, 2, 0, 1, 2)
        else:
            b_grid.addWidget(self.lbl_extra_bless_chip, 1, 0, 1, 4)

        outer.addWidget(self.card_frame)
        outer.addWidget(
            self.blessings_box,
            alignment=(
                Qt.AlignmentFlag.AlignVCenter
                if self.seat == 2
                else Qt.AlignmentFlag.AlignHCenter
            ),
        )
        self.setStyleSheet("OpponentSeatWidget { background: transparent; border: none; }")

    @staticmethod
    def _infer_brief_archetype(bids: List[str], db: BlessingDB) -> str:
        if not bids:
            return "未定型"
        counts: Counter = Counter()
        for bid in bids:
            info = db.by_id.get(bid, {})
            for a in info.get("archetypes", []):
                if a and a != "general":
                    counts[a] += 1
        if not counts:
            return "通用"
        top_arch = counts.most_common(1)[0][0]
        arch_info = db.archetypes.get(top_arch, {})
        return str(arch_info.get("short_label", top_arch))

    def update_view(
        self,
        obs: Any,
        env: Optional[WitchcraftBrawlEnv],
        db: BlessingDB,
        god_view: bool = False,
        coach_enabled: bool = False,
        persona_label: str = "",
        persona_key: str = "god",
    ) -> None:
        ov = next((o for o in obs.opponents if o.seat == self.seat), None)
        self._ov = ov
        p_live = env.state.players[self.seat] if env is not None else None
        phase = env.state.phase if env is not None else "TABLE"

        if god_view and p_live is not None:
            alive = bool(p_live.alive)
            hp, hp_max = int(p_live.hp_carrot), int(p_live.hp_max)
            gold = int(p_live.gold)
            score_val: Optional[int] = (
                p_live.current_raw_score()
                if phase == "TABLE"
                else int(p_live.round_settled_score)
            )
            limit_val = (
                int(p_live.round_limit)
                if phase == "TABLE"
                else int(p_live.base_point_limit)
            )
            extra_val = (
                int(p_live.round_extra_points)
                if phase == "TABLE"
                else int(p_live.perm_extra_points)
            )
            dec_done = bool(p_live.decision_done)
            busted = bool(p_live.is_busted)
            hand_count = len(p_live.hand)
            bids = list(p_live.blessing_ids)
            top_ench = (
                p_live.remaining_deck[0].enchantment
                if (phase == "TABLE" and p_live.remaining_deck)
                else None
            )
            has_deck = bool(p_live.remaining_deck)
            pub_hand = list(p_live.hand)
            pub_rem = list(p_live.remaining_deck)
        elif ov is not None:
            alive = bool(ov.alive)
            hp, hp_max = int(ov.hp_carrot), int(ov.hp_max)
            gold = int(ov.gold)
            score_val = ov.visible_score
            limit_val = int(ov.point_limit)
            extra_val = int(ov.extra_points)
            dec_done = bool(ov.decision_done)
            busted = bool(ov.is_busted)
            hand_count = int(ov.hand_count)
            bids = list(ov.blessing_ids)
            top_ench = ov.next_card_enchantment
            has_deck = (ov.deck_total - ov.hand_count) > 0 if phase == "TABLE" else ov.deck_total > 0
            pub_hand = list(getattr(ov, "hand", None) or [])
            pub_rem = list(getattr(ov, "remaining_deck", None) or [])
        else:
            alive, hp, hp_max, gold = False, 0, 10, 0
            score_val, limit_val, extra_val = None, 21, 0
            dec_done, busted, hand_count, bids, top_ench, has_deck = (
                False,
                False,
                0,
                [],
                None,
                False,
            )
            pub_hand, pub_rem = [], []

        self.lbl_name.setText(f"P{self.seat}")
        badge_txt = str(persona_label or difficulty_short_badge(persona_key))
        badge_col = difficulty_badge_color(persona_key)
        self.lbl_diff_badge.setText(badge_txt)
        self.lbl_diff_badge.setStyleSheet(
            f"background-color: #111827; color: {badge_col}; border: 1px solid {badge_col}; "
            "border-radius: 5px; padding: 1px 5px; font-size: 10px; font-weight: bold;"
        )
        self.lbl_start.setVisible(
            env is not None and env.state.start_player_seat == self.seat and alive
        )

        if not alive:
            status_txt, bg, fg = "☠ 已淘汰", "#7F1D1D", "#FECACA"
        elif busted:
            status_txt, bg, fg = "💥 爆牌", "#BE123C", "#FFFFFF"
        elif dec_done:
            status_txt, bg, fg = "✓ 已停牌", "#2563EB", "#FFFFFF"
        else:
            status_txt, bg, fg = "⏳ 思考中", "#334155", "#CBD5E1"
        self.lbl_status.setText(status_txt)
        self.lbl_status.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border-radius: 9px; "
            "padding: 2px 8px; font-size: 11px; font-weight: bold; border: none;"
        )

        self.hp_pips.set_value(hp, hp_max)
        self.lbl_hp.setText(f"🥕{hp}")
        self.lbl_hp.setToolTip(f"萝卜点：{hp}/{hp_max}")

        score_str = "?" if score_val is None else str(score_val)
        self.lbl_score.setText(f"{score_str} / {limit_val}")
        if extra_val > 0:
            self.lbl_extra.setText(f"+{extra_val}")
            self.lbl_extra.show()
        else:
            self.lbl_extra.hide()

        self.lbl_gold.setText(f"🪙{gold}")
        self.lbl_bless.setText(f"✨{len(bids)}")
        self.lbl_hand.setText(f"🃏{hand_count}")

        skin_tip = (
            "对手牌库顶下一张待抽牌的卡背皮肤（与官方规则一致公开可见；"
            "点右侧「🔍 查牌」对照对手剩余牌库即可反推下一张点数！）"
        )
        if not has_deck:
            self.skin_chip.setText("牌库空")
            self.skin_chip.setStyleSheet(
                "background-color: #1F2937; color: #64748B; border-radius: 5px; "
                "min-width: 72px; height: 22px; padding: 0 6px; "
                "font-size: 10px; font-weight: bold; border: 1px solid #334155;"
            )
            self.skin_chip.setToolTip(skin_tip)
        elif top_ench and top_ench in _ENCHANT_COLORS:
            self.skin_chip.setText(
                f"下张:{_ENCHANT_CN.get(top_ench, top_ench)}背"
            )
            self.skin_chip.setStyleSheet(
                f"background-color: {_ENCHANT_COLORS[top_ench]}; color: #0B0F17; "
                "border-radius: 5px; min-width: 72px; height: 22px; "
                "padding: 0 6px; font-size: 10px; font-weight: bold; "
                f"border: 1px solid {_ENCHANT_COLORS[top_ench]};"
            )
            self.skin_chip.setToolTip(skin_tip)
        else:
            self.skin_chip.setText("下张:普通背")
            self.skin_chip.setStyleSheet(
                "background-color: #2563EB; color: #FFFFFF; border-radius: 5px; "
                "min-width: 72px; height: 22px; padding: 0 6px; "
                "font-size: 10px; font-weight: bold; border: 1px solid #93C5FD;"
            )
            self.skin_chip.setToolTip(skin_tip)

        # 更新 4 个圆角祝福小框 + 额外祝福胶囊
        reg_bids = [
            b for b in bids if db.by_id.get(b, {}).get("occupies_slot", True)
        ]
        ext_bids = [
            b for b in bids if not db.by_id.get(b, {}).get("occupies_slot", True)
        ]
        for idx, chip in enumerate(self.blessing_chips):
            if idx < len(reg_bids):
                bid = reg_bids[idx]
                info = db.by_id.get(bid, {})
                name = str(info.get("name", bid))
                desc = str(info.get("description", ""))
                chip.setText(name)
                chip.setToolTip(f"【{name}】\n{desc}" if desc else f"【{name}】")
                chip.setStyleSheet(
                    "background-color: #0E2233; color: #67E8F9; "
                    "border: 1px solid #22D3EE; border-radius: 7px; "
                    "padding: 1px 5px; font-size: 10px; font-weight: bold;"
                )
            else:
                chip.setText("—")
                chip.setToolTip("空常规祝福槽")
                chip.setStyleSheet(
                    "background-color: #0D1320; color: #475569; "
                    "border: 1px dashed #334155; border-radius: 7px; "
                    "padding: 1px 5px; font-size: 10px; font-weight: bold;"
                )
        if ext_bids:
            ext_names = [str(db.by_id.get(b, {}).get("name", b)) for b in ext_bids]
            ext_tips = [
                f"【{db.by_id.get(b, {}).get('name', b)}】{db.by_id.get(b, {}).get('description', '')}"
                for b in ext_bids
            ]
            self.lbl_extra_bless_chip.setText("额外：" + "·".join(ext_names))
            self.lbl_extra_bless_chip.setToolTip("\n".join(ext_tips))
            self.lbl_extra_bless_chip.show()
        else:
            self.lbl_extra_bless_chip.hide()

        # 开启教练模式后，在席位上直接简略标注对手牌型/明牌/牌堆顶锁定
        if coach_enabled and alive:
            arch = self._infer_brief_archetype(bids, db)
            hand_str = (
                " ".join(_format_card_plain(c) for c in pub_hand[:5])
                + (f"…({len(pub_hand)}张)" if len(pub_hand) > 5 else "")
                if pub_hand
                else f"明牌{hand_count}张"
            )
            lock_hint = ""
            if has_deck and pub_rem:
                if top_ench and top_ench in _ENCHANT_CN:
                    cands = [c for c in pub_rem if c.enchantment == top_ench]
                else:
                    cands = [c for c in pub_rem if not c.enchantment or c.enchantment not in _ENCHANT_CN]
                if len(cands) == 1:
                    lock_hint = f" · 🎯必抽{_format_card_plain(cands[0])}"
            self.lbl_coach_brief.setText(f"🧠 {arch} ｜ {hand_str} · 剩{len(pub_rem)}张{lock_hint}")
            self.lbl_coach_brief.show()
        else:
            self.lbl_coach_brief.hide()

        if god_view and p_live is not None:
            hand_txt = (
                " ".join(_format_card_text(c) for c in p_live.hand) or "无"
            )
            self.lbl_god.setText(
                f"🔮 上帝视角手牌({len(p_live.hand)}): {hand_txt}"
            )
            self.lbl_god.show()
        else:
            self.lbl_god.hide()

        if alive:
            self.card_frame.setStyleSheet(
                f"QFrame#OpponentCard{self.seat} {{ background-color: #111827; "
                "border: 1px solid #1E3A5F; border-radius: 12px; }"
            )
        else:
            self.card_frame.setStyleSheet(
                f"QFrame#OpponentCard{self.seat} {{ background-color: #140F14; "
                "border: 1px solid #3F1D1D; border-radius: 12px; }"
            )


class CenterDiscWidget(QFrame):
    """中央赛博盘面：纯粹聚焦己方实时点数 / 上限（不重复堆砌祝福/软A/轮到你了/结算横幅）。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("CenterDisc")
        self.setMinimumSize(340, 168)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setStyleSheet(
            "QFrame#CenterDisc { background-color: #111827; "
            "border: 2px solid #22D3EE; border-radius: 22px; }"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 10, 18, 10)
        lay.setSpacing(6)
        lay.addStretch(1)

        self.lbl_name = QLabel("P0 (你)")
        self.lbl_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_name.setStyleSheet(
            "color: #22D3EE; font-size: 13px; font-weight: bold; border: none;"
        )
        lay.addWidget(self.lbl_name)

        score_row = QHBoxLayout()
        score_row.setSpacing(10)
        score_row.addStretch(1)
        self.lbl_score_big = QLabel("0 / 21")
        self.lbl_score_big.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_score_big.setStyleSheet(
            "color: #F8FAFC; font-size: 48px; font-weight: 900; border: none;"
        )
        self.lbl_extra = QLabel("+0 额外点数")
        self.lbl_extra.setStyleSheet(
            "background-color: #0E2233; color: #22D3EE; border: 1px solid #22D3EE; "
            "border-radius: 8px; padding: 3px 9px; font-size: 13px; font-weight: bold;"
        )
        self.lbl_extra.hide()
        score_row.addWidget(self.lbl_score_big)
        score_row.addWidget(self.lbl_extra)
        score_row.addStretch(1)
        lay.addLayout(score_row)

        # 仅在爆牌/停牌/待抉择等真实状态变化时显示；常规出牌不显示无意义的「轮到你了」
        self.lbl_turn_hint = QLabel("")
        self.lbl_turn_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_turn_hint.setStyleSheet(
            "color: #BAE6FD; font-size: 12px; font-weight: bold; border: none;"
        )
        self.lbl_turn_hint.hide()
        lay.addWidget(self.lbl_turn_hint)
        lay.addStretch(1)

        # 兼容属性占位（已迁至底部/左上角）
        self.lbl_soft_ace: Optional[QLabel] = None
        self.lbl_tags: Optional[QLabel] = None
        self.banner_settlement: Optional[QLabel] = None

    def update_view(
        self,
        obs: Any,
        env: WitchcraftBrawlEnv,
        db: BlessingDB,
        is_p0_turn: bool,
    ) -> None:
        self.lbl_score_big.setText(f"{obs.current_score} / {obs.round_limit}")
        self.lbl_score_big.setStyleSheet(
            f"color: {'#F87171' if obs.is_busted else '#F8FAFC'}; "
            "font-size: 48px; font-weight: 900; border: none;"
        )
        if obs.round_extra_points > 0:
            self.lbl_extra.setText(f"+{obs.round_extra_points} 额外点数")
            self.lbl_extra.show()
        else:
            self.lbl_extra.hide()

        pending = env.state.players[0].pending_choice
        if pending is not None:
            hint = f"请处理：{pending.kind}"
        elif obs.is_busted:
            hint = "💥 已爆牌（本轮结算 0 分）"
        elif obs.decision_done:
            hint = "✓ 已停牌，等待同桌结算…"
        else:
            hint = ""
        self.lbl_turn_hint.setText(hint)
        self.lbl_turn_hint.setVisible(bool(hint))

    def set_settlement_banner(self, text: str) -> None:
        pass

    def hide_settlement_banner(self) -> None:
        pass


class RoundSettlementCard(QFrame):
    """牌桌左上角上一轮结算卡：每人一行，新轮次展开、首次抽牌后自动收缩，随时手点展开。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("RoundSettlementCard")
        self.setFixedWidth(272)
        self.setStyleSheet(
            "QFrame#RoundSettlementCard { background-color: #0D1320; "
            "border: 1px solid #334155; border-radius: 10px; }"
        )
        self._expanded = True
        self._has_data = False
        self._rows: List[str] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(9, 6, 9, 6)
        lay.setSpacing(4)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(6)
        self.lbl_title = QLabel("📊 上轮结算")
        self.lbl_title.setStyleSheet(
            "color: #FACC15; font-size: 11px; font-weight: 900; border: none;"
        )
        self.btn_toggle_settlement = QPushButton("▴ 收起")
        self.btn_toggle_settlement.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_settlement.setFixedHeight(20)
        self.btn_toggle_settlement.setStyleSheet(
            "QPushButton { background-color: #111827; color: #94A3B8; "
            "border: 1px solid #334155; border-radius: 5px; padding: 0 7px; "
            "font-size: 10px; font-weight: bold; } "
            "QPushButton:hover { border-color: #FACC15; color: #FACC15; }"
        )
        self.btn_toggle_settlement.clicked.connect(self.toggle_expanded)
        head.addWidget(self.lbl_title, 1)
        head.addWidget(self.btn_toggle_settlement)
        lay.addLayout(head)

        self.lbl_compact = QLabel("")
        self.lbl_compact.setStyleSheet(
            "color: #CBD5E1; font-size: 10px; font-weight: 600; border: none;"
        )
        self.lbl_compact.hide()
        lay.addWidget(self.lbl_compact)

        self.lbl_rows = QLabel("")
        self.lbl_rows.setStyleSheet(
            "color: #E2E8F0; font-size: 11px; font-family: 'Consolas', 'Microsoft YaHei UI'; "
            "font-weight: 600; border: none;"
        )
        lay.addWidget(self.lbl_rows)
        self.hide()

    def clear_summary(self) -> None:
        self._has_data = False
        self._rows = []
        self.lbl_title.setText("📊 上轮结算")
        self.lbl_compact.setText("")
        self.lbl_rows.setText("")
        self.hide()

    def set_summary(self, summary: Dict[str, Any], auto_expand: bool = True) -> None:
        r = summary.get("round_num", "?")
        penalty = summary.get("penalty", 0)
        scores = summary.get("scores", {}) or {}
        busted = summary.get("busted", {}) or {}
        damages = summary.get("damages", {}) or {}
        gold_gains = summary.get("gold_gains", {}) or {}
        eliminated = set(summary.get("eliminated", []) or [])

        # 按有效得分从高到低排序（未爆牌在前）
        def _sort_key(seat: Any) -> Tuple[int, int, int]:
            is_b = 1 if busted.get(seat) else 0
            sc = int(scores.get(seat, 0))
            return (is_b, -sc, int(seat))

        ordered = sorted(scores.keys(), key=_sort_key)
        top_valid = max(
            (int(scores.get(s, 0)) for s in ordered if not busted.get(s)),
            default=None,
        )
        rows: List[str] = []
        winner_short = ""
        for seat in ordered:
            is_b = bool(busted.get(seat))
            sc = int(scores.get(seat, 0))
            dmg = int(damages.get(seat, 0))
            gain = int(gold_gains.get(seat, 0))
            is_win = (not is_b) and (top_valid is not None) and (sc == top_valid)
            icon = "💥" if is_b else ("👑" if is_win else "  ")
            name = "P0(你)" if int(seat) == 0 else f"P{int(seat)}   "
            sc_txt = "爆牌  " if is_b else f"{sc:3d}点"
            hp_txt = f"-{dmg}血" if dmg > 0 else " 0血"
            elim_txt = " ☠" if seat in eliminated else ""
            rows.append(f"{icon} {name}  {sc_txt}  {hp_txt}  +{gain}金{elim_txt}")
            if is_win and not winner_short:
                wn = "P0(你)" if int(seat) == 0 else f"P{int(seat)}"
                winner_short = f"👑{wn} {sc}点 +{gain}金"

        self._rows = rows
        self._has_data = True
        self.lbl_title.setText(f"📊 R{r} 结算（扣血×{penalty}）")
        self.lbl_compact.setText(winner_short or (rows[0].strip() if rows else ""))
        self.lbl_rows.setText("\n".join(rows))
        self.show()
        self.set_expanded(auto_expand)

    def row_lines(self) -> List[str]:
        return list(self._rows)

    def is_expanded(self) -> bool:
        return bool(self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        if not self._has_data:
            self.hide()
            return
        self.lbl_rows.setVisible(self._expanded)
        self.lbl_compact.setVisible(not self._expanded)
        self.btn_toggle_settlement.setText("▴ 收起" if self._expanded else "▾ 展开")

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)


# ---------------------------------------------------------------------------
# 商店：5 槽商品卡 / 侧栏玩家行 / 花色选择卡
# ---------------------------------------------------------------------------


class PriceButton(QPushButton):
    """卡片底部金块价格购买按钮，支持原价删除线。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(42)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 0, 8, 0)
        lay.setSpacing(6)
        lay.addStretch(1)
        self.lbl_price = QLabel("🪙 -")
        self.lbl_price.setStyleSheet(
            "color: #111827; font-size: 16px; font-weight: 900; border: none; "
            "background: transparent;"
        )
        self.lbl_orig = QLabel("")
        self.lbl_orig.setStyleSheet(
            "color: #475569; font-size: 12px; font-weight: bold; border: none; "
            "background: transparent;"
        )
        orig_font = self.lbl_orig.font()
        orig_font.setStrikeOut(True)
        self.lbl_orig.setFont(orig_font)
        self.lbl_orig.hide()
        lay.addWidget(self.lbl_price)
        lay.addWidget(self.lbl_orig)
        lay.addStretch(1)
        for child in (self.lbl_price, self.lbl_orig):
            child.setAttribute(
                Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
            )

    def set_price(self, price: Optional[int], discount_pct: int = 0) -> None:
        p = int(price) if price is not None else 0
        self.lbl_price.setText(f"🪙 {p}")
        if discount_pct and discount_pct > 0 and p > 0:
            orig = int(round(p / (1.0 - discount_pct / 100.0)))
            if orig > p:
                self.lbl_orig.setText(str(orig))
                self.lbl_orig.show()
                return
        self.lbl_orig.hide()

    def set_empty(self, text: str = "已售空") -> None:
        self.lbl_price.setText(str(text))
        self.lbl_orig.hide()

    def set_state_style(self, enabled: bool) -> None:
        if enabled:
            self.setStyleSheet(
                "QPushButton { background-color: #FACC15; border: 1px solid #FDE047; "
                "border-radius: 8px; } "
                "QPushButton:hover:enabled { background-color: #FDE047; }"
            )
            self.lbl_price.setStyleSheet(
                "color: #111827; font-size: 16px; font-weight: 900; border: none; "
                "background: transparent;"
            )
            self.lbl_orig.setStyleSheet(
                "color: #475569; font-size: 12px; font-weight: bold; border: none; "
                "background: transparent;"
            )
        else:
            self.setStyleSheet(
                "QPushButton { background-color: #334155; border: 1px solid #475569; "
                "border-radius: 8px; }"
            )
            self.lbl_price.setStyleSheet(
                "color: #94A3B8; font-size: 15px; font-weight: bold; border: none; "
                "background: transparent;"
            )
            self.lbl_orig.setStyleSheet(
                "color: #64748B; font-size: 12px; font-weight: bold; border: none; "
                "background: transparent;"
            )


class ShopCardWidget(QFrame):
    """1:1 官方风格竖版商店商品卡（上插画+色带、下浅灰白正文、底部金块购买条）。"""

    def __init__(self, slot_idx: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.slot_idx = int(slot_idx)
        self.item: Optional[ShopItem] = None
        self.setObjectName(f"ShopCard{self.slot_idx}")
        self.setMinimumSize(176, 360)
        self.setMaximumHeight(540)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setStyleSheet(
            "ShopCardWidget { background-color: #111827; "
            "border: 1px solid #2E3B4E; border-radius: 14px; }"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(4)
        self.btn_lock = QPushButton("🔒 锁定")
        self.btn_lock.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_lock.setFixedHeight(26)
        self.btn_lock.setStyleSheet(
            "QPushButton { background-color: #111827; color: #E2E8F0; "
            "border: 1px solid #334155; border-radius: 6px; padding: 2px 7px; "
            "font-size: 11px; font-weight: bold; } "
            "QPushButton:hover:enabled { border-color: #FACC15; color: #FACC15; }"
        )
        self.lbl_coach = QLabel("")
        self.lbl_coach.hide()
        self.lbl_discount = QLabel("-50%")
        self.lbl_discount.setStyleSheet(
            "background-color: #FACC15; color: #111827; border-radius: 5px; "
            "padding: 2px 6px; font-size: 11px; font-weight: bold; border: none;"
        )
        self.lbl_discount.hide()
        top_row.addWidget(self.btn_lock)
        top_row.addStretch(1)
        top_row.addWidget(self.lbl_coach)
        top_row.addWidget(self.lbl_discount)
        lay.addLayout(top_row)

        self.art_frame = QFrame()
        self.art_frame.setFixedHeight(125)
        self.art_frame.setStyleSheet(
            "QFrame { background-color: #1F2937; border: 1px solid #334155; "
            "border-radius: 8px; }"
        )
        art_lay = QVBoxLayout(self.art_frame)
        art_lay.setContentsMargins(0, 0, 0, 0)
        art_lay.setSpacing(0)
        self.lbl_art = QLabel("✦")
        self.lbl_art.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_art.setStyleSheet(
            "color: #F8FAFC; font-size: 46px; font-weight: 900; "
            "background: transparent; border: none;"
        )
        self.band = QFrame()
        self.band.setFixedHeight(6)
        self.band.setStyleSheet(
            "background-color: #9333EA; border: none; "
            "border-bottom-left-radius: 8px; border-bottom-right-radius: 8px;"
        )
        art_lay.addWidget(self.lbl_art, 1)
        art_lay.addWidget(self.band)
        lay.addWidget(self.art_frame)

        self.body_frame = QFrame()
        self.body_frame.setStyleSheet(
            "QFrame { background-color: #D6DCE5; border-radius: 8px; border: none; }"
        )
        body_lay = QVBoxLayout(self.body_frame)
        body_lay.setContentsMargins(9, 7, 9, 7)
        body_lay.setSpacing(4)
        header_row = QHBoxLayout()
        self.lbl_category = QLabel("常规祝福")
        self.lbl_category.setStyleSheet(
            "background-color: #DBEAFE; color: #1E3A8A; border-radius: 5px; "
            "padding: 1px 6px; font-size: 10px; font-weight: bold; border: none;"
        )
        self.lbl_slot = QLabel(f"槽 {self.slot_idx + 1}")
        self.lbl_slot.setStyleSheet(
            "background: transparent; color: #475569; font-size: 10px; "
            "font-weight: bold; border: none;"
        )
        header_row.addWidget(self.lbl_category)
        header_row.addStretch(1)
        header_row.addWidget(self.lbl_slot)
        body_lay.addLayout(header_row)
        self.lbl_title = QLabel("空槽位")
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setStyleSheet(
            "background: transparent; color: #111827; font-size: 15px; "
            "font-weight: 900; border: none;"
        )
        body_lay.addWidget(self.lbl_title)
        self.lbl_desc = QLabel("")
        self.lbl_desc.setWordWrap(True)
        self.lbl_desc.setMinimumHeight(70)
        self.lbl_desc.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.lbl_desc.setStyleSheet(
            "background: transparent; color: #334155; font-size: 12px; "
            "font-weight: 500; border: none;"
        )
        body_lay.addWidget(self.lbl_desc, 1)
        lay.addWidget(self.body_frame, 1)

        self.btn_buy = PriceButton()
        self.btn_buy.set_state_style(False)
        lay.addWidget(self.btn_buy)

    def _set_lock_style(self, locked: bool, enabled: bool) -> None:
        if not enabled:
            self.btn_lock.setStyleSheet(
                "QPushButton { background-color: #0B0F17; color: #475569; "
                "border: 1px solid #1E293B; border-radius: 6px; padding: 2px 7px; "
                "font-size: 11px; font-weight: bold; }"
            )
        elif locked:
            self.btn_lock.setStyleSheet(
                "QPushButton { background-color: #FACC15; color: #111827; "
                "border: 1px solid #FDE047; border-radius: 6px; padding: 2px 7px; "
                "font-size: 11px; font-weight: bold; } "
                "QPushButton:hover:enabled { background-color: #FDE047; }"
            )
        else:
            self.btn_lock.setStyleSheet(
                "QPushButton { background-color: #111827; color: #E2E8F0; "
                "border: 1px solid #334155; border-radius: 6px; padding: 2px 7px; "
                "font-size: 11px; font-weight: bold; } "
                "QPushButton:hover:enabled { border-color: #FACC15; color: #FACC15; }"
            )

    def update_card(
        self,
        env: WitchcraftBrawlEnv,
        item: Optional[ShopItem],
        asset_loader: CapturedAssetLoader,
        legal_set: set,
        coach_rec: bool = False,
        coach_pct: Optional[float] = None,
    ) -> None:
        self.item = item
        self.setProperty("coachRec", bool(coach_rec))
        self.lbl_slot.setText(f"槽 {self.slot_idx + 1}")

        if item is None:
            self.setStyleSheet(
                "ShopCardWidget { background-color: #0D1117; "
                "border: 1px dashed #334155; border-radius: 14px; }"
            )
            self.btn_lock.setText("🔒 锁定")
            self.btn_lock.setEnabled(False)
            self._set_lock_style(False, False)
            self.lbl_discount.hide()
            self.lbl_coach.hide()
            self.lbl_coach.setText("")
            self.lbl_art.clear()
            self.lbl_art.setText("—")
            self.lbl_art.setStyleSheet(
                "color: #475569; font-size: 40px; font-weight: bold; "
                "background: transparent; border: none;"
            )
            self.band.setStyleSheet("background-color: #334155; border: none;")
            self.lbl_category.setText("已售空")
            self.lbl_category.setStyleSheet(
                "background-color: #334155; color: #E2E8F0; border-radius: 5px; "
                "padding: 1px 6px; font-size: 10px; font-weight: bold; border: none;"
            )
            self.lbl_title.setText("已售空")
            self.lbl_desc.setText("该槽位商品本轮已购买。")
            self.btn_buy.set_empty("已售空")
            self.btn_buy.setEnabled(False)
            self.btn_buy.set_state_style(False)
            return

        matched = env._match_shop_blessing(item)
        is_change = env._is_change_card(item.title)
        if matched is not None:
            occ = bool(matched.get("occupies_slot", True))
            cat_name = "常规祝福" if occ else "额外祝福"
            cat_style = (
                "background-color: #DBEAFE; color: #1E3A8A;"
                if occ
                else "background-color: #FEF3C7; color: #92400E;"
            )
            art_cat = "blessings"
            art_slug = str(matched.get("id", ""))
            icon = "✦"
            if occ:
                band_qss = "background-color: #9333EA; border: none;"
            else:
                band_qss = "background-color: #FACC15; border: none;"
        elif is_change:
            cat_name = "变化卡"
            cat_style = "background-color: #F3E8FF; color: #6B21A8;"
            art_cat = "changes"
            art_slug = safe_asset_slug(item.title)
            icon = "◈"
            band_qss = (
                "background: qlineargradient(x1:0, y1:0, x2:1, y2:0, "
                "stop:0 #22D3EE, stop:0.5 #E879F9, stop:1 #FACC15); border: none;"
            )
        else:
            cat_name = "牌包"
            cat_style = "background-color: #CFFAFE; color: #155E75;"
            art_cat = "packs"
            art_slug = safe_asset_slug(item.title)
            icon = "▤"
            band_qss = (
                "background: qlineargradient(x1:0, y1:0, x2:1, y2:0, "
                "stop:0 #22D3EE, stop:1 #2563EB); border: none;"
            )

        self.lbl_category.setText(cat_name)
        self.lbl_category.setStyleSheet(
            cat_style
            + " border-radius: 5px; padding: 1px 6px; font-size: 10px; "
            "font-weight: bold; border: none;"
        )
        self.band.setStyleSheet(
            band_qss
            + " border-bottom-left-radius: 8px; border-bottom-right-radius: 8px;"
        )

        art_pm = asset_loader.get_shop_art_pixmap(art_cat, art_slug, 210, 118)
        if art_pm is not None and not art_pm.isNull():
            self.lbl_art.setPixmap(art_pm)
            self.lbl_art.setText("")
        else:
            self.lbl_art.clear()
            self.lbl_art.setText(icon)
            self.lbl_art.setStyleSheet(
                "color: #E2E8F0; font-size: 46px; font-weight: 900; "
                "background: transparent; border: none;"
            )

        locked = bool(item.is_locked) or (
            self.slot_idx < len(env.state.players[0].shop_locked)
            and bool(env.state.players[0].shop_locked[self.slot_idx])
        )
        lock_action = Action(ActionType.TOGGLE_LOCK, self.slot_idx)
        lock_enabled = lock_action in legal_set
        self.btn_lock.setText("已锁定" if locked else "🔒 锁定")
        self.btn_lock.setEnabled(lock_enabled)
        self._set_lock_style(locked, lock_enabled)

        if item.discount_pct and item.discount_pct > 0:
            self.lbl_discount.setText(f"-{item.discount_pct}%")
            self.lbl_discount.show()
        else:
            self.lbl_discount.hide()

        self.lbl_title.setText(item.title)
        self.lbl_desc.setText(item.description)
        self.lbl_desc.setToolTip(item.description)
        self.btn_buy.set_price(item.price, int(item.discount_pct))
        buy_enabled = Action(ActionType.BUY_SLOT, self.slot_idx) in legal_set
        self.btn_buy.setEnabled(buy_enabled)
        self.btn_buy.set_state_style(buy_enabled)
        self.btn_buy.setProperty("coachRec", bool(coach_rec))
        self.btn_lock.setProperty("coachRec", bool(coach_rec))
        self.btn_buy.setToolTip(
            f"购买 {item.title}（🪙 {item.price if item.price is not None else 0}）"
            if buy_enabled
            else f"当前无法购买 {item.title}（金块不足 / 槽位已满 / 已持有）"
        )

        if coach_rec and coach_pct is not None:
            _style_coach_badge_label(
                self.lbl_coach,
                f"★ Go {_fmt_coach_pct(coach_pct)}",
                recommended=True,
            )
        else:
            self.lbl_coach.setText("")
            self.lbl_coach.hide()

        if coach_rec:
            self.setStyleSheet(
                "ShopCardWidget { background-color: #111827; "
                "border: 2px solid #22D3EE; border-radius: 14px; }"
            )
        else:
            self.setStyleSheet(
                "ShopCardWidget { background-color: #111827; "
                "border: 1px solid #2E3B4E; border-radius: 14px; }"
            )


class ShopPlayerRow(QFrame):
    """商店左侧 4 人精简状态条。"""

    def __init__(self, seat: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.seat = int(seat)
        self.setStyleSheet(
            "ShopPlayerRow { background-color: #111827; "
            "border: 1px solid #1E293B; border-radius: 8px; }"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(7, 5, 7, 5)
        lay.setSpacing(3)
        top = QHBoxLayout()
        top.setSpacing(4)
        self.lbl_name = QLabel("P0 (你)" if seat == 0 else f"P{seat}")
        self.lbl_name.setStyleSheet(
            "color: #F8FAFC; font-size: 12px; font-weight: bold; border: none;"
        )
        self.lbl_status = QLabel("选购中")
        self.lbl_status.setStyleSheet(
            "color: #CBD5E1; font-size: 10px; font-weight: bold; border: none;"
        )
        top.addWidget(self.lbl_name)
        top.addStretch(1)
        top.addWidget(self.lbl_status)
        lay.addLayout(top)
        hp_row = QHBoxLayout()
        hp_row.setSpacing(4)
        self.hp_pips = CarrotPipsWidget(
            count=10, block_w=8, block_h=10, spacing=2
        )
        self.lbl_hp = QLabel("🥕10/10")
        self.lbl_hp.setStyleSheet(
            "color: #FDBA74; font-size: 10px; font-weight: bold; border: none;"
        )
        hp_row.addWidget(self.hp_pips)
        hp_row.addStretch(1)
        hp_row.addWidget(self.lbl_hp)
        lay.addLayout(hp_row)

    def update_view(
        self,
        display_name: str,
        alive: bool,
        hp: int,
        hp_max: int,
        shop_done: bool,
        is_self: bool = False,
    ) -> None:
        self.lbl_name.setText(display_name)
        self.hp_pips.set_value(hp, hp_max)
        self.lbl_hp.setText(f"🥕{hp}/{hp_max}")
        if not alive:
            txt, color = "☠ 淘汰", "#FCA5A5"
        elif shop_done:
            txt, color = "✓ 已结束", "#22D3EE"
        else:
            txt, color = ("选购中" if is_self else "等待中"), "#CBD5E1"
        self.lbl_status.setText(txt)
        self.lbl_status.setStyleSheet(
            f"color: {color}; font-size: 10px; font-weight: bold; border: none;"
        )


class SuitChoiceCard(QPushButton):
    """选主花色 4 张大花色卡片。"""

    def __init__(self, suit: Suit, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.suit = suit
        self.setFixedSize(176, 216)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("coachRec", False)

    def update_state(
        self,
        count: int,
        coach_pct: Optional[float],
        enabled: bool,
        recommended: bool,
    ) -> None:
        color = "#EC4899" if self.suit in (Suit.HEARTS, Suit.DIAMONDS) else "#E2E8F0"
        disp = _SUIT_DISPLAY_CN.get(self.suit, self.suit.cn_name)
        pct_txt = (
            f"🧠 Go 推荐 {_fmt_coach_pct(coach_pct)}"
            if coach_pct is not None
            else "🧠 Go 推荐 --"
        )
        self.setText(
            f"{self.suit.symbol}\n{disp}\n牌库 {count} 张\n{pct_txt}"
        )
        border = "3px solid #FACC15" if recommended else "1px solid #1F2937"
        self.setStyleSheet(
            "QPushButton { background-color: #111827; "
            f"color: {color}; border: {border}; border-radius: 14px; "
            "font-size: 18px; font-weight: 900; padding: 10px; } "
            "QPushButton:hover:enabled { border-color: #22D3EE; } "
            "QPushButton:disabled { color: #64748B; border-color: #1F2937; "
            "background-color: #0B0F17; }"
        )
        self.setEnabled(bool(enabled))
        self.setProperty("coachRec", bool(recommended and enabled))


# ---------------------------------------------------------------------------
# 弹窗：设置 / 教练详情 / 牌库一览 / 战报 / 对手查牌 / 祝福词条
# ---------------------------------------------------------------------------


class _DarkDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None, title: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(False)
        self.setStyleSheet(_GLOBAL_QSS)


class SettingsDialog(_DarkDialog):
    """⚙ 对局设置：4 档难度 / RL 权重热切 / 商店限时 / 祝福池 / 回合模式 / 上帝视角 / 种子。"""

    def __init__(self, window_ref: "WitchcraftGoWindow") -> None:
        super().__init__(window_ref, "⚙ 对局设置")
        self.window_ref = window_ref
        self.setMinimumWidth(540)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        def _row(label_text: str, widget: QWidget) -> None:
            row = QHBoxLayout()
            lbl = QLabel(label_text)
            lbl.setFixedWidth(130)
            lbl.setStyleSheet("color: #CBD5E1; font-weight: bold;")
            row.addWidget(lbl)
            row.addWidget(widget, 1)
            lay.addLayout(row)

        self.combo_difficulty = QComboBox()
        for label, key in _DIFFICULTY_CHOICES:
            self.combo_difficulty.addItem(label, key)
        _row("统一 AI 难度", self.combo_difficulty)

        # 逐席混编桌控件（可独立设置 P1 / P2 / P3 难度 + 一键混编快捷预设）
        mixed_col = QVBoxLayout()
        mixed_col.setSpacing(6)
        mixed_top = QHBoxLayout()
        mixed_top.setSpacing(8)
        self.chk_mixed_seats = QCheckBox("开启逐席混编桌（P1/P2/P3 独立难度）")
        self.btn_preset_mixed = QPushButton("神/大师/凡人")
        self.btn_preset_mixed.setToolTip("一键设为 P1=👑神、P2=⚔️大师、P3=🧑凡人")
        self.btn_preset_fun = QPushButton("大师/凡人/小能猫")
        self.btn_preset_fun.setToolTip("一键设为 P1=⚔️大师、P2=🧑凡人、P3=🐱小能猫")
        mixed_top.addWidget(self.chk_mixed_seats)
        mixed_top.addStretch(1)
        mixed_top.addWidget(self.btn_preset_mixed)
        mixed_top.addWidget(self.btn_preset_fun)
        mixed_col.addLayout(mixed_top)

        seat_row = QHBoxLayout()
        seat_row.setSpacing(8)
        self.seat_difficulty_combos: Dict[int, QComboBox] = {}
        for seat_idx, pos_hint in ((1, "P1(左)"), (2, "P2(上)"), (3, "P3(右)")):
            lbl_s = QLabel(pos_hint)
            lbl_s.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: bold;")
            cb = QComboBox()
            for slabel, skey in _SEAT_DIFFICULTY_CHOICES:
                cb.addItem(slabel, skey)
            self.seat_difficulty_combos[seat_idx] = cb
            seat_row.addWidget(lbl_s)
            seat_row.addWidget(cb, 1)
        mixed_col.addLayout(seat_row)

        lbl_mixed = QLabel("逐席混编桌")
        lbl_mixed.setFixedWidth(130)
        lbl_mixed.setStyleSheet("color: #CBD5E1; font-weight: bold;")
        outer_mixed = QHBoxLayout()
        outer_mixed.addWidget(lbl_mixed)
        outer_mixed.addLayout(mixed_col, 1)
        lay.addLayout(outer_mixed)

        model_row = QHBoxLayout()
        self.combo_rl_model = QComboBox()
        self.combo_rl_model.setMinimumWidth(220)
        self.btn_refresh_models = QPushButton("刷新权重")
        model_row.addWidget(self.combo_rl_model, 1)
        model_row.addWidget(self.btn_refresh_models)
        lbl_model = QLabel("RL 权重")
        lbl_model.setFixedWidth(130)
        lbl_model.setStyleSheet("color: #CBD5E1; font-weight: bold;")
        outer_model = QHBoxLayout()
        outer_model.addWidget(lbl_model)
        outer_model.addLayout(model_row, 1)
        lay.addLayout(outer_model)

        self.lbl_model_note = QLabel("")
        self.lbl_model_note.setStyleSheet(
            "color: #FACC15; font-size: 11px; padding-left: 130px;"
        )
        lay.addWidget(self.lbl_model_note)

        self.combo_shop_timer = QComboBox()
        for key in ("strict60", "normal90", "off"):
            self.combo_shop_timer.addItem(SHOP_TIMER_PRESETS[key]["label"], key)
        _row("商店限时", self.combo_shop_timer)

        self.combo_pool = QComboBox()
        self.combo_pool.addItem("full51（全 55 祝福）", "full51")
        self.combo_pool.addItem("m2（29 条已实现）", "m2")
        _row("祝福池", self.combo_pool)

        self.combo_pool_tiering = QComboBox()
        self.combo_pool_tiering.addItem("官方分轮 (R1起始25 / R2+全47)", "official_r1_r2")
        self.combo_pool_tiering.addItem("全池均匀 (RL训练同分布)", "uniform")
        _row("分轮祝福池", self.combo_pool_tiering)

        self.combo_turn_mode = QComboBox()
        self.combo_turn_mode.addItem("turn_sync（官方同步开牌）", "turn_sync")
        self.combo_turn_mode.addItem("sequential（顺序可见）", "sequential")
        _row("回合模式", self.combo_turn_mode)

        self.chk_god_view = QCheckBox("上帝视角（查看对手暗牌）")
        _row("调试", self.chk_god_view)

        seed_row = QHBoxLayout()
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 9_999_999)
        self.seed_spin.setValue(2026)
        self.btn_random_seed = QPushButton("随机种子")
        seed_row.addWidget(self.seed_spin)
        seed_row.addWidget(self.btn_random_seed)
        seed_row.addStretch(1)
        self.chk_lock_seed = QCheckBox("锁定种子（不勾则每局自动随机）")
        self.chk_lock_seed.setChecked(False)
        seed_col = QVBoxLayout()
        seed_col.setSpacing(6)
        seed_col.addLayout(seed_row)
        seed_col.addWidget(self.chk_lock_seed)
        lbl_seed = QLabel("随机种子")
        lbl_seed.setFixedWidth(130)
        lbl_seed.setStyleSheet("color: #CBD5E1; font-weight: bold;")
        outer_seed = QHBoxLayout()
        outer_seed.addWidget(lbl_seed)
        outer_seed.addLayout(seed_col, 1)
        lay.addLayout(outer_seed)

        lay.addStretch(1)
        btn_row = QHBoxLayout()
        self.btn_apply = QPushButton("完成")
        self.btn_new_game = QPushButton("应用并新开一局")
        self.btn_new_game.setStyleSheet(
            "QPushButton { background-color: #1D4ED8; color: #FFFFFF; "
            "border: 1px solid #60A5FA; border-radius: 8px; font-weight: bold; } "
            "QPushButton:hover:enabled { background-color: #2563EB; }"
        )
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_apply)
        btn_row.addWidget(self.btn_new_game)
        lay.addLayout(btn_row)

    def refresh_models(self, checkpoints: List[Path], selected: str) -> None:
        self.combo_rl_model.blockSignals(True)
        self.combo_rl_model.clear()
        if not checkpoints:
            self.combo_rl_model.addItem("（无本地权重）", "")
            self.combo_rl_model.setToolTip(
                f"未在 {self.window_ref.models_dir} 发现 *.npz 权重文件"
            )
        else:
            for path in checkpoints:
                self.combo_rl_model.addItem(path.name, str(path))
            idx = self.combo_rl_model.findData(selected) if selected else -1
            self.combo_rl_model.setCurrentIndex(idx if idx >= 0 else 0)
            self.combo_rl_model.setToolTip(
                str(self.combo_rl_model.currentData() or "")
            )
        self.combo_rl_model.blockSignals(False)

    def sync_from_window(self) -> None:
        win = self.window_ref
        widgets: List[Any] = [
            self.combo_difficulty,
            self.chk_mixed_seats,
            self.combo_rl_model,
            self.combo_shop_timer,
            self.combo_pool,
            self.combo_pool_tiering,
            self.combo_turn_mode,
            self.chk_god_view,
            self.seed_spin,
            self.chk_lock_seed,
        ] + list(self.seat_difficulty_combos.values())
        for w in widgets:
            w.blockSignals(True)
        idx = self.combo_difficulty.findData(win.difficulty)
        if idx >= 0:
            self.combo_difficulty.setCurrentIndex(idx)
        self.chk_mixed_seats.setChecked(bool(win.mixed_seats))
        self.combo_difficulty.setEnabled(not bool(win.mixed_seats))
        for s_idx, cb in self.seat_difficulty_combos.items():
            s_key = (
                win.seat_difficulties.get(s_idx, win.difficulty)
                if win.mixed_seats
                else win.difficulty
            )
            c_idx = cb.findData(s_key)
            if c_idx >= 0:
                cb.setCurrentIndex(c_idx)
            cb.setEnabled(bool(win.mixed_seats))
        idx = self.combo_shop_timer.findData(win.shop_timer_preset)
        if idx >= 0:
            self.combo_shop_timer.setCurrentIndex(idx)
        idx = self.combo_pool.findData(win.pool_mode)
        if idx >= 0:
            self.combo_pool.setCurrentIndex(idx)
        idx = self.combo_pool_tiering.findData(win.pool_tiering)
        if idx >= 0:
            self.combo_pool_tiering.setCurrentIndex(idx)
        idx = self.combo_turn_mode.findData(win.turn_mode)
        if idx >= 0:
            self.combo_turn_mode.setCurrentIndex(idx)
        self.chk_god_view.setChecked(bool(win.god_view))
        self.seed_spin.setValue(int(win.seed_value))
        self.chk_lock_seed.setChecked(bool(win.lock_seed))
        idx = self.combo_rl_model.findData(win.selected_model_path)
        if idx >= 0:
            self.combo_rl_model.setCurrentIndex(idx)
        for w in widgets:
            w.blockSignals(False)
        if getattr(win, "_last_rl_fallback", False):
            self.lbl_model_note.setText(
                "未发现可用 RL 权重或加载失败：神/宗师已自动降级为满血 ISMCTS"
            )
        else:
            pool_n = len(getattr(win, "_legacy_pool_entries", ()))
            if pool_n > 0:
                self.lbl_model_note.setText(
                    f"已载入 {pool_n} 份历史旧规权重至「🧑 凡人」速攻池"
                )
            else:
                self.lbl_model_note.setText("")

    def showEvent(self, event: Any) -> None:  # noqa: N802
        try:
            self.window_ref._refresh_rl_models_into_dialog()
        except Exception:
            pass
        self.sync_from_window()
        super().showEvent(event)


class CoachDetailDialog(_DarkDialog):
    """教练完整 Top-6 概率详情弹窗。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, "🧠 巫术乱斗Go · Top-6 概率详情")
        self.resize(640, 440)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)
        self.lbl_headline = QLabel("🧠 巫术乱斗Go 教练")
        self.lbl_headline.setStyleSheet(
            "color: #FDE047; font-size: 14px; font-weight: bold;"
        )
        self.lbl_headline.setWordWrap(True)
        lay.addWidget(self.lbl_headline)
        self.txt_detail = QPlainTextEdit()
        self.txt_detail.setReadOnly(True)
        lay.addWidget(self.txt_detail, 1)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.hide)
        lay.addWidget(self.btn_close, alignment=Qt.AlignmentFlag.AlignRight)
        self.last_advice: Optional[CoachAdvice] = None

    def set_advice(self, advice: Optional[CoachAdvice]) -> None:
        self.last_advice = advice
        if advice is None:
            self.lbl_headline.setText("🧠 巫术乱斗Go · 当前暂无建议")
            self.txt_detail.setPlainText(
                "当前非玩家操作回合、教练已关闭或对局已结束。\n"
                "轮到你操作且开启「🧠 教练」时，这里会显示完整 Top-6 合法动作概率。"
            )
            return
        self.lbl_headline.setText(
            f"🧠 {advice.engine_label} · {advice.stage_label} · {advice.headline}"
        )
        lines: List[str] = [
            f"引擎：{advice.engine_label}",
            f"阶段：{advice.stage_label}",
            f"建议：{advice.headline}",
            f"耗时：{advice.elapsed_ms:.1f}ms",
            "",
            "Top-6 合法动作概率：",
        ]
        for idx, opt in enumerate(advice.options[:6], start=1):
            wr = ""
            if opt.win_rate is not None:
                wr = (
                    f" ｜ 胜率 {opt.win_rate * 100:.1f}% · "
                    f"爆牌 {(opt.bust_rate or 0.0) * 100:.1f}%"
                )
            lines.append(
                f"{idx}. {opt.label} — 占比 {opt.prob * 100:.1f}%"
                f"{wr}（访问 {opt.visits}）"
            )
        if len(advice.options) > 6:
            lines.append(f"… 其余 {len(advice.options) - 6} 项合法动作已折叠")
        lines.append("")
        lines.extend(advice.detail_lines)
        self.txt_detail.setPlainText("\n".join(lines))


class CoachReasonCard(QFrame):
    """常驻「🧠 巫术乱斗Go · 建议理由」面板：主推结论 + 中文理由 + Top-3 对比。"""

    TITLE_TEXT = "🧠 巫术乱斗Go · 建议理由"

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        compact: bool = False,
        on_detail: Optional[Any] = None,
    ) -> None:
        super().__init__(parent)
        self.compact = bool(compact)
        self._on_detail = on_detail
        self._advice: Optional[CoachAdvice] = None
        self._phase = ""
        self.setObjectName("CoachReasonCard")
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
        )
        self.setStyleSheet(
            "QFrame#CoachReasonCard { background-color: #0D1320; "
            "border: 1px solid #22D3EE; border-radius: 10px; }"
        )

        self.lbl_title = QLabel(self.TITLE_TEXT)
        self.lbl_title.setStyleSheet(
            "color: #22D3EE; font-size: 12px; font-weight: 900; border: none;"
        )
        self.btn_detail = QPushButton("详情")
        self.btn_detail.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_detail.setFixedHeight(22)
        self.btn_detail.setStyleSheet(
            "QPushButton { background-color: #111827; color: #22D3EE; "
            "border: 1px solid #1E3A5F; border-radius: 6px; padding: 1px 8px; "
            "font-size: 10px; font-weight: bold; } "
            "QPushButton:hover:enabled { border-color: #FACC15; color: #FACC15; }"
        )
        self.btn_detail.clicked.connect(self._handle_detail)

        self.lbl_headline = QLabel("★ 主推：等待教练建议")
        self.lbl_headline.setWordWrap(True)
        self.lbl_headline.setStyleSheet(
            "color: #FDE047; font-size: 12px; font-weight: 900; border: none;"
        )
        self.lbl_reason = QLabel("开启「🧠 教练」后，这里常驻显示中文推荐理由。")
        self.lbl_reason.setWordWrap(True)
        self.lbl_reason.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.lbl_reason.setStyleSheet(
            "color: #E2E8F0; font-size: 11px; font-weight: 600; border: none;"
        )
        self.lbl_options = QLabel("")
        self.lbl_options.setWordWrap(True)
        self.lbl_options.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.lbl_options.setStyleSheet(
            "color: #BAE6FD; font-size: 10px; font-weight: 600; border: none;"
        )

        if self.compact:
            root = QHBoxLayout(self)
            root.setContentsMargins(10, 4, 10, 4)
            root.setSpacing(10)
            left = QVBoxLayout()
            left.setContentsMargins(0, 0, 0, 0)
            left.setSpacing(2)
            top_row = QHBoxLayout()
            top_row.setContentsMargins(0, 0, 0, 0)
            top_row.setSpacing(6)
            top_row.addWidget(self.lbl_title)
            top_row.addWidget(self.lbl_headline, 1)
            top_row.addWidget(self.btn_detail)
            left.addLayout(top_row)
            left.addWidget(self.lbl_reason, 1)
            right = QVBoxLayout()
            right.setContentsMargins(0, 0, 0, 0)
            right.setSpacing(2)
            lbl_opt_title = QLabel("Top-3 候选对比")
            lbl_opt_title.setStyleSheet(
                "color: #94A3B8; font-size: 10px; font-weight: bold; border: none;"
            )
            right.addWidget(lbl_opt_title)
            right.addWidget(self.lbl_options, 1)
            root.addLayout(left, 3)
            root.addLayout(right, 2)
        else:
            root = QVBoxLayout(self)
            root.setContentsMargins(10, 7, 10, 7)
            root.setSpacing(4)
            top_row = QHBoxLayout()
            top_row.setContentsMargins(0, 0, 0, 0)
            top_row.setSpacing(6)
            top_row.addWidget(self.lbl_title)
            top_row.addStretch(1)
            top_row.addWidget(self.btn_detail)
            root.addLayout(top_row)
            root.addWidget(self.lbl_headline)
            root.addWidget(self.lbl_reason, 1)
            root.addWidget(self.lbl_options)

    def set_on_detail(self, on_detail: Optional[Any]) -> None:
        self._on_detail = on_detail

    def _handle_detail(self) -> None:
        if callable(self._on_detail):
            try:
                self._on_detail()
            except Exception:
                pass

    def update_advice(
        self,
        advice: Optional[CoachAdvice],
        coach_enabled: bool,
        phase: str,
        context: Optional[str] = None,
    ) -> None:
        self._advice = advice
        self._phase = str(phase or "")
        if not coach_enabled:
            self.setVisible(False)
            return
        self.setVisible(True)
        if advice is None:
            self.lbl_headline.setText("★ 主推：⏳ 等待当前决策…")
            self.lbl_reason.setText(
                "当前没有可操作动作（等待对手行动，或对局已结束）；"
                "轮到你操作时会在这里常驻显示中文推荐理由。"
            )
            self.lbl_options.setText("Top-3 候选项：暂无")
            return

        options = list(getattr(advice, "options", None) or [])
        top = options[0] if options else None
        best_label = str(
            getattr(advice, "best_label", "")
            or (top.label if top is not None else "")
            or getattr(advice, "headline", "")
        )
        if top is not None and top.win_rate is not None:
            headline = (
                f"★ 主推：{best_label} ｜ 胜率 {top.win_rate * 100:.1f}% · "
                f"爆牌 {(top.bust_rate or 0.0) * 100:.1f}%"
            )
            if top.prob is not None:
                headline += f" · 置信 {top.prob * 100:.0f}%"
        elif top is not None:
            raw_pct = float(top.prob) * 100.0
            pct_txt = "<1%" if raw_pct < 1.0 else f"{raw_pct:.0f}%"
            if phase == "SHOP":
                sv = getattr(advice, "state_value", None)
                if sv is not None:
                    headline = (
                        f"★ 主推：{best_label} ｜ 偏好 {pct_txt} · "
                        f"局势估值 {float(sv):+.2f}"
                    )
                else:
                    headline = f"★ 主推：{best_label} ｜ 偏好 {pct_txt}"
            else:
                headline = f"★ 主推：{best_label} ｜ 概率 {pct_txt}"
        else:
            headline = str(
                getattr(advice, "headline", "") or f"★ 主推：{best_label}"
            )
        self.lbl_headline.setText(headline)

        summary = str(
            getattr(advice, "summary", "")
            or getattr(advice, "headline", "")
            or headline
        )
        reason = f"{context}；{summary}" if context else summary
        if phase == "SHOP" and top is not None and float(top.prob) < 0.01:
            reason += "（RL 强烈不建议此低概率项）"
        self.lbl_reason.setText(reason)
        self.lbl_reason.setToolTip(reason)

        circles = "①②③④⑤⑥⑦⑧⑨"
        parts: List[str] = []
        for idx, opt in enumerate(options[:3]):
            raw_pct = float(opt.prob) * 100.0
            pct_txt = "<1%" if raw_pct < 1.0 else f"{raw_pct:.0f}%"
            if opt.win_rate is not None:
                metric = (
                    f"胜率 {opt.win_rate * 100:.1f}% / "
                    f"爆牌 {(opt.bust_rate or 0.0) * 100:.1f}% / 占比 {pct_txt}"
                )
            else:
                metric = f"偏好 {pct_txt}"
            extra = str(getattr(opt, "reason", "") or "").strip()
            mark = circles[idx] if idx < len(circles) else f"{idx + 1}."
            piece = f"{mark} {opt.label} ({metric})"
            if extra:
                piece += f" · {extra}"
            if phase == "SHOP" and idx > 0 and raw_pct < 1.0:
                piece += " · RL 强烈不建议"
            parts.append(piece)
        self.lbl_options.setText(
            "  ".join(parts) if parts else "Top-3 候选项：暂无其它合法动作"
        )


class DeckDialog(_DarkDialog):
    """牌库一览弹窗：复刻官方 TAB 4 花色横排平铺。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, "🃏 牌库一览")
        self.resize(1080, 640)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)
        self.lbl_title = QLabel("🃏 牌库一览")
        self.lbl_title.setStyleSheet(
            "color: #22D3EE; font-size: 18px; font-weight: bold;"
        )
        lay.addWidget(self.lbl_title)
        self.lbl_summary = QLabel("")
        self.lbl_summary.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        lay.addWidget(self.lbl_summary)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.columns_host = QWidget()
        self.columns_layout = QHBoxLayout(self.columns_host)
        self.columns_layout.setContentsMargins(0, 4, 0, 4)
        self.columns_layout.setSpacing(10)
        self.columns_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(self.columns_host)
        lay.addWidget(scroll, 1)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.hide)
        lay.addWidget(self.btn_close, alignment=Qt.AlignmentFlag.AlignRight)
        self.suit_headers: List[str] = []
        self.card_count = 0

    def set_deck(
        self,
        cards: Sequence[Card],
        asset_loader: CapturedAssetLoader,
        title_prefix: str = "己方牌库",
    ) -> None:
        _clear_layout(self.columns_layout)
        self.suit_headers = []
        self.card_count = len(cards)
        counts: Dict[Suit, int] = Counter(c.suit for c in cards)
        wild_n = counts.get(Suit.WILD, 0)
        summary = (
            f"{title_prefix}共 {len(cards)} 张 ｜ "
            f"♠黑桃 {counts.get(Suit.SPADES, 0)} · ♥红桃 {counts.get(Suit.HEARTS, 0)} · "
            f"♦方片 {counts.get(Suit.DIAMONDS, 0)} · ♣梅花 {counts.get(Suit.CLUBS, 0)}"
        )
        if wild_n:
            summary += f" · ★多彩 {wild_n}"
        self.lbl_title.setText(f"🃏 {title_prefix}一览 · 共 {len(cards)} 张")
        self.lbl_summary.setText(summary)
        suits = list(_SUIT_ORDER)
        if wild_n:
            suits.append(Suit.WILD)
        for suit in suits:
            group = sorted(
                [c for c in cards if c.suit == suit],
                key=lambda c: (c.rank, c.enchantment or ""),
            )
            column = QFrame()
            column.setMinimumWidth(238)
            column.setStyleSheet(
                "QFrame { background-color: #111827; border: 1px solid #1E293B; "
                "border-radius: 10px; }"
            )
            v = QVBoxLayout(column)
            v.setContentsMargins(8, 8, 8, 8)
            v.setSpacing(6)
            disp = _SUIT_DISPLAY_CN.get(suit, suit.cn_name)
            header = QLabel(f"{suit.symbol} {disp} ({len(group)} 张)")
            header.setStyleSheet(
                f"color: {'#EC4899' if suit in (Suit.HEARTS, Suit.DIAMONDS) else '#F8FAFC'}; "
                "font-size: 15px; font-weight: bold; border: none;"
            )
            v.addWidget(header)
            self.suit_headers.append(header.text())
            cards_host = QWidget()
            flow = FlowLayout(cards_host, margin=0, spacing=6)
            if not group:
                empty_lbl = QLabel("（无此花色）")
                empty_lbl.setStyleSheet("color: #64748B; font-size: 11px;")
                flow.addWidget(empty_lbl)
            for card in group:
                flow.addWidget(
                    CardFaceWidget(
                        card, 64, 90, asset_loader=asset_loader, parent=cards_host
                    )
                )
            v.addWidget(cards_host)
            v.addStretch(1)
            self.columns_layout.addWidget(column)
        self.columns_layout.addStretch(1)
class BattleReportDialog(_DarkDialog):
    """📜 本局复盘弹窗：逐手局面/教练建议与轮次结算明细，支持一键复制。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, "📜 本局复盘")
        self.resize(820, 560)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)
        self.lbl_title = QLabel("📜 本局对局复盘（逐手局面 · 教练建议 · 结算明细）")
        self.lbl_title.setStyleSheet(
            "color: #22D3EE; font-size: 16px; font-weight: bold;"
        )
        lay.addWidget(self.lbl_title)
        self.txt_report = QPlainTextEdit()
        self.txt_report.setReadOnly(True)
        lay.addWidget(self.txt_report, 1)
        btn_row = QHBoxLayout()
        lbl_issue = QLabel(
            f"遇到结算或 AI 异常？点右侧「复制复盘」后前往 "
            f"<a style='color:#38BDF8;' href='{PROJECT_ISSUES_URL}'>GitHub Issues</a> 反馈"
        )
        lbl_issue.setOpenExternalLinks(True)
        lbl_issue.setStyleSheet("color: #94A3B8; font-size: 11px;")
        btn_row.addWidget(lbl_issue)
        btn_row.addStretch(1)
        self.btn_copy = QPushButton("📋 复制复盘")
        self.btn_copy.clicked.connect(self._copy_all)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.hide)
        btn_row.addWidget(self.btn_copy)
        btn_row.addWidget(self.btn_close)
        lay.addLayout(btn_row)
        self.entries: List[str] = []

    def _copy_all(self) -> None:
        app = QApplication.instance()
        if app is not None and hasattr(app, "clipboard"):
            cb = app.clipboard()
            if cb is not None:
                cb.setText(self.txt_report.toPlainText())
                self.btn_copy.setText("已复制 ✓")

    def set_entries(self, entries: Sequence[str]) -> None:
        self.entries = list(entries)
        self.btn_copy.setText("📋 复制复盘")
        if not entries:
            self.txt_report.setPlainText("暂无结算记录 / 复盘记录。牌桌出牌与轮次结算会自动按顺序记录于此。")
        else:
            self.txt_report.setPlainText("\n\n".join(entries))


class FeedbackDialog(_DarkDialog):
    """💬 关于与 Bug 反馈弹窗：提供 GitHub 项目主页、Issues 链接与日志/复盘提交指引。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, "💬 关于与 Bug 反馈")
        self.resize(620, 390)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        lbl_title = QLabel("💬 开源项目地址与 Bug 反馈指引")
        lbl_title.setStyleSheet("color: #22D3EE; font-size: 16px; font-weight: bold;")
        lay.addWidget(lbl_title)

        crash_path = _ROOT_DIR / "crash.log"
        info = QLabel(
            f"<p style='line-height:160%;'>"
            f"<b>开源主页：</b><a style='color:#38BDF8;' href='{PROJECT_REPO_URL}'>{PROJECT_REPO_URL}</a><br>"
            f"<b>Bug 反馈：</b><a style='color:#FACC15;' href='{PROJECT_ISSUES_URL}'>{PROJECT_ISSUES_URL}</a>"
            f"</p>"
            f"<p style='line-height:160%; color:#CBD5E1;'>"
            f"<b>推荐按以下方式反馈，便于作者 1 秒复现定位：</b><br>"
            f"1. <b>规则 / 结算 / AI 建议不对劲</b>：点击下方「📋 复制当前复盘」（或顶栏「📜 复盘」），将复盘文本粘贴到 GitHub Issue 或群里即可精确还原该局。<br>"
            f"2. <b>程序闪退 / 报错</b>：异常时会在程序同目录自动生成 <code>{crash_path.name}</code>，提交 Issue 时请一并附上该文件内容（以及报错截图）。<br>"
            f"3. <b>开源声明</b>：本单机版纯本地离线运行、MIT 开源，欢迎提 Issue 或 PR。"
            f"</p>"
        )
        info.setWordWrap(True)
        info.setTextFormat(Qt.TextFormat.RichText)
        info.setOpenExternalLinks(True)
        info.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
            | Qt.TextInteractionFlag.TextSelectableByMouse
        )
        info.setStyleSheet(
            "background-color: #0B1220; border: 1px solid #334155; "
            "border-radius: 8px; padding: 12px; font-size: 12px; color: #E2E8F0;"
        )
        lay.addWidget(info, 1)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.btn_open_repo = QPushButton("🌐 打开项目主页")
        self.btn_open_repo.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(PROJECT_REPO_URL))
        )
        self.btn_open_issue = QPushButton("🐛 前往 GitHub 提交 Bug")
        self.btn_open_issue.setStyleSheet(
            "QPushButton { background-color: #92400E; color: #FEF3C7; border: 1px solid #F59E0B; "
            "border-radius: 6px; padding: 6px 12px; font-weight: bold; } "
            "QPushButton:hover { background-color: #B45309; }"
        )
        self.btn_open_issue.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(PROJECT_ISSUES_URL))
        )
        self.btn_copy_replay = QPushButton("📋 复制当前复盘")
        self.btn_copy_replay.clicked.connect(self._copy_current_replay)
        self.btn_copy_url = QPushButton("📋 复制地址")
        self.btn_copy_url.clicked.connect(self._copy_repo_url)
        row1.addWidget(self.btn_open_repo)
        row1.addWidget(self.btn_open_issue)
        row1.addWidget(self.btn_copy_replay)
        row1.addWidget(self.btn_copy_url)
        lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addStretch(1)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.hide)
        row2.addWidget(self.btn_close)
        lay.addLayout(row2)
        self._replay_getter = None

    def set_replay_getter(self, getter) -> None:
        self._replay_getter = getter
        self.btn_copy_replay.setText("📋 复制当前复盘")
        self.btn_copy_url.setText("📋 复制地址")

    def _copy_current_replay(self) -> None:
        text = ""
        if callable(self._replay_getter):
            text = str(self._replay_getter() or "")
        if not text:
            text = "（当前对局尚无复盘记录，请先进行牌桌出牌或轮次结算）"
        app = QApplication.instance()
        if app is not None and hasattr(app, "clipboard"):
            cb = app.clipboard()
            if cb is not None:
                cb.setText(text)
                self.btn_copy_replay.setText("已复制复盘 ✓")

    def _copy_repo_url(self) -> None:
        app = QApplication.instance()
        if app is not None and hasattr(app, "clipboard"):
            cb = app.clipboard()
            if cb is not None:
                cb.setText(f"项目主页：{PROJECT_REPO_URL}\nBug 反馈：{PROJECT_ISSUES_URL}")
                self.btn_copy_url.setText("已复制 ✓")


class OpponentInspectDialog(_DarkDialog):
    """对手查牌弹窗：4 花色牌库平铺 + 完整祝福词条。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, "🔍 对手查牌")
        self.resize(1060, 660)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)
        self.lbl_title = QLabel("🔍 查牌")
        self.lbl_title.setStyleSheet(
            "color: #22D3EE; font-size: 17px; font-weight: bold;"
        )
        lay.addWidget(self.lbl_title)
        self.lbl_meta = QLabel("")
        self.lbl_meta.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        lay.addWidget(self.lbl_meta)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.columns_host = QWidget()
        self.columns_layout = QHBoxLayout(self.columns_host)
        self.columns_layout.setContentsMargins(0, 2, 0, 2)
        self.columns_layout.setSpacing(10)
        self.columns_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(self.columns_host)
        lay.addWidget(scroll, 2)
        self.lbl_bless_title = QLabel("✨ 对手已持祝福（完整原版词条）")
        self.lbl_bless_title.setStyleSheet(
            "color: #FACC15; font-size: 13px; font-weight: bold;"
        )
        lay.addWidget(self.lbl_bless_title)
        self.txt_blessings = QPlainTextEdit()
        self.txt_blessings.setReadOnly(True)
        self.txt_blessings.setMaximumHeight(170)
        lay.addWidget(self.txt_blessings, 1)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.hide)
        lay.addWidget(self.btn_close, alignment=Qt.AlignmentFlag.AlignRight)
        self.suit_headers: List[str] = []

    def set_view(
        self,
        seat: int,
        ov: Any,
        db: BlessingDB,
        env: Optional[WitchcraftBrawlEnv],
        god_view: bool,
        asset_loader: CapturedAssetLoader,
    ) -> None:
        alive = bool(getattr(ov, "alive", False)) if ov is not None else False
        hp = int(getattr(ov, "hp_carrot", 0)) if ov is not None else 0
        hp_max = int(getattr(ov, "hp_max", 10)) if ov is not None else 10
        gold = int(getattr(ov, "gold", 0)) if ov is not None else 0
        deck_total = int(getattr(ov, "deck_total", 0)) if ov is not None else 0
        bids = list(getattr(ov, "blessing_ids", [])) if ov is not None else []
        params = dict(getattr(ov, "blessing_params", {}) or {})
        self.setWindowTitle(f"🔍 查牌 · P{seat}")
        status = "存活" if alive else "已淘汰"
        self.lbl_title.setText(
            f"🔍 P{seat} 查牌 · 牌库 {deck_total} 张 · 🪙{gold} · 🥕{hp}/{hp_max} · {status}"
        )

        cards: List[Card] = []
        if ov is not None:
            cards.extend(list(getattr(ov, "hand", []) or []))
            cards.extend(list(getattr(ov, "discarded", []) or []))
            cards.extend(list(getattr(ov, "remaining_deck", []) or []))
        if god_view and env is not None and seat < len(env.state.players):
            live = list(env.state.players[seat].deck_cards)
            if live:
                cards = live
        # 去重保护：若公开字段出现重复（如商店阶段 remaining_deck 即全牌库），按多重集去重。
        if cards:
            seen: Counter = Counter()
            unique_cards: List[Card] = []
            for c in cards:
                if seen[c] == 0:
                    unique_cards.append(c)
                seen[c] += 1
            cards = unique_cards
        self.lbl_meta.setText(
            f"对手手牌 {len(getattr(ov, 'hand', []) or [])} 张 · "
            f"已弃 {len(getattr(ov, 'discarded', []) or [])} 张 · "
            f"剩余牌库 {len(getattr(ov, 'remaining_deck', []) or [])} 张"
            + (" · 🔮 上帝视角已开启" if god_view else "")
        )
        _clear_layout(self.columns_layout)
        self.suit_headers = []
        for suit in _SUIT_ORDER:
            group = sorted(
                [c for c in cards if c.suit == suit],
                key=lambda c: (c.rank, c.enchantment or ""),
            )
            column = QFrame()
            column.setMinimumWidth(238)
            column.setStyleSheet(
                "QFrame { background-color: #111827; border: 1px solid #1E293B; "
                "border-radius: 10px; }"
            )
            v = QVBoxLayout(column)
            v.setContentsMargins(8, 8, 8, 8)
            v.setSpacing(6)
            disp = _SUIT_DISPLAY_CN.get(suit, suit.cn_name)
            header = QLabel(f"{suit.symbol} {disp} ({len(group)} 张)")
            header.setStyleSheet(
                f"color: {'#EC4899' if suit in (Suit.HEARTS, Suit.DIAMONDS) else '#F8FAFC'}; "
                "font-size: 14px; font-weight: bold; border: none;"
            )
            v.addWidget(header)
            self.suit_headers.append(header.text())
            cards_host = QWidget()
            flow = FlowLayout(cards_host, margin=0, spacing=5)
            if not group:
                empty_lbl = QLabel("（无）")
                empty_lbl.setStyleSheet("color: #64748B; font-size: 11px;")
                flow.addWidget(empty_lbl)
            for card in group:
                flow.addWidget(
                    CardFaceWidget(
                        card, 58, 82, asset_loader=asset_loader, parent=cards_host
                    )
                )
            v.addWidget(cards_host)
            v.addStretch(1)
            self.columns_layout.addWidget(column)
        self.columns_layout.addStretch(1)

        lines: List[str] = []
        for bid in bids:
            info = db.by_id.get(bid, {})
            name = str(info.get("name", bid))
            occ = bool(info.get("occupies_slot", True))
            bound = _bound_suit_badge(bid, params)
            lines.append(
                f"【{name}】{bound} ({'常规占槽' if occ else '额外不占槽'})\n"
                f"  {info.get('description', '')}"
            )
        self.txt_blessings.setPlainText(
            "\n".join(lines) if lines else "该对手尚未持有任何祝福。"
        )


class BlessingPopup(_DarkDialog):
    """祝福完整原版词条弹窗。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, "✨ 祝福词条")
        self.resize(500, 300)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)
        self.lbl_name = QLabel("")
        self.lbl_name.setStyleSheet(
            "color: #FDE047; font-size: 18px; font-weight: bold;"
        )
        self.lbl_slot = QLabel("")
        self.lbl_slot.setStyleSheet("color: #22D3EE; font-size: 12px;")
        self.lbl_desc = QLabel("")
        self.lbl_desc.setWordWrap(True)
        self.lbl_desc.setStyleSheet(
            "color: #E2E8F0; font-size: 13px; line-height: 1.5;"
        )
        lay.addWidget(self.lbl_name)
        lay.addWidget(self.lbl_slot)
        lay.addWidget(self.lbl_desc, 1)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.hide)
        lay.addWidget(self.btn_close, alignment=Qt.AlignmentFlag.AlignRight)

    def set_blessing(
        self,
        bid: str,
        db: BlessingDB,
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        info = db.by_id.get(bid, {})
        name = str(info.get("name", bid))
        occ = bool(info.get("occupies_slot", True))
        bound = _bound_suit_badge(bid, params or {})
        self.setWindowTitle(f"✨ {name}{bound}")
        self.lbl_name.setText(f"✨ {name}{bound}")
        self.lbl_slot.setText("常规祝福 · 占用 1/4 祝福槽" if occ else "额外祝福 · 不占常规槽")
        self.lbl_desc.setText(str(info.get("description", "（暂无词条描述）")))


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------


class WitchcraftGoWindow(QMainWindow):
    """《终末地 · 巫数乱斗》巫术乱斗Go 1:1 官方风格精装单机客户端。"""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        asset_root: Optional[Path] = None,
        models_dir: Optional[Path] = None,
        initial_difficulty: Optional[str] = None,
        initial_seat_difficulties: Optional[Dict[int, str]] = None,
        initial_mixed_seats: bool = False,
        initial_pool: Optional[str] = None,
        shop_timer: Optional[str] = None,
        initial_shop_timer: Optional[str] = None,
        shop_timer_preset: Optional[str] = None,
        coach_ismcts_sims: int = 36,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(parent)
        self.asset_loader = CapturedAssetLoader(asset_root=asset_root)
        self.models_dir = (
            Path(models_dir) if models_dir is not None else (_ROOT_DIR / "models")
        )
        self.coach_ismcts_sims = max(4, int(coach_ismcts_sims))
        self._rl_net_cache: Dict[str, Tuple[float, ActorCriticNet]] = {}
        self.runtime_notes: List[str] = []
        self._illegal_actions: List[Action] = []
        self._illegal_action_count = 0
        self._action_count = 0
        self._last_captured_summary_round = 0
        self.battle_entries: List[str] = []
        self._settlement_banner_text = ""
        self._settlement_timer = QTimer(self)
        self._settlement_timer.setSingleShot(True)
        self._settlement_timer.timeout.connect(self._maybe_dismiss_settlement_banner)

        self.difficulty = normalize_difficulty_key(initial_difficulty, default="god")
        self.effective_difficulty = self.difficulty
        self.mixed_seats: bool = bool(initial_mixed_seats or initial_seat_difficulties)
        self.seat_difficulties: Dict[int, str] = {
            1: "god",
            2: "master",
            3: "mortal",
        }
        if initial_seat_difficulties:
            for s_k, d_k in initial_seat_difficulties.items():
                if int(s_k) in (1, 2, 3):
                    self.seat_difficulties[int(s_k)] = normalize_difficulty_key(d_k, default="god")
        self.seat_effective_difficulties: Dict[int, str] = {}
        self.seat_persona_labels: Dict[int, str] = {}
        self._last_rl_fallback: bool = False
        self._legacy_pool_entries: List[Tuple[str, Path]] = []
        self.pool_mode = (
            initial_pool if initial_pool in ("full51", "m2", "m1") else "full51"
        )
        self.pool_tiering = "official_r1_r2"
        self.turn_mode = "turn_sync"
        preset_init = shop_timer or initial_shop_timer or shop_timer_preset
        self.shop_timer_preset = (
            preset_init if preset_init in SHOP_TIMER_PRESETS else "strict60"
        )
        self.god_view = False
        self.lock_seed: bool = False
        self.seed_value = (
            random.SystemRandom().randint(1, 9_999_999)
            if seed is None
            else int(seed)
        )
        self.selected_model_path = ""

        self.db = BlessingDB(_DEFAULT_BLESSINGS_PATH)
        self.env: WitchcraftBrawlEnv = WitchcraftBrawlEnv(
            build_rules_config(
                self.pool_mode,
                self.turn_mode,
                self.shop_timer_preset,
                self.pool_tiering,
            ),
            self.db,
        )
        self._bots: Dict[int, Any] = {}
        self._coach: Optional[WitchcraftGoCoach] = None
        self._last_coach_advice: Optional[CoachAdvice] = None
        self.coach_advice: Optional[CoachAdvice] = None
        self._coach_prob_by_action: Dict[Action, float] = {}
        self._coach_option_by_action: Dict[Action, Any] = {}
        self._coach_top_action: Optional[Action] = None
        self._action_rng = random.Random(self.seed_value ^ 0x5F3759DF)
        self.coach_capsule_active = False
        self._selected_change_deck_idx: Optional[int] = None

        # 动态子面板控件引用
        self.opponent_seats: Dict[int, OpponentSeatWidget] = {}
        self.opponent_cards = self.opponent_seats
        self.shop_card_widgets: List[ShopCardWidget] = []
        self.shop_slot_cards = self.shop_card_widgets
        self.shop_buy_buttons: List[PriceButton] = []
        self.shop_lock_buttons: List[QPushButton] = []
        self.pack_card_buttons: List[CardChoiceButton] = []
        self.pack_buttons = self.pack_card_buttons
        self.pack_badges: List[QLabel] = []
        self.pack_card_wrappers: List[QWidget] = []
        self.target_card_buttons: List[CardChoiceButton] = []
        self._target_card_buttons = self.target_card_buttons
        self.target_badges: List[QLabel] = []
        self._last_change_candidates: List[Tuple[int, Card]] = []
        self.effect_buttons: List[QPushButton] = []
        self._effect_buttons = self.effect_buttons
        self.effect_badges: List[QLabel] = []
        self.suit_choice_buttons: List[SuitChoiceCard] = []
        self.enlist_buttons: List[CardChoiceButton] = []
        self.enlist_card_buttons = self.enlist_buttons
        self.enlist_badges: List[QLabel] = []
        self.hand_cards: List[CardFaceWidget] = []
        self.rewind_cards: List[CardFaceWidget] = []
        self.blessing_slot_buttons: List[QPushButton] = []
        self.extra_blessing_buttons: List[QPushButton] = []
        self.shop_player_rows: List[ShopPlayerRow] = []
        self.hand_layout: Optional[QHBoxLayout] = None

        self.setWindowTitle(APP_TITLE)
        self.resize(*DEFAULT_WINDOW_SIZE)
        self.setMinimumSize(*MIN_WINDOW_SIZE)

        self._build_ui()
        self.setStyleSheet(_GLOBAL_QSS)

        # 先确定默认最新 RL 权重（无则空）
        ckpts = discover_rl_checkpoints(self.models_dir)
        self.selected_model_path = str(ckpts[0]) if ckpts else ""

        self._build_dialogs()
        self._connect_signals()
        self.new_game(seed=self.seed_value)

    # ------------------------------------------------------------------
    # 构造：顶栏 / 底栏 / 三页
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("RootWidget")
        self.setCentralWidget(root)
        root_lay = QVBoxLayout(root)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        root_lay.addWidget(self._build_top_bar())
        self.center_stack = QStackedWidget()
        self.center_stack.addWidget(self._build_table_page())
        self.center_stack.addWidget(self._build_shop_page())
        self.center_stack.addWidget(self._build_done_page())
        root_lay.addWidget(self.center_stack, 1)
        root_lay.addWidget(self._build_bottom_bar())

    def _build_top_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(44)
        bar.setStyleSheet(
            "QFrame#TopBar { background-color: #0D1320; "
            "border-bottom: 1px solid #1E293B; }"
        )
        self.top_bar = bar
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(8)

        self.lbl_round_badge = QLabel("第 1 轮 ｜ 扣血 ×1")
        self.lbl_round_badge.setStyleSheet(
            "background-color: #111827; color: #22D3EE; border: 1px solid #1E3A5F; "
            "border-radius: 8px; padding: 4px 10px; font-size: 12px; font-weight: bold;"
        )
        self.lbl_phase_pill = QLabel("牌桌对决")
        self.lbl_phase_pill.setStyleSheet(
            "background-color: #0E2233; color: #22D3EE; border: 1px solid #22D3EE; "
            "border-radius: 10px; padding: 4px 12px; font-size: 12px; font-weight: bold;"
        )
        lay.addWidget(self.lbl_round_badge)
        lay.addWidget(self.lbl_phase_pill)

        self.coach_capsule = QFrame()
        self.coach_capsule.setObjectName("CoachCapsule")
        self.coach_capsule.setMinimumHeight(32)
        self.coach_capsule.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        cap_lay = QHBoxLayout(self.coach_capsule)
        cap_lay.setContentsMargins(10, 2, 6, 2)
        cap_lay.setSpacing(6)
        self.lbl_coach_capsule = QLabel("🧠 巫术乱斗Go · 准备就绪")
        self.lbl_coach_capsule.setMinimumWidth(220)
        self.lbl_coach_capsule.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.btn_coach_detail = QPushButton("详情")
        self.btn_coach_detail.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_coach_detail.setFixedHeight(24)
        self.btn_coach_detail.setStyleSheet(
            "QPushButton { background-color: #111827; color: #22D3EE; "
            "border: 1px solid #1E3A5F; border-radius: 6px; padding: 1px 8px; "
            "font-size: 11px; font-weight: bold; } "
            "QPushButton:hover:enabled { border-color: #22D3EE; }"
        )
        cap_lay.addWidget(self.lbl_coach_capsule, 1)
        cap_lay.addWidget(self.btn_coach_detail)
        # 兼容旧属性名
        self.coach_banner = self.coach_capsule
        self.lbl_coach_headline = self.lbl_coach_capsule
        lay.addSpacing(4)
        lay.addWidget(self.coach_capsule, 1)

        self.lbl_gold_badge = QLabel("🪙 3")
        self.lbl_gold_badge.setStyleSheet(
            "background-color: #1F1300; color: #FACC15; border: 1px solid #FACC15; "
            "border-radius: 9px; padding: 4px 12px; font-size: 16px; font-weight: 900;"
        )
        self.chk_coach = QPushButton("🧠 教练")
        self.chk_coach.setCheckable(True)
        self.chk_coach.setChecked(True)
        self.chk_coach.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_coach.setFixedHeight(30)
        self.btn_replay = QPushButton("📜 复盘")
        self.btn_replay.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_replay.setFixedHeight(30)
        self.btn_settings = QPushButton("⚙ 对局设置")
        self.btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_settings.setFixedHeight(30)
        self.btn_feedback = QPushButton("💬 反馈")
        self.btn_feedback.setToolTip(f"查看项目开源地址与 Bug 反馈指引 ({PROJECT_REPO_URL})")
        self.btn_feedback.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_feedback.setFixedHeight(30)
        self.btn_new_game = QPushButton("新开一局")
        self.btn_new_game.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_new_game.setFixedHeight(30)
        self.btn_new_game.setStyleSheet(
            "QPushButton { background-color: #1D4ED8; color: #FFFFFF; "
            "border: 1px solid #60A5FA; border-radius: 8px; padding: 4px 12px; "
            "font-size: 12px; font-weight: bold; } "
            "QPushButton:hover:enabled { background-color: #2563EB; }"
        )
        for btn in (self.chk_coach, self.btn_replay, self.btn_settings, self.btn_feedback):
            btn.setStyleSheet(
                "QPushButton { background-color: #111827; color: #E2E8F0; "
                "border: 1px solid #334155; border-radius: 8px; padding: 4px 10px; "
                "font-size: 12px; font-weight: bold; } "
                "QPushButton:hover:enabled { border-color: #22D3EE; color: #22D3EE; }"
            )
        lay.addWidget(self.lbl_gold_badge)
        lay.addWidget(self.chk_coach)
        lay.addWidget(self.btn_replay)
        lay.addWidget(self.btn_settings)
        lay.addWidget(self.btn_feedback)
        lay.addWidget(self.btn_new_game)
        return bar

    def _build_bottom_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("BottomBar")
        bar.setFixedHeight(68)
        bar.setStyleSheet(
            "QFrame#BottomBar { background-color: #0D1320; "
            "border-top: 1px solid #1E293B; }"
        )
        self.bottom_bar = bar
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(14)

        carrot_box = QWidget()
        carrot_lay = QHBoxLayout(carrot_box)
        carrot_lay.setContentsMargins(0, 0, 0, 0)
        carrot_lay.setSpacing(8)
        self.lbl_carrot = QLabel("🥕 萝卜点 10/10")
        self.lbl_carrot.setStyleSheet(
            "color: #FDBA74; font-size: 13px; font-weight: bold;"
        )
        self.carrot_pips = CarrotPipsWidget(
            count=10, block_w=12, block_h=18, spacing=3
        )
        self.carrot_pips.setToolTip("萝卜点（血量）：橙色为剩余，灰色为已损失")
        carrot_lay.addWidget(self.lbl_carrot)
        carrot_lay.addWidget(self.carrot_pips)
        lay.addWidget(carrot_box)

        bless_box = QWidget()
        bless_lay = QHBoxLayout(bless_box)
        bless_lay.setContentsMargins(0, 0, 0, 0)
        bless_lay.setSpacing(5)
        self.lbl_blessings = QLabel("✨ 巫术祝福 0/4")
        self.lbl_blessings.setStyleSheet(
            "color: #FDE047; font-size: 13px; font-weight: bold;"
        )
        bless_lay.addWidget(self.lbl_blessings)
        for i in range(4):
            btn = QPushButton("＋")
            btn.setFixedSize(46, 36)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setProperty("blessing_id", "")
            self.blessing_slot_buttons.append(btn)
            bless_lay.addWidget(btn)
        self.extra_blessings_host = QWidget()
        self.extra_blessings_layout = QHBoxLayout(self.extra_blessings_host)
        self.extra_blessings_layout.setContentsMargins(0, 0, 0, 0)
        self.extra_blessings_layout.setSpacing(4)
        bless_lay.addWidget(self.extra_blessings_host)
        lay.addWidget(bless_box)

        lay.addStretch(1)

        self.btn_deck = QPushButton("🃏 牌库 10 张")
        self.btn_deck.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_deck.setFixedHeight(36)
        self.btn_battle_report = QPushButton("📜 战报")
        self.btn_battle_report.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_battle_report.setFixedHeight(36)
        for btn in (self.btn_deck, self.btn_battle_report):
            btn.setStyleSheet(
                "QPushButton { background-color: #111827; color: #E2E8F0; "
                "border: 1px solid #334155; border-radius: 9px; padding: 4px 14px; "
                "font-size: 13px; font-weight: bold; } "
                "QPushButton:hover:enabled { border-color: #22D3EE; color: #22D3EE; }"
            )
        lay.addWidget(self.btn_deck)
        lay.addWidget(self.btn_battle_report)
        return bar

    def _build_table_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(8)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        for seat in (1, 2, 3):
            self.opponent_seats[seat] = OpponentSeatWidget(seat)
        self.center_disc = CenterDiscWidget()
        self.settlement_card = RoundSettlementCard()
        self.table_coach_card = CoachReasonCard(
            compact=False, on_detail=self.open_coach_detail
        )
        self.table_coach_card.setFixedWidth(308)
        self.table_coach_card.setMinimumHeight(112)
        self.table_coach_card.setMaximumHeight(215)
        grid.addWidget(
            self.settlement_card,
            0,
            0,
            alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
        )
        grid.addWidget(
            self.opponent_seats[2],
            0,
            1,
            alignment=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
        )
        grid.addWidget(
            self.table_coach_card,
            0,
            2,
            alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
        )
        grid.addWidget(
            self.opponent_seats[1],
            1,
            0,
            alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        grid.addWidget(self.center_disc, 1, 1)
        grid.addWidget(
            self.opponent_seats[3],
            1,
            2,
            alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        self.table_bottom = self._build_table_bottom()
        grid.addWidget(self.table_bottom, 2, 0, 1, 3)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(2, 1)
        grid.setRowStretch(1, 1)
        outer.addLayout(grid, 1)
        return page

    def _build_table_bottom(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("TableBottom")
        panel.setStyleSheet(
            "QFrame#TableBottom { background-color: #0D1320; "
            "border: 1px solid #1E293B; border-radius: 14px; }"
        )
        panel.setMinimumHeight(226)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(4)
        self.table_action_stack = QStackedWidget()
        self.action_stack = self.table_action_stack
        self.table_action_stack.addWidget(self._build_table_main_actions())
        self.table_action_stack.addWidget(self._build_rewind_overlay())
        self.table_action_stack.addWidget(self._build_enlist_overlay())
        lay.addWidget(self.table_action_stack)

        # 软A 计算提示迁至屏幕下方手牌区底部
        self.lbl_soft_ace = QLabel("软A 提示：A 自动按 1/11 最优")
        self.lbl_soft_ace.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_soft_ace.setStyleSheet(
            "color: #64748B; font-size: 11px; font-weight: 600; border: none;"
        )
        self.center_disc.lbl_soft_ace = self.lbl_soft_ace
        lay.addWidget(self.lbl_soft_ace)
        return panel

    def _build_table_main_actions(self) -> QWidget:
        page = QWidget()
        h = QHBoxLayout(page)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)

        self.btn_stand = ActionButton("停牌\nSTAND")
        self.btn_stand.setFixedSize(150, 84)
        self.btn_stand.setCursor(Qt.CursorShape.PointingHandCursor)
        h.addWidget(self.btn_stand, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.hand_scroll = QScrollArea()
        self.hand_scroll.setWidgetResizable(True)
        self.hand_scroll.setFixedHeight(136)
        self.hand_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.hand_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.hand_scroll.setStyleSheet(
            "QScrollArea { border: none; background: transparent; }"
        )
        self.hand_container = QWidget()
        self.hand_container.setStyleSheet("background: transparent;")
        self.hand_layout = QHBoxLayout(self.hand_container)
        self.hand_layout.setContentsMargins(4, 2, 4, 2)
        self.hand_layout.setSpacing(8)
        self.hand_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hand_flow = self.hand_layout
        self.hand_scroll.setWidget(self.hand_container)
        h.addWidget(self.hand_scroll, 1)

        h.addWidget(
            self._build_topdeck_preview(), alignment=Qt.AlignmentFlag.AlignVCenter
        )

        # 抽牌区右侧：实时爆牌率置顶于抽牌按钮正上方（贴合官方 UI）
        draw_col = QWidget()
        draw_v = QVBoxLayout(draw_col)
        draw_v.setContentsMargins(0, 0, 0, 0)
        draw_v.setSpacing(5)
        draw_v.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_draw_bust_rate = QLabel("💥 爆牌率 0%")
        self.lbl_draw_bust_rate.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_draw_bust_rate.setFixedWidth(150)
        self.lbl_draw_bust_rate.setStyleSheet(
            "background-color: #0B1F17; color: #4ADE80; border: 1px solid #166534; "
            "border-radius: 7px; padding: 3px 6px; font-size: 12px; font-weight: 900;"
        )
        draw_v.addWidget(self.lbl_draw_bust_rate)
        self.btn_draw = ActionButton("抽牌\nDRAW")
        self.btn_draw.setFixedSize(150, 84)
        self.btn_draw.setCursor(Qt.CursorShape.PointingHandCursor)
        draw_v.addWidget(self.btn_draw)
        h.addWidget(draw_col, alignment=Qt.AlignmentFlag.AlignVCenter)
        return page

    def _build_topdeck_preview(self) -> QWidget:
        host = QWidget()
        host.setFixedWidth(182)
        v = QVBoxLayout(host)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        v.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.topdeck_back_frame = QFrame()
        self.topdeck_back_frame.setFixedSize(72, 100)
        self.topdeck_back_frame.setStyleSheet(
            "QFrame { background-color: #111827; border: 2px solid #2563EB; "
            "border-radius: 9px; }"
        )
        self.topdeck_back_img_label = QLabel(self.topdeck_back_frame)
        self.topdeck_back_img_label.setGeometry(2, 2, 68, 96)
        self.topdeck_back_img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.topdeck_back_img_label.setStyleSheet(
            "color: #93C5FD; font-size: 12px; font-weight: bold; "
            "background: transparent; border: none;"
        )
        self.topdeck_back_img_label.setWordWrap(True)
        self.lbl_topdeck_count = QLabel("0 张", self.topdeck_back_frame)
        self.lbl_topdeck_count.setStyleSheet(
            "background-color: #0B0F17; color: #22D3EE; border: 1px solid #22D3EE; "
            "border-radius: 8px; padding: 1px 5px; font-size: 10px; font-weight: bold;"
        )
        self.lbl_topdeck_count.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
        )
        self.lbl_topdeck_count.adjustSize()
        self.lbl_topdeck_count.move(72 - self.lbl_topdeck_count.width() - 2, 2)
        self.lbl_topdeck_count.raise_()
        self.topdeck_back_frame.setToolTip("牌堆顶牌背预览（官方 5 种牌背）")
        v.addWidget(self.topdeck_back_frame, alignment=Qt.AlignmentFlag.AlignCenter)

        self.lbl_topdeck_reason = QLabel("普通蓝背 (0张)")
        self.lbl_topdeck_reason.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_topdeck_reason.setWordWrap(True)
        self.lbl_topdeck_reason.setFixedWidth(182)
        self.lbl_topdeck_reason.setStyleSheet(
            "color: #BAE6FD; font-size: 10px; font-weight: bold; border: none;"
        )
        v.addWidget(self.lbl_topdeck_reason)
        return host

    def _build_rewind_overlay(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(8, 4, 8, 4)
        v.setSpacing(6)
        self.lbl_rewind_hint = QLabel("抽到回溯牌，请选择保留或弃置：")
        self.lbl_rewind_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_rewind_hint.setStyleSheet(
            "color: #FDE047; font-size: 13px; font-weight: bold; border: none;"
        )
        v.addWidget(self.lbl_rewind_hint)
        body = QHBoxLayout()
        body.setSpacing(16)
        self.rewind_card_holder = QWidget()
        self.rewind_card_layout = QHBoxLayout(self.rewind_card_holder)
        self.rewind_card_layout.setContentsMargins(0, 0, 0, 0)
        self.rewind_card_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        body.addWidget(self.rewind_card_holder, alignment=Qt.AlignmentFlag.AlignCenter)
        btn_col = QVBoxLayout()
        btn_col.setSpacing(8)
        self.btn_rewind_keep = ActionButton("保留此牌")
        self.btn_rewind_keep.setMinimumSize(176, 58)
        self.btn_rewind_keep.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rewind_discard = ActionButton("弃置回溯")
        self.btn_rewind_discard.setMinimumSize(176, 58)
        self.btn_rewind_discard.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_col.addWidget(self.btn_rewind_keep)
        btn_col.addWidget(self.btn_rewind_discard)
        btn_col.addStretch(1)
        body.addLayout(btn_col)
        body.addStretch(1)
        v.addLayout(body)
        return page

    def _build_enlist_overlay(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(8, 4, 8, 4)
        v.setSpacing(4)
        self.lbl_enlist_title = QLabel("入伍检查：从 3 张牌中选择 1 张")
        self.lbl_enlist_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_enlist_title.setStyleSheet(
            "color: #FDE047; font-size: 13px; font-weight: bold; border: none;"
        )
        v.addWidget(self.lbl_enlist_title)
        self.enlist_cards_host = QWidget()
        self.enlist_cards_layout = QHBoxLayout(self.enlist_cards_host)
        self.enlist_cards_layout.setContentsMargins(0, 0, 0, 0)
        self.enlist_cards_layout.setSpacing(20)
        self.enlist_cards_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(self.enlist_cards_host, 1)
        return page

    def _build_shop_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(10)

        # 左侧窄栏（固定宽 185px）
        sidebar = QFrame()
        sidebar.setObjectName("ShopSidebar")
        sidebar.setFixedWidth(185)
        sidebar.setStyleSheet(
            "QFrame#ShopSidebar { background-color: #0D1320; "
            "border: 1px solid #1E293B; border-radius: 12px; }"
        )
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(9, 9, 9, 9)
        side.setSpacing(6)
        lbl_players = QLabel("对局玩家")
        lbl_players.setStyleSheet(
            "color: #94A3B8; font-size: 11px; font-weight: bold;"
        )
        side.addWidget(lbl_players)
        for seat in range(4):
            row = ShopPlayerRow(seat)
            self.shop_player_rows.append(row)
            side.addWidget(row)
        side.addSpacing(4)

        limit_card = QFrame()
        limit_card.setStyleSheet(
            "QFrame { background-color: #111827; border: 1px solid #1E3A5F; "
            "border-radius: 9px; }"
        )
        lc = QVBoxLayout(limit_card)
        lc.setContentsMargins(8, 6, 8, 6)
        lc.setSpacing(0)
        lbl_lc = QLabel("点数上限")
        lbl_lc.setStyleSheet(
            "color: #94A3B8; font-size: 11px; font-weight: bold; border: none;"
        )
        self.lbl_shop_limit = QLabel("21")
        self.lbl_shop_limit.setStyleSheet(
            "color: #22D3EE; font-size: 32px; font-weight: 900; border: none;"
        )
        lc.addWidget(lbl_lc)
        lc.addWidget(self.lbl_shop_limit)
        side.addWidget(limit_card)

        extra_card = QFrame()
        extra_card.setStyleSheet(
            "QFrame { background-color: #111827; border: 1px solid #1E293B; "
            "border-radius: 9px; }"
        )
        ec = QVBoxLayout(extra_card)
        ec.setContentsMargins(8, 6, 8, 6)
        ec.setSpacing(0)
        lbl_ec = QLabel("额外点数")
        lbl_ec.setStyleSheet(
            "color: #94A3B8; font-size: 11px; font-weight: bold; border: none;"
        )
        self.lbl_shop_extra = QLabel("0")
        self.lbl_shop_extra.setStyleSheet(
            "color: #F8FAFC; font-size: 26px; font-weight: 900; border: none;"
        )
        ec.addWidget(lbl_ec)
        ec.addWidget(self.lbl_shop_extra)
        side.addWidget(extra_card)
        side.addStretch(1)
        self.lbl_shop_deck_summary = QLabel("🃏 牌库 10 张")
        self.lbl_shop_deck_summary.setStyleSheet(
            "color: #BAE6FD; font-size: 11px; font-weight: bold;"
        )
        side.addWidget(self.lbl_shop_deck_summary)
        self.shop_sidebar = sidebar
        lay.addWidget(sidebar)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(8)
        rl.addWidget(self._build_shop_header())
        self.shop_coach_card = CoachReasonCard(
            compact=True, on_detail=self.open_coach_detail
        )
        self.shop_coach_card.setFixedHeight(88)
        self.shop_coach_card.setMinimumWidth(460)
        rl.addWidget(self.shop_coach_card)
        self.shop_stack = QStackedWidget()
        self.shop_stack.addWidget(self._build_shop_shelf())
        self.shop_stack.addWidget(self._build_pack_subpage())
        self.shop_stack.addWidget(self._build_change_subpage())
        self.shop_stack.addWidget(self._build_suit_subpage())
        rl.addWidget(self.shop_stack, 1)
        lay.addWidget(right, 1)
        return page

    def _build_shop_header(self) -> QWidget:
        header = QFrame()
        header.setObjectName("ShopHeader")
        header.setFixedHeight(52)
        header.setStyleSheet(
            "QFrame#ShopHeader { background-color: #0D1320; "
            "border: 1px solid #1E293B; border-radius: 12px; }"
        )
        h = QHBoxLayout(header)
        h.setContentsMargins(12, 6, 12, 6)
        h.setSpacing(10)
        self.lbl_shop_title = QLabel("[ 巫术商店 · 消耗巫术金块选购 ]")
        self.lbl_shop_title.setStyleSheet(
            "color: #22D3EE; font-size: 15px; font-weight: 900;"
        )
        self.lbl_shop_timer = QLabel("⏱ 60.0s")
        self.lbl_shop_timer.setStyleSheet(
            "background-color: #1F1300; color: #FACC15; border: 1px solid #FACC15; "
            "border-radius: 8px; padding: 3px 9px; font-size: 13px; font-weight: bold;"
        )
        self.lbl_shop_actions = QLabel("剩余动作 18")
        self.lbl_shop_actions.setStyleSheet(
            "color: #94A3B8; font-size: 11px; font-weight: bold;"
        )
        self.lbl_shop_first_buy = QLabel("🎉 本轮首买常规祝福 -50%")
        self.lbl_shop_first_buy.setStyleSheet(
            "background-color: #052E16; color: #86EFAC; border: 1px solid #22C55E; "
            "border-radius: 8px; padding: 3px 9px; font-size: 11px; font-weight: bold;"
        )
        self.lbl_shop_first_buy.hide()
        h.addWidget(self.lbl_shop_title)
        h.addWidget(self.lbl_shop_timer)
        h.addWidget(self.lbl_shop_actions)
        h.addWidget(self.lbl_shop_first_buy)
        h.addStretch(1)
        self.btn_shop_refresh = ActionButton("刷新 (¥0)")
        self.btn_shop_refresh.setMinimumSize(118, 36)
        self.btn_shop_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_shop_finish = ActionButton("结束购买 →")
        self.btn_shop_finish.setMinimumSize(126, 36)
        self.btn_shop_finish.setCursor(Qt.CursorShape.PointingHandCursor)
        h.addWidget(self.btn_shop_refresh)
        h.addWidget(self.btn_shop_finish)
        return header

    def _build_shop_shelf(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.shelf_host = QWidget()
        self.shelf_grid = QGridLayout(self.shelf_host)
        self.shelf_grid.setContentsMargins(0, 4, 0, 4)
        self.shelf_grid.setHorizontalSpacing(8)
        for col in range(7):
            self.shelf_grid.setColumnStretch(col, 1)
        self.shelf_grid.setRowStretch(0, 1)
        for idx in range(5):
            card = ShopCardWidget(idx)
            self.shop_card_widgets.append(card)
            self.shop_buy_buttons.append(card.btn_buy)
            self.shop_lock_buttons.append(card.btn_lock)
        v.addWidget(self.shelf_host, 1)
        return page

    def _build_pack_subpage(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(8)
        top = QHBoxLayout()
        self.lbl_pack_title = QLabel("打开卡包：选择 1 张加入牌库，或跳过")
        self.lbl_pack_title.setStyleSheet(
            "color: #22D3EE; font-size: 15px; font-weight: bold;"
        )
        self.btn_pack_skip = ActionButton("跳过")
        self.btn_pack_skip.setMinimumSize(104, 36)
        self.btn_pack_skip.setCursor(Qt.CursorShape.PointingHandCursor)
        top.addWidget(self.lbl_pack_title)
        top.addStretch(1)
        top.addWidget(self.btn_pack_skip)
        v.addLayout(top)
        self.pack_cards_host = QWidget()
        self.pack_cards_layout = QHBoxLayout(self.pack_cards_host)
        self.pack_cards_layout.setContentsMargins(0, 20, 0, 0)
        self.pack_cards_layout.setSpacing(34)
        self.pack_cards_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(self.pack_cards_host, 1)
        return page

    def _build_change_subpage(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(8)
        top = QHBoxLayout()
        self.lbl_change_title = QLabel("变化卡：先选目标牌，再选变化效果")
        self.lbl_change_title.setStyleSheet(
            "color: #22D3EE; font-size: 15px; font-weight: bold;"
        )
        self.btn_change_skip = ActionButton("放弃")
        self.btn_change_skip.setMinimumSize(104, 36)
        self.btn_change_skip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_target_skip = self.btn_change_skip
        self.btn_effect_skip = self.btn_change_skip
        top.addWidget(self.lbl_change_title)
        top.addStretch(1)
        top.addWidget(self.btn_change_skip)
        v.addLayout(top)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.effects_panel = QFrame()
        self.effects_panel.setFixedWidth(238)
        self.effects_panel.setStyleSheet(
            "QFrame { background-color: #0D1320; border: 1px solid #1E293B; "
            "border-radius: 12px; }"
        )
        ep = QVBoxLayout(self.effects_panel)
        ep.setContentsMargins(9, 9, 9, 9)
        ep.setSpacing(7)
        self.lbl_effects_title = QLabel("预抽变化效果（4 选 1）")
        self.lbl_effects_title.setStyleSheet(
            "color: #FDE047; font-size: 12px; font-weight: bold; border: none;"
        )
        ep.addWidget(self.lbl_effects_title)
        for idx in range(4):
            btn = QPushButton("—")
            btn.setMinimumHeight(58)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background-color: #111827; color: #E2E8F0; "
                "border: 1px solid #334155; border-radius: 9px; padding: 4px 8px; "
                "font-size: 12px; font-weight: bold; } "
                "QPushButton:hover:enabled { border-color: #FACC15; color: #FACC15; } "
                "QPushButton:disabled { color: #64748B; border-color: #1E293B; "
                "background-color: #0B0F17; }"
            )
            self.effect_buttons.append(btn)
            ep.addWidget(btn)
        ep.addStretch(1)
        body.addWidget(self.effects_panel)

        self.change_cards_host = QWidget()
        self.change_cards_layout = QVBoxLayout(self.change_cards_host)
        self.change_cards_layout.setContentsMargins(0, 0, 0, 0)
        self.change_cards_layout.setSpacing(6)
        self.change_top_layout = QHBoxLayout()
        self.change_top_layout.setSpacing(8)
        self.change_top_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.change_bottom_layout = QHBoxLayout()
        self.change_bottom_layout.setSpacing(8)
        self.change_bottom_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.change_cards_layout.addStretch(1)
        self.change_cards_layout.addLayout(self.change_top_layout)
        self.change_cards_layout.addLayout(self.change_bottom_layout)
        self.change_cards_layout.addStretch(1)
        body.addWidget(self.change_cards_host, 1)
        v.addLayout(body, 1)
        self._effect_buttons = self.effect_buttons
        return page

    def _build_suit_subpage(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(8)
        self.lbl_suit_title = QLabel("选择主花色")
        self.lbl_suit_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_suit_title.setStyleSheet(
            "color: #22D3EE; font-size: 17px; font-weight: bold;"
        )
        self.lbl_suit_hint = QLabel("")
        self.lbl_suit_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_suit_hint.setWordWrap(True)
        self.lbl_suit_hint.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        v.addWidget(self.lbl_suit_title)
        v.addWidget(self.lbl_suit_hint)
        cards_row = QHBoxLayout()
        cards_row.setSpacing(18)
        cards_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for suit in CHOOSE_SUIT_ORDER:
            card = SuitChoiceCard(suit)
            self.suit_choice_buttons.append(card)
            cards_row.addWidget(card)
        v.addLayout(cards_row)
        v.addStretch(1)
        return page

    def _build_done_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(28, 20, 28, 20)
        v.setSpacing(12)
        self.lbl_done_banner = QLabel("🏆 对局结束")
        self.lbl_done_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_done_banner.setStyleSheet(
            "color: #FACC15; font-size: 26px; font-weight: 900;"
        )
        v.addWidget(self.lbl_done_banner)
        self.done_table = QTableWidget(0, 6)
        self.done_table.setHorizontalHeaderLabels(
            ["排名", "玩家", "萝卜", "金块", "祝福", "终局奖励"]
        )
        self.done_table.verticalHeader().setVisible(False)
        self.done_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.done_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.done_table.setSelectionMode(
            QTableWidget.SelectionMode.NoSelection
        )
        v.addWidget(self.done_table, 1)
        self.btn_play_again = ActionButton("再来一局")
        self.btn_play_again.setFixedSize(170, 48)
        self.btn_play_again.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_play_again.setStyleSheet(
            "QPushButton { background-color: #1D4ED8; color: #FFFFFF; "
            "border: 2px solid #60A5FA; border-radius: 12px; font-size: 16px; "
            "font-weight: 900; } "
            "QPushButton:hover:enabled { background-color: #2563EB; }"
        )
        v.addWidget(self.btn_play_again, alignment=Qt.AlignmentFlag.AlignCenter)
        return page

    # ------------------------------------------------------------------
    # 弹窗构造与信号连接
    # ------------------------------------------------------------------

    def _build_dialogs(self) -> None:
        self.settings_dialog = SettingsDialog(self)
        self.settings_dialog.refresh_models(
            discover_rl_checkpoints(self.models_dir), self.selected_model_path
        )
        self.settings_dialog.sync_from_window()
        self.settings_dialog.hide()
        # 便捷别名：外部脚本/测试可直接从窗口访问设置弹窗控件
        self.combo_difficulty = self.settings_dialog.combo_difficulty
        self.combo_rl_model = self.settings_dialog.combo_rl_model
        self.btn_refresh_models = self.settings_dialog.btn_refresh_models
        self.combo_shop_timer = self.settings_dialog.combo_shop_timer
        self.combo_pool = self.settings_dialog.combo_pool
        self.combo_pool_tiering = self.settings_dialog.combo_pool_tiering
        self.combo_turn_mode = self.settings_dialog.combo_turn_mode
        self.combo_mode = self.settings_dialog.combo_turn_mode
        self.chk_god_view = self.settings_dialog.chk_god_view
        self.seed_spin = self.settings_dialog.seed_spin
        self.btn_random_seed = self.settings_dialog.btn_random_seed
        self.chk_lock_seed = self.settings_dialog.chk_lock_seed

        self.coach_detail_dialog = CoachDetailDialog(self)
        self.coach_detail_dialog.hide()
        self.deck_dialog = DeckDialog(self)
        self.deck_dialog.hide()
        self.battle_report_dialog = BattleReportDialog(self)
        self.battle_report_dialog.hide()
        self.opponent_dialog = OpponentInspectDialog(self)
        self.opponent_dialog.hide()
        self.blessing_dialog = BlessingPopup(self)
        self.blessing_dialog.hide()
        self.feedback_dialog = FeedbackDialog(self)
        self.feedback_dialog.hide()

    def _connect_signals(self) -> None:
        self.chk_coach.toggled.connect(self._on_coach_toggled)
        self.btn_replay.clicked.connect(self.open_battle_report)
        self.btn_settings.clicked.connect(self.open_settings)
        self.btn_feedback.clicked.connect(self.open_feedback)
        self.btn_new_game.clicked.connect(lambda: self.new_game())
        self.btn_coach_detail.clicked.connect(self.open_coach_detail)
        self.btn_deck.clicked.connect(self.open_deck_dialog)
        self.btn_battle_report.clicked.connect(self.open_battle_report)
        self.btn_play_again.clicked.connect(lambda: self.new_game())

        self.btn_draw.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.DRAW))
        )
        self.btn_stand.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.STAND))
        )
        self.btn_rewind_keep.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.REWIND_KEEP))
        )
        self.btn_rewind_discard.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.REWIND_DISCARD))
        )
        self.btn_shop_refresh.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.REFRESH))
        )
        self.btn_shop_finish.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.FINISH_SHOP))
        )
        self.btn_pack_skip.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.PACK_SKIP))
        )
        self.btn_change_skip.clicked.connect(self._on_change_skip_clicked)
        for idx, card in enumerate(self.shop_card_widgets):
            card.btn_buy.clicked.connect(
                lambda _checked=False, i=idx: self.submit_human_action(
                    Action(ActionType.BUY_SLOT, i)
                )
            )
            card.btn_lock.clicked.connect(
                lambda _checked=False, i=idx: self.submit_human_action(
                    Action(ActionType.TOGGLE_LOCK, i)
                )
            )
        for seat, widget in self.opponent_seats.items():
            widget.btn_inspect.clicked.connect(
                lambda _checked=False, s=seat: self.open_opponent_inspect(s)
            )
        for btn in self.blessing_slot_buttons:
            btn.clicked.connect(lambda _checked=False, b=btn: self._on_slot_blessing_clicked(b))
        for idx, btn in enumerate(self.effect_buttons):
            btn.clicked.connect(
                lambda _checked=False, i=idx: self._on_effect_clicked(i)
            )
        for idx, card in enumerate(self.suit_choice_buttons):
            card.clicked.connect(
                lambda _checked=False, i=idx: self.submit_human_action(
                    Action(ActionType.CHOOSE_SUIT, i)
                )
            )

        # 设置弹窗信号
        dlg = self.settings_dialog
        dlg.combo_difficulty.currentIndexChanged.connect(self._on_dlg_difficulty_changed)
        dlg.chk_mixed_seats.toggled.connect(self._on_dlg_mixed_seats_toggled)
        dlg.btn_preset_mixed.clicked.connect(
            lambda: self.set_seat_difficulties({1: "god", 2: "master", 3: "mortal"}, enable_mixed=True)
        )
        dlg.btn_preset_fun.clicked.connect(
            lambda: self.set_seat_difficulties({1: "master", 2: "mortal", 3: "cat"}, enable_mixed=True)
        )
        for s_idx, cb in dlg.seat_difficulty_combos.items():
            cb.currentIndexChanged.connect(
                lambda _i=0, s=s_idx: self._on_dlg_seat_difficulty_changed(s)
            )
        dlg.combo_rl_model.currentIndexChanged.connect(self._on_dlg_model_changed)
        dlg.btn_refresh_models.clicked.connect(self._refresh_rl_models_into_dialog)
        dlg.combo_shop_timer.currentIndexChanged.connect(self._on_dlg_timer_changed)
        dlg.combo_pool.currentIndexChanged.connect(self._on_dlg_pool_changed)
        dlg.combo_pool_tiering.currentIndexChanged.connect(
            self._on_dlg_pool_tiering_changed
        )
        dlg.combo_turn_mode.currentIndexChanged.connect(self._on_dlg_turn_mode_changed)
        dlg.chk_god_view.toggled.connect(self._on_dlg_god_view_toggled)
        dlg.btn_random_seed.clicked.connect(
            lambda: dlg.seed_spin.setValue(
                random.SystemRandom().randint(1, 9_999_999)
            )
        )
        dlg.seed_spin.valueChanged.connect(self._on_dlg_seed_changed)
        dlg.chk_lock_seed.toggled.connect(self._on_dlg_lock_seed_toggled)
        dlg.btn_apply.clicked.connect(self._on_dlg_apply)
        dlg.btn_new_game.clicked.connect(self._on_dlg_new_game_clicked)

    def _on_slot_blessing_clicked(self, btn: QPushButton) -> None:
        bid = str(btn.property("blessing_id") or "")
        if bid:
            self.show_blessing(bid, self._current_blessing_params())

    def _current_blessing_params(self) -> Dict[str, Any]:
        try:
            return dict(self.env.state.players[0].blessing_params)
        except Exception:
            return {}

    def _on_change_skip_clicked(self) -> None:
        if self.env.current_actor() != 0:
            return
        self._selected_change_deck_idx = None
        p0 = self.env.state.players[0]
        if p0.pending_choice is None:
            return
        if p0.pending_choice.kind == "SHOP_TARGET":
            self.submit_human_action(Action(ActionType.SELECT_CARD_SKIP))
        elif p0.pending_choice.kind == "SHOP_CHANGE_EFFECT":
            self.submit_human_action(Action(ActionType.CHANGE_EFFECT_SKIP))

    def _on_target_card_clicked(self, deck_idx: int) -> None:
        """变化卡阶段 1：本地暂选/切换/取消目标牌，绝不提前提交 env。"""
        if self.env.current_actor() != 0:
            return
        p0 = self.env.state.players[0]
        if p0.pending_choice is None or p0.pending_choice.kind != "SHOP_TARGET":
            return
        idx = int(deck_idx)
        if self._selected_change_deck_idx == idx:
            self._selected_change_deck_idx = None
        else:
            self._selected_change_deck_idx = idx
        self.refresh_ui()

    def _preview_change_effect_advice(
        self, deck_idx: int
    ) -> Optional[CoachAdvice]:
        """在深拷贝环境上临时走一步 SELECT_CARD，获取当前暂选牌的 4 效果建议。"""
        if self._coach is None:
            return None
        try:
            preview_env = copy.deepcopy(self.env)
            preview_env.step(
                0, Action(ActionType.SELECT_CARD, int(deck_idx))
            )
            p0 = preview_env.state.players[0]
            if (
                p0.pending_choice is None
                or p0.pending_choice.kind != "SHOP_CHANGE_EFFECT"
            ):
                return None
            obs = preview_env.observe(
                0, mode="oracle" if self.god_view else "public"
            )
            legal = preview_env.legal_actions(0)
            if not legal:
                return None
            return self._coach.advise(obs, legal)
        except Exception:
            return None

    def _on_effect_clicked(self, eff_idx: int) -> None:
        """点击左侧效果：先真实提交 SELECT_CARD，再原子提交 CHANGE_EFFECT_PICK。"""
        if self.env.current_actor() != 0:
            return
        p0 = self.env.state.players[0]
        pending = p0.pending_choice
        if pending is None:
            return
        if pending.kind == "SHOP_TARGET":
            deck_idx = self._selected_change_deck_idx
            if deck_idx is None:
                return
            if not self.submit_human_action(
                Action(ActionType.SELECT_CARD, int(deck_idx))
            ):
                return
            p0 = self.env.state.players[0]
            pending = p0.pending_choice
            if pending is None or pending.kind != "SHOP_CHANGE_EFFECT":
                self._selected_change_deck_idx = None
                self.refresh_ui()
                return
            self._selected_change_deck_idx = None
            self.submit_human_action(
                Action(ActionType.CHANGE_EFFECT_PICK, int(eff_idx))
            )
            return
        if pending.kind == "SHOP_CHANGE_EFFECT":
            self._selected_change_deck_idx = None
            self.submit_human_action(
                Action(ActionType.CHANGE_EFFECT_PICK, int(eff_idx))
            )

    # ------------------------------------------------------------------
    # 弹窗与设置交互
    # ------------------------------------------------------------------

    def open_settings(self) -> None:
        self._refresh_rl_models_into_dialog()
        self.settings_dialog.sync_from_window()
        self.settings_dialog.show()
        self.settings_dialog.raise_()

    def open_coach_detail(self) -> None:
        advice = self._last_coach_advice
        if advice is None and self.chk_coach.isChecked() and not self.env.state.done:
            try:
                obs = self.env.observe(
                    0, mode="oracle" if self.god_view else "public"
                )
            except Exception:
                obs = None
            if obs is not None and self.env.current_actor() == 0:
                advice = self._last_coach_advice
        self.coach_detail_dialog.set_advice(advice)
        self.coach_detail_dialog.show()
        self.coach_detail_dialog.raise_()

    def open_deck_dialog(self) -> None:
        obs = self.env.observe(
            0, mode="oracle" if self.god_view else "public"
        )
        self.deck_dialog.set_deck(
            list(obs.deck_cards), self.asset_loader, title_prefix="己方牌库"
        )
        self.deck_dialog.show()
        self.deck_dialog.raise_()

    def open_battle_report(self) -> None:
        self.battle_report_dialog.set_entries(self.battle_entries)
        self.battle_report_dialog.show()
        self.battle_report_dialog.raise_()

    def open_feedback(self) -> None:
        self.feedback_dialog.set_replay_getter(lambda: "\n\n".join(self.battle_entries))
        self.feedback_dialog.show()
        self.feedback_dialog.raise_()

    def open_opponent_inspect(self, seat: int) -> None:
        obs = self.env.observe(
            0, mode="oracle" if self.god_view else "public"
        )
        ov = next((o for o in obs.opponents if o.seat == int(seat)), None)
        self.opponent_dialog.set_view(
            int(seat),
            ov,
            self.db,
            self.env,
            self.god_view,
            self.asset_loader,
        )
        self.opponent_dialog.show()
        self.opponent_dialog.raise_()

    def show_blessing(
        self, bid: str, params: Optional[Dict[str, Any]] = None
    ) -> None:
        if not bid:
            return
        self.blessing_dialog.set_blessing(bid, self.db, params)
        self.blessing_dialog.show()
        self.blessing_dialog.raise_()

    def _refresh_rl_models_into_dialog(self) -> None:
        ckpts = discover_rl_checkpoints(self.models_dir)
        prev = self.selected_model_path
        self.settings_dialog.refresh_models(ckpts, prev)
        chosen = str(self.settings_dialog.combo_rl_model.currentData() or "")
        if chosen != self.selected_model_path:
            self.selected_model_path = chosen
            # 模型列表刷新时同步机器人/教练
            self._rebuild_bots()
            self._sync_coach()
            self.refresh_ui()
        self.settings_dialog.sync_from_window()

    def _on_dlg_difficulty_changed(self) -> None:
        key = str(self.settings_dialog.combo_difficulty.currentData() or "god")
        self.set_difficulty(key, sync_dialog=False)
        self.settings_dialog.sync_from_window()

    def _on_dlg_mixed_seats_toggled(self, checked: bool) -> None:
        self.mixed_seats = bool(checked)
        if self.mixed_seats:
            for s_idx, cb in self.settings_dialog.seat_difficulty_combos.items():
                self.seat_difficulties[s_idx] = normalize_difficulty_key(
                    str(cb.currentData() or self.seat_difficulties.get(s_idx, "god")),
                    default="god",
                )
        self._rebuild_bots()
        self.settings_dialog.sync_from_window()
        self.refresh_ui()

    def _on_dlg_seat_difficulty_changed(self, seat: int) -> None:
        cb = self.settings_dialog.seat_difficulty_combos.get(seat)
        if cb is None:
            return
        self.seat_difficulties[int(seat)] = normalize_difficulty_key(
            str(cb.currentData() or "god"), default="god"
        )
        self.mixed_seats = True
        self._rebuild_bots()
        self.settings_dialog.sync_from_window()
        self.refresh_ui()

    def _on_dlg_model_changed(self) -> None:
        path = str(self.settings_dialog.combo_rl_model.currentData() or "")
        self.set_model_path(path, sync_dialog=False)
        self.settings_dialog.sync_from_window()

    def _on_dlg_timer_changed(self) -> None:
        key = str(self.settings_dialog.combo_shop_timer.currentData() or "strict60")
        self.set_shop_timer(key, sync_dialog=False)
        self.settings_dialog.sync_from_window()

    def _on_dlg_pool_changed(self) -> None:
        mode = str(self.settings_dialog.combo_pool.currentData() or "full51")
        if mode == self.pool_mode:
            return
        self.pool_mode = mode
        self.new_game()
        self.settings_dialog.sync_from_window()

    def _on_dlg_pool_tiering_changed(self) -> None:
        tiering = str(
            self.settings_dialog.combo_pool_tiering.currentData() or "official_r1_r2"
        )
        if tiering == self.pool_tiering:
            return
        self.pool_tiering = tiering
        self.new_game()
        self.settings_dialog.sync_from_window()

    def _on_dlg_turn_mode_changed(self) -> None:
        mode = str(self.settings_dialog.combo_turn_mode.currentData() or "turn_sync")
        if mode == self.turn_mode:
            return
        self.turn_mode = mode
        self.new_game()
        self.settings_dialog.sync_from_window()

    def _on_dlg_god_view_toggled(self, checked: bool) -> None:
        self.god_view = bool(checked)
        self.refresh_ui()

    def _on_dlg_seed_changed(self, value: int) -> None:
        self.seed_value = int(value)

    def _on_dlg_lock_seed_toggled(self, checked: bool) -> None:
        self.lock_seed = bool(checked)

    def _on_dlg_apply(self) -> None:
        self.lock_seed = bool(self.settings_dialog.chk_lock_seed.isChecked())
        self._apply_settings_from_dialog(start_new_game=True)
        self.settings_dialog.hide()

    def _on_dlg_new_game_clicked(self) -> None:
        self._apply_settings_from_dialog(start_new_game=False)
        dlg = self.settings_dialog
        self.new_game(seed=int(dlg.seed_spin.value()))
        self.settings_dialog.hide()

    def _apply_settings_from_dialog(self, start_new_game: bool = True) -> None:
        dlg = self.settings_dialog
        new_diff = str(dlg.combo_difficulty.currentData() or self.difficulty)
        new_mixed = bool(dlg.chk_mixed_seats.isChecked())
        new_seat_diffs = {
            s_idx: normalize_difficulty_key(
                str(cb.currentData() or self.seat_difficulties.get(s_idx, new_diff)),
                default=new_diff,
            )
            for s_idx, cb in dlg.seat_difficulty_combos.items()
        }
        new_path = str(dlg.combo_rl_model.currentData() or "")
        new_timer = str(dlg.combo_shop_timer.currentData() or self.shop_timer_preset)
        new_pool = str(dlg.combo_pool.currentData() or self.pool_mode)
        new_tiering = str(
            dlg.combo_pool_tiering.currentData() or self.pool_tiering
        )
        new_turn = str(dlg.combo_turn_mode.currentData() or self.turn_mode)
        new_god = bool(dlg.chk_god_view.isChecked())
        new_seed = int(dlg.seed_spin.value())
        new_lock_seed = bool(dlg.chk_lock_seed.isChecked())
        self.difficulty = new_diff
        self.mixed_seats = new_mixed
        self.seat_difficulties.update(new_seat_diffs)
        self.selected_model_path = new_path
        self.god_view = new_god
        self.seed_value = new_seed
        self.lock_seed = new_lock_seed
        rules_changed = (
            (new_pool != self.pool_mode)
            or (new_tiering != self.pool_tiering)
            or (new_turn != self.turn_mode)
        )
        self.pool_mode = new_pool
        self.pool_tiering = new_tiering
        self.turn_mode = new_turn
        if new_timer != self.shop_timer_preset:
            self._apply_shop_timer_to_env(new_timer)
        if not start_new_game:
            return
        if rules_changed:
            self.new_game()
        else:
            self._rebuild_bots()
            self._sync_coach()
            self.refresh_ui()

    def set_difficulty(self, key: str, sync_dialog: bool = True) -> None:
        if key not in ALL_SUPPORTED_DIFFICULTY_KEYS:
            return
        self.difficulty = str(key)
        self.mixed_seats = False
        if sync_dialog:
            self.settings_dialog.sync_from_window()
        self._rebuild_bots()
        self.refresh_ui()

    def set_seat_difficulties(
        self,
        mapping: Dict[int, str],
        enable_mixed: bool = True,
        sync_dialog: bool = True,
    ) -> None:
        """逐席独立设置 P1 / P2 / P3 AI 难度（开启混编桌）。"""
        for s_k, d_k in mapping.items():
            si = int(s_k)
            if si in (1, 2, 3) and d_k in ALL_SUPPORTED_DIFFICULTY_KEYS:
                self.seat_difficulties[si] = str(d_k)
        self.mixed_seats = bool(enable_mixed)
        if sync_dialog:
            self.settings_dialog.sync_from_window()
        self._rebuild_bots()
        self.refresh_ui()

    def set_model_path(self, path: str, sync_dialog: bool = True) -> None:
        self.selected_model_path = str(path or "")
        if sync_dialog:
            self.settings_dialog.sync_from_window()
        self._rebuild_bots()
        self._sync_coach()
        self.refresh_ui()

    def set_shop_timer(self, preset: str, sync_dialog: bool = True) -> None:
        if preset not in SHOP_TIMER_PRESETS:
            return
        self._apply_shop_timer_to_env(preset)
        if sync_dialog:
            self.settings_dialog.sync_from_window()
        self.refresh_ui()

    def set_pool_mode(self, mode: str) -> None:
        if mode not in ("full51", "m2", "m1"):
            return
        self.pool_mode = mode
        self.settings_dialog.sync_from_window()
        self.new_game()

    def set_turn_mode(self, mode: str) -> None:
        if mode not in ("turn_sync", "sequential"):
            return
        self.turn_mode = mode
        self.settings_dialog.sync_from_window()
        self.new_game()

    def set_god_view(self, enabled: bool, sync_dialog: bool = True) -> None:
        self.god_view = bool(enabled)
        if sync_dialog:
            self.settings_dialog.sync_from_window()
        self.refresh_ui()

    def set_coach_enabled(self, enabled: bool) -> None:
        self.chk_coach.setChecked(bool(enabled))

    def _apply_shop_timer_to_env(self, preset: str) -> None:
        data = SHOP_TIMER_PRESETS.get(preset)
        if data is None:
            return
        self.shop_timer_preset = preset
        cfg = self.env.config
        cfg.shop_time_limit_enabled = bool(data["shop_time_limit_enabled"])
        cfg.shop_time_budget_sec = float(data["shop_time_budget_sec"])
        cfg.max_shop_actions_per_round = int(data["max_shop_actions_per_round"])
        cfg.shop_action_time_costs = dict(data["shop_action_time_costs"])
        if cfg.shop_time_limit_enabled and self.env.state.phase == "SHOP":
            for p in self.env.state.players:
                if p.alive:
                    p.shop_time_remaining = min(
                        float(p.shop_time_remaining),
                        float(cfg.shop_time_budget_sec),
                    )
        if self._coach is not None:
            self._coach.config = cfg

    # ------------------------------------------------------------------
    # 机器人 / 教练 / 对局生命周期
    # ------------------------------------------------------------------

    def _load_rl_net(self, path_str: str) -> Optional[ActorCriticNet]:
        if not path_str:
            return None
        ckpt_path = Path(path_str)
        if not ckpt_path.is_file():
            return None
        try:
            mtime = float(ckpt_path.stat().st_mtime)
        except OSError:
            return None
        cached = self._rl_net_cache.get(path_str)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        try:
            net = ActorCriticNet.load(ckpt_path)
        except Exception as exc:
            self.runtime_notes.append(
                f"[警告] 加载 RL 权重失败 ({ckpt_path.name}): {exc}"
            )
            return None
        self._rl_net_cache[path_str] = (mtime, net)
        return net

    def _load_legacy_ai_pool(self) -> List[Tuple[str, ActorCriticNet]]:
        entries = discover_legacy_ai_pool(
            self.models_dir, exclude_path=self.selected_model_path or None
        )
        self._legacy_pool_entries = list(entries)
        loaded: List[Tuple[str, ActorCriticNet]] = []
        for tag, path in entries:
            net = self._load_rl_net(str(path))
            if net is not None:
                loaded.append((tag, net))
        return loaded

    def _rebuild_bots(self) -> None:
        base_kind = normalize_difficulty_key(self.difficulty, default="god")
        self._bots = {}
        self.seat_effective_difficulties = {}
        self.seat_persona_labels = {}
        num_players = self.env.config.num_players if self.env is not None else 4

        seat_keys: Dict[int, str] = {}
        for seat in range(1, num_players):
            seat_keys[seat] = (
                normalize_difficulty_key(self.seat_difficulties.get(seat, base_kind), default=base_kind)
                if self.mixed_seats
                else base_kind
            )

        need_main_net = any(k in ("god", "master", "rl_ismcts") for k in seat_keys.values())
        rl_net: Optional[ActorCriticNet] = (
            self._load_rl_net(self.selected_model_path) if need_main_net else None
        )
        need_legacy_pool = any(k == "mortal" for k in seat_keys.values())
        legacy_pool = self._load_legacy_ai_pool() if need_legacy_pool else []
        if not need_legacy_pool:
            self._legacy_pool_entries = discover_legacy_ai_pool(
                self.models_dir, exclude_path=self.selected_model_path or None
            )

        any_rl_fallback = False
        for seat in range(1, num_players):
            skey = seat_keys[seat]
            bot, eff_key, used_fb = build_persona_bot(
                skey,
                self.db,
                self.env.config,
                env=self.env,
                main_net=rl_net,
                legacy_pool=legacy_pool,
                seat=seat,
                seed=self.seed_value,
            )
            self._bots[seat] = bot
            self.seat_effective_difficulties[seat] = eff_key
            self.seat_persona_labels[seat] = str(
                getattr(bot, "persona_label", difficulty_short_badge(eff_key))
            )
            if used_fb:
                any_rl_fallback = True

        self._last_rl_fallback = any_rl_fallback
        if self.mixed_seats:
            self.effective_difficulty = "mixed"
        else:
            self.effective_difficulty = self.seat_effective_difficulties.get(1, base_kind)

        if any_rl_fallback:
            note = (
                "[降级] 未检测到可用 RL 权重(.npz)或加载失败，"
                "已自动优雅降级为满血 ISMCTS。"
            )
            if note not in self.runtime_notes:
                self.runtime_notes.append(note)

    def _sync_coach(self) -> None:
        rl_net = (
            self._load_rl_net(self.selected_model_path)
            if self.selected_model_path
            else None
        )
        model_name = (
            Path(self.selected_model_path).name
            if (self.selected_model_path and rl_net is not None)
            else ""
        )
        if self._coach is None:
            self._coach = WitchcraftGoCoach(
                db=self.db,
                config=self.env.config,
                net=rl_net,
                model_name=model_name,
                ismcts_sims=self.coach_ismcts_sims,
            )
        else:
            self._coach.db = self.db
            self._coach.config = self.env.config
            self._coach.ismcts_sims = self.coach_ismcts_sims
            self._coach.set_model(rl_net, model_name=model_name)

    def _on_coach_toggled(self, _checked: bool) -> None:
        self.refresh_ui()

    def new_game(self, seed: Optional[int] = None) -> None:
        if seed is None:
            dlg = getattr(self, "settings_dialog", None)
            if self.lock_seed:
                seed_val = (
                    int(dlg.seed_spin.value())
                    if dlg is not None
                    else int(self.seed_value)
                )
            else:
                sys_rng = random.SystemRandom()
                cur_seed = int(self.seed_value)
                seed_val = sys_rng.randint(1, 9_999_999)
                while seed_val == cur_seed:
                    seed_val = sys_rng.randint(1, 9_999_999)
        else:
            seed_val = int(seed)
        self.seed_value = seed_val
        if getattr(self, "settings_dialog", None) is not None:
            self.settings_dialog.seed_spin.blockSignals(True)
            self.settings_dialog.seed_spin.setValue(seed_val)
            self.settings_dialog.seed_spin.blockSignals(False)

        cfg = build_rules_config(
            self.pool_mode,
            self.turn_mode,
            self.shop_timer_preset,
            self.pool_tiering,
        )
        self.env = WitchcraftBrawlEnv(cfg, self.db)
        self._rebuild_bots()
        self._sync_coach()
        self._action_rng = random.Random(seed_val ^ 0x5F3759DF)
        self._last_captured_summary_round = 0
        self._illegal_actions = []
        self._illegal_action_count = 0
        self._action_count = 0
        self.battle_entries = []
        self._settlement_banner_text = ""
        self.settlement_card.clear_summary()
        self._last_change_candidates = []
        self._selected_change_deck_idx = None
        self.env.reset(seed_val)
        self.advance_until_human_turn()
        self.refresh_ui()

    # ------------------------------------------------------------------
    # 推进与动作提交
    # ------------------------------------------------------------------

    def _maybe_capture_round_summary(self) -> None:
        summary = self.env.state.last_round_summary
        if not summary:
            return
        r = summary.get("round_num")
        if r is None:
            return
        if int(r) != self._last_captured_summary_round:
            self._last_captured_summary_round = int(r)
            self._record_round_summary(summary)

    def _record_round_summary(self, summary: Dict[str, Any]) -> None:
        text = self._format_round_summary(summary)
        self.battle_entries.append(text)
        if len(self.battle_entries) > 300:
            self.battle_entries = self.battle_entries[-300:]
        self._settlement_banner_text = text
        self.last_round_summary = dict(summary)
        self.settlement_card.set_summary(summary, auto_expand=True)
        if self.battle_report_dialog.isVisible():
            self.battle_report_dialog.set_entries(self.battle_entries)

    def _record_human_table_step(self, action: Action) -> None:
        """在玩家牌桌提交动作前，写入一条高信息量复盘快照（局面+对手+AI建议+实际选择）。"""
        if self.env.state.phase != "TABLE":
            return
        try:
            obs = self.env.observe(0, mode="public")
            hand_txt = " ".join(_format_card_plain(c) for c in obs.hand) or "空"
            top_txt = _ENCHANT_CN.get(obs.next_card_enchantment or "", "普通蓝背")
            used_txt = ",".join(obs.once_per_round_used) if obs.once_per_round_used else "无"
            opp_parts: List[str] = []
            for ov in obs.opponents:
                if not ov.alive:
                    opp_parts.append(f"P{ov.seat}☠")
                    continue
                sc = "?" if ov.visible_score is None else str(ov.visible_score + ov.extra_points)
                st = "爆" if ov.is_busted else ("停" if ov.decision_done else "战")
                opp_parts.append(f"P{ov.seat}:{sc}({st})")
            act_map = {
                ActionType.DRAW: "抽牌",
                ActionType.STAND: "停牌",
                ActionType.REWIND_KEEP: "回溯保留",
                ActionType.REWIND_DISCARD: "回溯弃置",
                ActionType.ENLIST_PICK: f"入伍选#{action.arg}",
            }
            act_txt = act_map.get(action.kind, f"{action.kind.value}({action.arg})")
            coach_txt = "未启用"
            adv = self._last_coach_advice
            if adv is not None and adv.options:
                parts = []
                for o in adv.options[:2]:
                    ow = f"{o.win_rate * 100:.0f}%" if o.win_rate is not None else f"{o.prob * 100:.0f}%"
                    ob = f"/爆{o.bust_rate * 100:.0f}%" if o.bust_rate is not None else ""
                    parts.append(f"{o.label}({ow}{ob})")
                coach_txt = " vs ".join(parts)
            extra_s = f"+{obs.round_extra_points}" if obs.round_extra_points else ""
            entry = (
                f"[R{obs.round_num}·第{obs.turn_num}手] 你 {obs.current_score}/{obs.round_limit}{extra_s} "
                f"手牌[{hand_txt}] 顶背:{top_txt} 已用防爆:{used_txt}\n"
                f"  对手: {' '.join(opp_parts)} ｜ Go: {coach_txt} → 你执行: {act_txt}"
            )
            self.battle_entries.append(entry)
            if len(self.battle_entries) > 300:
                self.battle_entries = self.battle_entries[-300:]
            if self.battle_report_dialog.isVisible():
                self.battle_report_dialog.set_entries(self.battle_entries)
        except Exception:
            pass

    def _maybe_dismiss_settlement_banner(self) -> None:
        pass

    def _format_round_summary(self, summary: Dict[str, Any]) -> str:
        r = summary.get("round_num", "?")
        penalty = summary.get("penalty", 0)
        scores = summary.get("scores", {}) or {}
        busted = summary.get("busted", {}) or {}
        damages = summary.get("damages", {}) or {}
        gold_gains = summary.get("gold_gains", {}) or {}
        eliminated = set(summary.get("eliminated", []) or [])
        parts: List[str] = []
        for seat in sorted(scores.keys(), key=lambda s: int(s)):
            name = "P0(你)" if int(seat) == 0 else f"P{seat}"
            score = scores.get(seat, 0)
            bust = "·爆牌" if busted.get(seat) else ""
            dmg = damages.get(seat, 0)
            gain = gold_gains.get(seat, 0)
            elim = "·☠淘汰" if seat in eliminated else ""
            parts.append(
                f"{name} {score}分{bust} | 🥕-{dmg} | 🪙+{gain}{elim}"
            )
        head = f"📢 第 {r} 轮结算 ｜ 扣血 ×{penalty}"
        return head + "\n" + " ｜ ".join(parts)

    def submit_human_action(self, action: Action) -> bool:
        if self.env.state.done or self.env.current_actor() != 0:
            return False
        legal = self.env.legal_actions(0)
        if action not in legal:
            self._illegal_actions.append(action)
            self._illegal_action_count += 1
            return False
        # 牌桌新轮次第一次抽牌或停牌后，左上角上轮结算卡自动收缩为紧凑一行
        if (
            self.env.state.phase == "TABLE"
            and action.kind in (ActionType.DRAW, ActionType.STAND)
            and self.settlement_card.is_expanded()
        ):
            self.settlement_card.set_expanded(False)
        self._record_human_table_step(action)
        self.env.step(0, action)
        self._action_count += 1
        self._maybe_capture_round_summary()
        self.advance_until_human_turn()
        self.refresh_ui()
        return True

    def advance_until_human_turn(self) -> None:
        guard = 0
        max_steps = 6000
        while not self.env.state.done and guard < max_steps:
            actor = self.env.current_actor()
            if actor is None:
                break
            if actor == 0 and self.env.state.players[0].alive:
                break
            legal = self.env.legal_actions(actor)
            if not legal:
                break
            bot = self._bots.get(actor) or RandomBot()
            obs = self.env.observe(
                actor,
                mode="public",
                opponent_deck_known=True,
                opponent_top_enchant_known=True,
            )
            action = bot.select_action(obs, legal, self._action_rng)
            self.env.step(actor, action)
            self._action_count += 1
            self._maybe_capture_round_summary()
            guard += 1

    # ------------------------------------------------------------------
    # 刷新：顶栏 / 底栏 / 教练 / 页面
    # ------------------------------------------------------------------

    def refresh_ui(self) -> None:
        st = self.env.state
        try:
            p0_state = st.players[0]
            if (
                st.done
                or st.phase != "SHOP"
                or p0_state.pending_choice is None
                or p0_state.pending_choice.kind != "SHOP_TARGET"
            ):
                self._selected_change_deck_idx = None
        except Exception:
            self._selected_change_deck_idx = None
        penalty = self.env.config.failure_penalty(st.round_num)
        obs = self.env.observe(
            0, mode="oracle" if self.god_view else "public"
        )
        self._update_top_bar(obs, st, penalty)
        self._update_bottom_bar(obs, st)
        self._refresh_coach_ui(obs)
        if st.done or st.phase == "DONE":
            self.center_stack.setCurrentIndex(2)
            self._refresh_done_view()
        elif st.phase == "SHOP":
            self.center_stack.setCurrentIndex(1)
            self._refresh_shop_view(obs)
        else:
            self.center_stack.setCurrentIndex(0)
            self._refresh_table_view(obs, self.god_view)
        if self.deck_dialog.isVisible():
            self.deck_dialog.set_deck(
                list(obs.deck_cards), self.asset_loader, title_prefix="己方牌库"
            )
        if self.coach_detail_dialog.isVisible():
            self.coach_detail_dialog.set_advice(self._last_coach_advice)
        self._refresh_settings_note()

    def _refresh_settings_note(self) -> None:
        dlg = getattr(self, "settings_dialog", None)
        if dlg is None:
            return
        if getattr(self, "_last_rl_fallback", False):
            dlg.lbl_model_note.setText(
                "未发现可用 RL 权重或加载失败：神/宗师已自动降级为满血 ISMCTS"
            )
        else:
            pool_n = len(getattr(self, "_legacy_pool_entries", ()))
            dlg.lbl_model_note.setText(
                f"已载入 {pool_n} 份历史旧规权重至「🧑 凡人」速攻池" if pool_n > 0 else ""
            )

    def _update_top_bar(
        self, obs: Any, st: Any, penalty: int
    ) -> None:
        self.lbl_round_badge.setText(
            f"第 {st.round_num} 轮 ｜ 扣血 ×{penalty}"
        )
        if st.done or st.phase == "DONE":
            phase_txt = "终局结算"
            pill_style = (
                "background-color: #2E1018; color: #F8FAFC; "
                "border: 1px solid #BE123C; border-radius: 10px; "
                "padding: 4px 12px; font-size: 12px; font-weight: bold;"
            )
        elif st.phase == "SHOP":
            if self.env.config.shop_time_limit_enabled:
                phase_txt = f"巫术商店 · ⏱{obs.shop_time_remaining:.1f}s"
            else:
                phase_txt = "巫术商店 · 不限时"
            pill_style = (
                "background-color: #1F1300; color: #FACC15; "
                "border: 1px solid #FACC15; border-radius: 10px; "
                "padding: 4px 12px; font-size: 12px; font-weight: bold;"
            )
        else:
            phase_txt = "牌桌对决"
            pill_style = (
                "background-color: #0E2233; color: #22D3EE; "
                "border: 1px solid #22D3EE; border-radius: 10px; "
                "padding: 4px 12px; font-size: 12px; font-weight: bold;"
            )
        self.lbl_phase_pill.setText(phase_txt)
        self.lbl_phase_pill.setStyleSheet(pill_style)
        self.lbl_gold_badge.setText(f"🪙 {obs.gold}")

        coach_on = bool(self.chk_coach.isChecked())
        if coach_on:
            self.chk_coach.setStyleSheet(
                "QPushButton { background-color: #0E2233; color: #22D3EE; "
                "border: 1px solid #22D3EE; border-radius: 8px; padding: 4px 10px; "
                "font-size: 12px; font-weight: bold; } "
                "QPushButton:hover:enabled { border-color: #FACC15; color: #FACC15; }"
            )
        else:
            self.chk_coach.setStyleSheet(
                "QPushButton { background-color: #111827; color: #64748B; "
                "border: 1px solid #1F2937; border-radius: 8px; padding: 4px 10px; "
                "font-size: 12px; font-weight: bold; } "
                "QPushButton:hover:enabled { border-color: #334155; color: #CBD5E1; }"
            )

    def _update_bottom_bar(self, obs: Any, st: Any) -> None:
        self.lbl_carrot.setText(f"🥕 萝卜点 {obs.hp_carrot}/{obs.hp_max}")
        self.carrot_pips.set_value(obs.hp_carrot, obs.hp_max)
        reg_ids = [
            bid
            for bid in obs.blessing_ids
            if self.db.by_id.get(bid, {}).get("occupies_slot", True)
        ]
        extra_ids = [
            bid
            for bid in obs.blessing_ids
            if not self.db.by_id.get(bid, {}).get("occupies_slot", True)
        ]
        slots = int(self.env.config.regular_blessing_slots)
        self.lbl_blessings.setText(
            f"✨ 巫术祝福 {min(len(reg_ids), slots)}/{slots}"
        )
        for i, btn in enumerate(self.blessing_slot_buttons):
            if i < len(reg_ids):
                bid = reg_ids[i]
                info = self.db.by_id.get(bid, {})
                name = str(info.get("name", bid))
                bound = _bound_suit_badge(bid, obs.blessing_params)
                short = name[:2] if len(name) > 2 else name
                btn.setText(short)
                btn.setEnabled(True)
                btn.setProperty("blessing_id", bid)
                btn.setToolTip(
                    f"【{name}】{bound}（{'常规占槽' if info.get('occupies_slot', True) else '额外不占槽'}）\n"
                    f"{info.get('description', '')}"
                )
                btn.setStyleSheet(
                    "QPushButton { background-color: #0E2233; color: #22D3EE; "
                    "border: 1px solid #22D3EE; border-radius: 8px; "
                    "font-size: 12px; font-weight: bold; padding: 2px; } "
                    "QPushButton:hover:enabled { border-color: #FACC15; color: #FACC15; }"
                )
            else:
                btn.setText("＋")
                btn.setEnabled(False)
                btn.setProperty("blessing_id", "")
                btn.setToolTip("空祝福槽（常规占位 4 槽）")
                btn.setStyleSheet(
                    "QPushButton { background-color: #0B0F17; color: #475569; "
                    "border: 1px dashed #334155; border-radius: 8px; "
                    "font-size: 13px; font-weight: bold; padding: 2px; }"
                )
        _clear_layout(self.extra_blessings_layout)
        self.extra_blessing_buttons = []
        for bid in extra_ids:
            info = self.db.by_id.get(bid, {})
            name = str(info.get("name", bid))
            bound = _bound_suit_badge(bid, obs.blessing_params)
            short = name[:2] if len(name) > 2 else name
            btn = QPushButton(short)
            btn.setFixedSize(46, 36)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(
                f"【{name}】{bound}（额外祝福 · 不占槽）\n{info.get('description', '')}"
            )
            btn.setStyleSheet(
                "QPushButton { background-color: #1F1300; color: #FACC15; "
                "border: 2px solid #FACC15; border-radius: 8px; "
                "font-size: 12px; font-weight: bold; padding: 2px; } "
                "QPushButton:hover:enabled { border-color: #FDE047; "
                "background-color: #3B2A00; }"
            )
            btn.clicked.connect(
                lambda _checked=False, b=bid: self.show_blessing(
                    b, self._current_blessing_params()
                )
            )
            self.extra_blessing_buttons.append(btn)
            self.extra_blessings_layout.addWidget(btn)
        self.btn_deck.setText(f"🃏 牌库 {len(obs.deck_cards)} 张")

    def _refresh_coach_ui(self, obs: Any) -> None:
        self._last_coach_advice = None
        self.coach_advice = None
        self._coach_prob_by_action = {}
        self._coach_option_by_action = {}
        self._coach_top_action = None
        st = self.env.state
        enabled = bool(self.chk_coach.isChecked())
        is_p0_turn = (
            (not st.done) and st.phase != "DONE" and self.env.current_actor() == 0
        )
        legal = self.env.legal_actions(0) if is_p0_turn else []

        if not enabled:
            self._set_coach_capsule("🧠 巫术乱斗Go · 教练已关闭", active=False)
            self._update_coach_reason_cards(None, False, obs)
            return
        if not is_p0_turn or not legal:
            if st.done or st.phase == "DONE":
                text = "🧠 巫术乱斗Go · 对局已结束"
            else:
                text = "🧠 巫术乱斗Go · 等待对手行动…"
            self._set_coach_capsule(text, active=False)
            self._update_coach_reason_cards(None, True, obs)
            return

        self._sync_coach()
        assert self._coach is not None
        advice = self._coach.advise(obs, legal)
        self._last_coach_advice = advice
        self.coach_advice = advice
        for opt in advice.options:
            self._coach_prob_by_action[opt.action] = float(opt.prob)
            self._coach_option_by_action[opt.action] = opt
        if advice.options:
            self._coach_top_action = advice.options[0].action
        self._set_coach_capsule(self._format_coach_capsule(advice), active=True)
        self._update_coach_reason_cards(advice, True, obs)

    def _table_coach_context(self, obs: Any) -> str:
        try:
            p0 = self.env.state.players[0]
            score = int(p0.current_raw_score())
            limit = int(p0.round_limit)
            opp_scores = [
                int(p.current_raw_score())
                for p in self.env.state.players[1:]
                if p.alive
            ]
            opp_max = max(opp_scores) if opp_scores else 0
            return (
                f"牌桌：当前点数 {score}/{limit} · 对手最高 {opp_max}"
            )
        except Exception:
            return "牌桌：综合评估当前点数/上限与对手最高分"

    def _shop_coach_context(self, obs: Any) -> str:
        try:
            p0 = self.env.state.players[0]
            cfg = self.env.config
            actions_left = max(
                0,
                int(cfg.max_shop_actions_per_round)
                - int(p0.shop_actions_taken),
            )
            return f"商店：金币 {int(p0.gold)} · 剩余动作 {actions_left}"
        except Exception:
            return "巫术商店"

    def _update_coach_reason_cards(
        self,
        advice: Optional[CoachAdvice],
        enabled: bool,
        obs: Any,
    ) -> None:
        st = self.env.state
        if not enabled or st.done or st.phase == "DONE":
            self.table_coach_card.update_advice(None, False, "TABLE")
            self.shop_coach_card.update_advice(None, False, "SHOP")
            return
        if st.phase == "SHOP":
            self.table_coach_card.update_advice(None, False, "TABLE")
            self.shop_coach_card.update_advice(
                advice,
                True,
                "SHOP",
                context=self._shop_coach_context(obs),
            )
        elif st.phase == "TABLE":
            self.shop_coach_card.update_advice(None, False, "SHOP")
            self.table_coach_card.update_advice(
                advice,
                True,
                "TABLE",
                context=self._table_coach_context(obs),
            )
        else:
            self.table_coach_card.update_advice(None, False, "TABLE")
            self.shop_coach_card.update_advice(None, False, "SHOP")

    def _format_coach_capsule(self, advice: CoachAdvice) -> str:
        opts = advice.options
        if not opts:
            return "🧠 Go · 当前无可操作动作"
        top = opts[0]
        if top.win_rate is not None:
            top_part = (
                f"{top.label} (胜率{top.win_rate * 100:.0f}% · "
                f"爆牌{(top.bust_rate or 0.0) * 100:.0f}%)"
            )
        else:
            top_part = f"{top.label} ({_fmt_coach_pct(top.prob * 100.0)})"
        tail = ""
        if len(opts) > 1:
            second = opts[1]
            tail = (
                f" ｜ {second.label} "
                f"{_fmt_coach_pct(second.prob * 100.0)}"
            )
        return f"🧠 Go 推荐：{top_part}{tail}"

    def _set_coach_capsule(self, text: str, active: bool) -> None:
        self.coach_capsule_active = bool(active)
        self.lbl_coach_capsule.setText(text)
        self.lbl_coach_capsule.setToolTip(text)
        if active:
            self.coach_capsule.setStyleSheet(
                "QFrame#CoachCapsule { background-color: #0E2233; "
                "border: 1px solid #22D3EE; border-radius: 15px; }"
            )
            self.lbl_coach_capsule.setStyleSheet(
                "color: #FDE047; font-size: 13px; font-weight: bold; "
                "background: transparent; border: none;"
            )
        else:
            self.coach_capsule.setStyleSheet(
                "QFrame#CoachCapsule { background-color: #111827; "
                "border: 1px solid #1F2937; border-radius: 15px; }"
            )
            self.lbl_coach_capsule.setStyleSheet(
                "color: #64748B; font-size: 12px; font-weight: bold; "
                "background: transparent; border: none;"
            )

    def _coach_pct_for(
        self, action: Action, prefer_win: bool = False
    ) -> Optional[float]:
        opt = self._coach_option_by_action.get(action)
        if opt is None:
            return None
        if prefer_win and opt.win_rate is not None:
            return float(opt.win_rate) * 100.0
        return float(opt.prob) * 100.0

    def _coach_prob_pct(self, action: Action) -> Optional[float]:
        if action not in self._coach_prob_by_action:
            return None
        return float(self._coach_prob_by_action[action]) * 100.0

    # ------------------------------------------------------------------
    # 牌桌刷新
    # ------------------------------------------------------------------

    def _refresh_table_view(self, obs: Any, god_view: bool) -> None:
        st = self.env.state
        p0 = st.players[0]
        coach_on = bool(self.chk_coach.isChecked())
        for seat, widget in self.opponent_seats.items():
            s_key = (
                self.seat_difficulties.get(seat, self.difficulty)
                if self.mixed_seats
                else self.difficulty
            )
            s_lbl = self.seat_persona_labels.get(seat, difficulty_short_badge(s_key))
            widget.update_view(
                obs,
                self.env,
                self.db,
                god_view,
                coach_enabled=coach_on,
                persona_label=s_lbl,
                persona_key=s_key,
            )

        is_p0_turn = (
            (not st.done)
            and st.phase == "TABLE"
            and self.env.current_actor() == 0
        )
        legal = self.env.legal_actions(0) if is_p0_turn else []
        legal_set = set(legal)

        self.center_disc.update_view(obs, self.env, self.db, is_p0_turn)

        # 软A 实时精确分层提示（位于屏幕下方手牌区底部：明确区分几张仍按11点、几张已降为1点）
        aces = [c for c in obs.hand if c.is_ace]
        if aces:
            total_aces = len(aces)
            eff_limit = int(obs.round_limit) - int(getattr(obs, "round_score_bonus", 0) or 0)
            total_val = sum(11 if c.is_ace else c.base_value for c in obs.hand)
            aces_as_11 = total_aces
            while total_val > eff_limit and aces_as_11 > 0:
                total_val -= 10
                aces_as_11 -= 1
            aces_as_1 = total_aces - aces_as_11
            if aces_as_11 > 0 and aces_as_1 == 0:
                self.lbl_soft_ace.setText(
                    f"软A：共 {total_aces} 张 ｜ {aces_as_11} 张=11点（还可降 {aces_as_11} 张防爆）· 0 张已降1点"
                )
                self.lbl_soft_ace.setStyleSheet(
                    "color: #FACC15; font-size: 11px; font-weight: bold; border: none;"
                )
            elif aces_as_11 > 0:
                self.lbl_soft_ace.setText(
                    f"软A：共 {total_aces} 张 ｜ {aces_as_11} 张=11点（还可降 {aces_as_11} 张防爆）· {aces_as_1} 张已降1点"
                )
                self.lbl_soft_ace.setStyleSheet(
                    "color: #38BDF8; font-size: 11px; font-weight: bold; border: none;"
                )
            else:
                self.lbl_soft_ace.setText(
                    f"软A：共 {total_aces} 张 ｜ 0 张=11点（已无软A兜底）· 全部 {aces_as_1} 张已降1点"
                )
                self.lbl_soft_ace.setStyleSheet(
                    "color: #FB923C; font-size: 11px; font-weight: bold; border: none;"
                )
        else:
            self.lbl_soft_ace.setText("软A 提示：当前无 A（A 自动按 1/11 最优）")
            self.lbl_soft_ace.setStyleSheet(
                "color: #64748B; font-size: 11px; font-weight: 600; border: none;"
            )

        # 横向舒展手牌区
        _clear_layout(self.hand_layout)
        self.hand_cards = []
        if obs.hand:
            for card in obs.hand:
                face = CardFaceWidget(
                    card, 86, 122, asset_loader=self.asset_loader
                )
                self.hand_cards.append(face)
                self.hand_layout.addWidget(face)
        else:
            empty = QLabel("暂无手牌")
            empty.setStyleSheet("color: #64748B; font-size: 12px;")
            self.hand_layout.addWidget(empty)

        self._update_topdeck_preview(obs)
        self._update_draw_bust_rate(obs)

        pending = p0.pending_choice if is_p0_turn else None
        if pending is not None and pending.kind == "TABLE_REWIND":
            self.table_action_stack.setCurrentIndex(1)
            self._refresh_rewind_overlay(pending, obs, legal_set)
        elif pending is not None and pending.kind == "TABLE_ENLIST":
            self.table_action_stack.setCurrentIndex(2)
            self._refresh_enlist_overlay(pending, legal_set)
        else:
            self.table_action_stack.setCurrentIndex(0)
            self._refresh_main_table_buttons(legal_set)

    def _update_draw_bust_rate(self, obs: Any) -> None:
        """在抽牌按钮旁实时显示精确下张爆牌率（无论是否开启教练始终可见）。"""
        if obs.is_busted:
            self.lbl_draw_bust_rate.setText("💥 已爆牌")
            self.lbl_draw_bust_rate.setStyleSheet(
                "background-color: #2A0D14; color: #FDA4AF; border: 1px solid #BE123C; "
                "border-radius: 7px; padding: 3px 6px; font-size: 12px; font-weight: 900;"
            )
            return
        if not obs.remaining_deck:
            self.lbl_draw_bust_rate.setText("牌库空 · 0%")
            self.lbl_draw_bust_rate.setStyleSheet(
                "background-color: #111827; color: #94A3B8; border: 1px solid #334155; "
                "border-radius: 7px; padding: 3px 6px; font-size: 12px; font-weight: 900;"
            )
            return
        try:
            gs = self.env.to_game_state(0)
            sr = solve_turn(gs)
            bust_pct = float(sr.immediate_bust_prob) * 100.0
        except Exception:
            bust_pct = 0.0
        self.lbl_draw_bust_rate.setText(f"💥 下张爆牌 {bust_pct:.0f}%")
        if bust_pct < 20.0:
            bg, fg, bd = "#0B1F17", "#4ADE80", "#166534"
        elif bust_pct < 50.0:
            bg, fg, bd = "#271B07", "#FACC15", "#B45309"
        else:
            bg, fg, bd = "#2A0D14", "#F87171", "#BE123C"
        self.lbl_draw_bust_rate.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {bd}; "
            "border-radius: 7px; padding: 3px 6px; font-size: 12px; font-weight: 900;"
        )

    def _update_topdeck_preview(self, obs: Any) -> None:
        rem = list(obs.remaining_deck)
        top_ench = (
            obs.next_card_enchantment
            if obs.next_card_enchantment in _ENCHANT_CN
            else None
        )
        kind = top_ench or "plain"
        self.lbl_topdeck_count.setText(f"{len(rem)} 张")
        self.lbl_topdeck_count.adjustSize()
        self.lbl_topdeck_count.move(
            72 - self.lbl_topdeck_count.width() - 2, 2
        )
        self.lbl_topdeck_count.raise_()

        if not rem:
            self.topdeck_back_img_label.clear()
            self.topdeck_back_img_label.setText("牌库\n已空")
            self.topdeck_back_img_label.setStyleSheet(
                "color: #64748B; font-size: 12px; font-weight: bold; "
                "background: transparent; border: none;"
            )
            self.topdeck_back_frame.setStyleSheet(
                "QFrame { background-color: #1F2937; border: 2px dashed #475569; "
                "border-radius: 9px; }"
            )
            self.lbl_topdeck_reason.setText("牌库已空")
            self.lbl_topdeck_reason.setToolTip("剩余牌库为 0 张")
            return

        color = _ENCHANT_COLORS.get(kind, "#2563EB")
        pm = self.asset_loader.get_enchant_back_pixmap(kind, 68, 96)
        if pm is not None and not pm.isNull():
            self.topdeck_back_img_label.setPixmap(pm)
            self.topdeck_back_img_label.setText("")
            self.topdeck_back_frame.setStyleSheet(
                f"QFrame {{ background-color: #111827; border: 2px solid {color}; "
                "border-radius: 9px; }"
            )
        else:
            cn = _ENCHANT_CN.get(kind, "普通")
            self.topdeck_back_img_label.clear()
            self.topdeck_back_img_label.setText(f"{cn}\n卡背")
            self.topdeck_back_img_label.setStyleSheet(
                f"color: {color}; font-size: 12px; font-weight: bold; "
                "background: transparent; border: none;"
            )
            self.topdeck_back_frame.setStyleSheet(
                f"QFrame {{ background-color: #111827; border: 2px solid {color}; "
                "border-radius: 9px; }"
            )

        if top_ench is not None:
            candidates = [c for c in rem if c.enchantment == top_ench]
            cn = _ENCHANT_CN.get(top_ench, "附术")
            prefix = f"{cn}背"
        else:
            candidates = [
                c for c in rem if not c.enchantment or c.enchantment not in _ENCHANT_CN
            ]
            prefix = "普通蓝背"

        full_names = [_format_card_plain(c) for c in candidates]
        if len(candidates) == 1:
            reason = f"{prefix} → 🎯 必抽：{full_names[0]}"
            tip = f"{prefix}（剩余唯一匹配）：{full_names[0]}"
        elif candidates:
            shown = "、".join(full_names[:6])
            more = f"…等{len(candidates)}张" if len(candidates) > 6 else ""
            reason = f"{prefix}({len(candidates)}张)\n可能：{shown}{more}"
            tip = f"{prefix} 全部可能抽到（{len(candidates)}张）：\n" + "、".join(full_names)
        else:
            reason = f"{prefix} (0张)"
            tip = reason
        self.lbl_topdeck_reason.setText(reason)
        self.lbl_topdeck_reason.setToolTip(tip)

    def _refresh_main_table_buttons(self, legal_set: set) -> None:
        stand = Action(ActionType.STAND)
        draw = Action(ActionType.DRAW)
        specs = (
            (self.btn_stand, stand, "stand", "停牌\nSTAND"),
            (self.btn_draw, draw, "draw", "抽牌\nDRAW"),
        )
        for btn, action, kind, label_text in specs:
            enabled = action in legal_set
            btn.setEnabled(enabled)
            btn.setText(label_text)
            rec = bool(enabled and self._coach_top_action == action)
            pct = self._coach_pct_for(action, prefer_win=True) if enabled else None
            btn.setProperty("coachRec", rec)
            if rec and pct is not None:
                btn.set_coach_badge(f"★ Go推荐 {_fmt_coach_pct(pct)}", True)
            else:
                btn.set_coach_badge("", False)
            self._style_table_primary_button(btn, kind, enabled, rec)

    def _style_table_primary_button(
        self,
        btn: ActionButton,
        kind: str,
        enabled: bool,
        rec: bool,
    ) -> None:
        if kind == "stand":
            base, hover, fg = "#1D4ED8", "#2563EB", "#FFFFFF"
            rec_border = "#FACC15"
        else:
            base, hover, fg = "#EAB308", "#FACC15", "#111827"
            rec_border = "#22D3EE"
        btn.setStyleSheet(
            f"QPushButton {{ background-color: {base}; color: {fg}; "
            f"border: {'4px solid ' + rec_border if rec else '2px solid #60A5FA'}; "
            "border-radius: 12px; font-size: 18px; font-weight: 900; padding: 4px; } "
            f"QPushButton:hover:enabled {{ background-color: {hover}; }} "
            "QPushButton:disabled { background-color: #1F2937; color: #4B5563; "
            "border: 1px solid #334155; }"
        )

    def _refresh_rewind_overlay(
        self, pending: Any, obs: Any, legal_set: set
    ) -> None:
        _clear_layout(self.rewind_card_layout)
        self.rewind_cards = []
        card = pending.cards[0] if pending.cards else None
        if card is not None:
            face = CardFaceWidget(
                card, 132, 186, asset_loader=self.asset_loader
            )
            self.rewind_cards.append(face)
            self.rewind_card_layout.addWidget(face)
            self.lbl_rewind_hint.setText(
                f"抽到回溯牌 {_format_card_text(card)}！"
                f"当前 {obs.current_score}/{obs.round_limit}，请选择保留或弃置："
            )
        else:
            self.lbl_rewind_hint.setText("抽到回溯牌，请选择保留或弃置：")

        specs = (
            (
                self.btn_rewind_keep,
                Action(ActionType.REWIND_KEEP),
                "保留此牌",
                "keep",
            ),
            (
                self.btn_rewind_discard,
                Action(ActionType.REWIND_DISCARD),
                "弃置回溯",
                "discard",
            ),
        )
        for btn, action, label_text, kind in specs:
            enabled = action in legal_set
            btn.setEnabled(enabled)
            pct = self._coach_pct_for(action, prefer_win=True) if enabled else None
            rec = bool(enabled and self._coach_top_action == action)
            btn.setText(
                f"{label_text}\nGo 胜率 {_fmt_coach_pct(pct)}"
                if pct is not None
                else label_text
            )
            btn.setProperty("coachRec", rec)
            if rec and pct is not None:
                btn.set_coach_badge(f"★ Go推荐 {_fmt_coach_pct(pct)}", True)
            else:
                btn.set_coach_badge("", False)
            if kind == "keep":
                base, hover, fg = "#EAB308", "#FACC15", "#111827"
            else:
                base, hover, fg = "#BE123C", "#E11D48", "#FFFFFF"
            border = "4px solid #22D3EE" if rec else "2px solid #93C5FD"
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {base}; color: {fg}; "
                f"border: {border}; border-radius: 12px; font-size: 15px; "
                "font-weight: 900; padding: 6px; } "
                f"QPushButton:hover:enabled {{ background-color: {hover}; }} "
                "QPushButton:disabled { background-color: #1F2937; color: #4B5563; "
                "border: 1px solid #334155; }"
            )

    def _refresh_enlist_overlay(self, pending: Any, legal_set: set) -> None:
        _clear_layout(self.enlist_cards_layout)
        self.enlist_buttons = []
        self.enlist_card_buttons = self.enlist_buttons
        self.enlist_badges = []
        cards = list(pending.cards)[:3]
        self.lbl_enlist_title.setText(
            f"入伍检查：从 {len(cards)} 张牌中选择 1 张"
        )
        for idx, card in enumerate(cards):
            action = Action(ActionType.ENLIST_PICK, idx)
            enabled = action in legal_set
            wrapper, badge, btn = self._make_choice_card_block(
                card,
                116,
                164,
                on_click=lambda i=idx: self.submit_human_action(
                    Action(ActionType.ENLIST_PICK, i)
                ),
            )
            btn.setEnabled(enabled)
            pct = self._coach_pct_for(action, prefer_win=True) if enabled else None
            rec = bool(enabled and self._coach_top_action == action)
            if pct is not None:
                txt = (
                    f"★ Go 胜率 {_fmt_coach_pct(pct)}"
                    if rec
                    else f"Go 胜率 {_fmt_coach_pct(pct)}"
                )
            else:
                txt = ""
            _style_coach_badge_label(badge, txt, recommended=rec)
            btn.setProperty("coachRec", rec)
            btn.set_selected(rec)
            self.enlist_cards_layout.addWidget(wrapper)
            self.enlist_buttons.append(btn)
            self.enlist_badges.append(badge)

    def _make_choice_card_block(
        self,
        card: Card,
        width: int,
        height: int,
        on_click: Any,
    ) -> Tuple[QWidget, QLabel, CardChoiceButton]:
        wrapper = QWidget()
        v = QVBoxLayout(wrapper)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        v.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge = QLabel("")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedHeight(20)
        _style_coach_badge_label(badge, "", recommended=False, visible=False)
        btn = CardChoiceButton(card, width, height, asset_loader=self.asset_loader)
        btn.clicked.connect(lambda _checked=False: on_click())
        v.addWidget(badge, alignment=Qt.AlignmentFlag.AlignCenter)
        v.addWidget(btn, alignment=Qt.AlignmentFlag.AlignCenter)
        return wrapper, badge, btn

    # ------------------------------------------------------------------
    # 商店刷新
    # ------------------------------------------------------------------

    def _refresh_shop_view(self, obs: Any) -> None:
        st = self.env.state
        p0 = st.players[0]
        cfg = self.env.config
        legal = self.env.legal_actions(0) if self.env.current_actor() == 0 else []
        legal_set = set(legal)

        # 顶部货架栏
        if cfg.shop_time_limit_enabled:
            timer_txt = f"⏱ {obs.shop_time_remaining:.1f}s"
        else:
            timer_txt = "⏱ 不限时"
        actions_left = max(
            0, int(cfg.max_shop_actions_per_round) - int(p0.shop_actions_taken)
        )
        self.lbl_shop_timer.setText(timer_txt)
        self.lbl_shop_actions.setText(f"剩余动作 {actions_left}")
        reg_owned = self.env.shop_engine.count_regular_slots(p0)
        show_half = (
            bool(cfg.first_regular_blessing_half_price_per_round)
            and not p0.bought_regular_blessing_this_round
            and reg_owned < int(cfg.regular_blessing_slots)
        )
        self.lbl_shop_first_buy.setVisible(show_half)

        # 侧栏
        for row, seat in zip(self.shop_player_rows, range(4)):
            p = st.players[seat]
            display_name = "P0 (你)" if seat == 0 else f"P{seat}"
            row.update_view(
                display_name,
                p.alive,
                p.hp_carrot,
                p.hp_max,
                p.shop_done if p.alive else False,
                is_self=(seat == 0),
            )
        self.lbl_shop_limit.setText(str(obs.base_point_limit))
        self.lbl_shop_extra.setText(
            f"+{obs.perm_extra_points}" if obs.perm_extra_points else "0"
        )
        self.lbl_shop_deck_summary.setText(f"🃏 牌库 {len(p0.deck_cards)} 张")

        pending = p0.pending_choice if self.env.current_actor() == 0 else None
        if pending is not None and pending.kind == "SHOP_PACK":
            self.shop_stack.setCurrentIndex(1)
            self._refresh_pack_subpage(pending, legal_set)
            return
        if pending is not None and pending.kind in (
            "SHOP_TARGET",
            "SHOP_CHANGE_EFFECT",
        ):
            self.shop_stack.setCurrentIndex(2)
            self._refresh_change_subpage(obs, pending, legal_set)
            return
        if pending is not None and pending.kind == "SHOP_CHOOSE_SUIT":
            self.shop_stack.setCurrentIndex(3)
            self._refresh_suit_subpage(obs, pending, legal_set)
            return

        self._last_change_candidates = []
        self.shop_stack.setCurrentIndex(0)
        self._refresh_shop_header_buttons(obs, legal_set)
        self._refresh_shelf(p0, legal_set)

    def _refresh_shop_header_buttons(self, obs: Any, legal_set: set) -> None:
        refresh_action = Action(ActionType.REFRESH)
        finish_action = Action(ActionType.FINISH_SHOP)
        self.btn_shop_refresh.setText(
            f"刷新 (¥{int(obs.shop_refresh_cost)})"
        )
        self.btn_shop_refresh.setEnabled(refresh_action in legal_set)
        self.btn_shop_finish.setText("结束购买 →")
        self.btn_shop_finish.setEnabled(finish_action in legal_set)

        # 刷新：官方白底
        rec = bool(
            refresh_action in legal_set
            and self._coach_top_action == refresh_action
        )
        pct = self._coach_prob_pct(refresh_action)
        self.btn_shop_refresh.setProperty("coachRec", rec)
        if rec and pct is not None:
            self.btn_shop_refresh.set_coach_badge(
                f"★ 推荐 {_fmt_coach_pct(pct)}", True
            )
        else:
            self.btn_shop_refresh.set_coach_badge("", False)
        border = "3px solid #FACC15" if rec else "1px solid #CBD5E1"
        self.btn_shop_refresh.setStyleSheet(
            "QPushButton { background-color: #F8FAFC; color: #111827; "
            f"border: {border}; border-radius: 9px; font-size: 13px; "
            "font-weight: 900; padding: 6px 12px; } "
            "QPushButton:hover:enabled { background-color: #FFFFFF; } "
            "QPushButton:disabled { background-color: #334155; color: #94A3B8; "
            "border: 1px solid #475569; }"
        )

        # 结束购买：官方红紫
        rec2 = bool(
            finish_action in legal_set
            and self._coach_top_action == finish_action
        )
        pct2 = self._coach_prob_pct(finish_action)
        self.btn_shop_finish.setProperty("coachRec", rec2)
        if rec2 and pct2 is not None:
            self.btn_shop_finish.set_coach_badge(
                f"★ 推荐 {_fmt_coach_pct(pct2)}", True
            )
        else:
            self.btn_shop_finish.set_coach_badge("", False)
        border2 = "3px solid #FACC15" if rec2 else "1px solid #F43F5E"
        self.btn_shop_finish.setStyleSheet(
            "QPushButton { background-color: #BE123C; color: #FFFFFF; "
            f"border: {border2}; border-radius: 9px; font-size: 13px; "
            "font-weight: 900; padding: 6px 12px; } "
            "QPushButton:hover:enabled { background-color: #9F1239; } "
            "QPushButton:disabled { background-color: #334155; color: #94A3B8; "
            "border: 1px solid #475569; }"
        )

    def _refresh_shelf(self, p0: Any, legal_set: set) -> None:
        for card in self.shop_card_widgets:
            try:
                self.shelf_grid.removeWidget(card)
            except Exception:
                pass
            card.hide()

        slot_count = len(p0.shop_items)
        start_col = max(0, (7 - slot_count) // 2)
        top_action = self._coach_top_action
        for idx in range(5):
            card = self.shop_card_widgets[idx]
            if idx >= slot_count:
                card.hide()
                continue
            item = p0.shop_items[idx]
            buy_action = Action(ActionType.BUY_SLOT, idx)
            lock_action = Action(ActionType.TOGGLE_LOCK, idx)
            coach_rec = bool(
                top_action in (buy_action, lock_action)
                and top_action is not None
            )
            coach_pct: Optional[float] = None
            if coach_rec and top_action is not None:
                coach_pct = self._coach_prob_pct(top_action)
            card.update_card(
                self.env,
                item,
                self.asset_loader,
                legal_set,
                coach_rec=coach_rec,
                coach_pct=coach_pct,
            )
            col = min(6, max(0, start_col + idx))
            self.shelf_grid.addWidget(card, 0, col)
            card.show()

    def _refresh_pack_subpage(self, pending: Any, legal_set: set) -> None:
        _clear_layout(self.pack_cards_layout)
        self.pack_card_buttons = []
        self.pack_buttons = self.pack_card_buttons
        self.pack_badges = []
        self.pack_card_wrappers = []
        pack_title = str(pending.meta.get("pack_title", "卡包"))
        self.lbl_pack_title.setText(
            f"打开【{pack_title}】：点击 1 张收入牌库，或跳过"
        )
        skip_action = Action(ActionType.PACK_SKIP)
        skip_enabled = skip_action in legal_set
        skip_pct = self._coach_prob_pct(skip_action) if skip_enabled else None
        skip_rec = bool(
            skip_enabled and self._coach_top_action == skip_action
        )
        self._style_skip_button(
            self.btn_pack_skip, skip_enabled, skip_rec, skip_pct
        )

        for idx, card in enumerate(list(pending.cards)[:3]):
            action = Action(ActionType.PACK_PICK, idx)
            enabled = action in legal_set
            wrapper, badge, btn = self._make_choice_card_block(
                card,
                130,
                185,
                on_click=lambda i=idx: self.submit_human_action(
                    Action(ActionType.PACK_PICK, i)
                ),
            )
            btn.setEnabled(enabled)
            pct = self._coach_prob_pct(action) if enabled else None
            rec = bool(enabled and self._coach_top_action == action)
            txt = (
                f"★ 🧠 Go 推荐 {_fmt_coach_pct(pct)}"
                if rec
                else f"🧠 Go 推荐 {_fmt_coach_pct(pct)}"
            ) if pct is not None else ""
            _style_coach_badge_label(badge, txt, recommended=rec)
            btn.setProperty("coachRec", rec)
            btn.set_selected(rec)
            self.pack_cards_layout.addWidget(wrapper)
            self.pack_card_buttons.append(btn)
            self.pack_badges.append(badge)
            self.pack_card_wrappers.append(wrapper)

    def _style_skip_button(
        self,
        btn: ActionButton,
        enabled: bool,
        rec: bool = False,
        pct: Optional[float] = None,
    ) -> None:
        border = "3px solid #FACC15" if rec else "1px solid #F43F5E"
        btn.setStyleSheet(
            "QPushButton { background-color: #BE123C; color: #FFFFFF; "
            f"border: {border}; border-radius: 9px; font-size: 13px; "
            "font-weight: 900; padding: 6px 14px; } "
            "QPushButton:hover:enabled { background-color: #9F1239; } "
            "QPushButton:disabled { background-color: #334155; color: #94A3B8; "
            "border: 1px solid #475569; }"
        )
        btn.setEnabled(enabled)
        btn.setProperty("coachRec", bool(rec))
        if rec and pct is not None:
            btn.set_coach_badge(f"★ 推荐 {_fmt_coach_pct(pct)}", True)
        else:
            btn.set_coach_badge("", False)

    def _effect_icon_and_label(self, eff: Any) -> Tuple[str, str]:
        if isinstance(eff, (list, tuple)) and len(eff) >= 3:
            typ, val, label = str(eff[0]), str(eff[1]), str(eff[2])
        else:
            typ, val, label = "", "", str(eff)
        if typ == "delete":
            icon = "🗑"
        elif typ == "rank":
            icon = "🔢"
        elif typ == "suit":
            icon = {
                "spades": "♠",
                "hearts": "♥",
                "diamonds": "♦",
                "clubs": "♣",
            }.get(val, "♠")
        elif typ == "enchant":
            icon = {
                "gold": "✨",
                "kingdom": "👑",
                "wild": "🌈",
                "rewind": "⏳",
            }.get(val, "✦")
        else:
            icon = "⚙"
        return icon, label

    def _refresh_change_subpage(
        self, obs: Any, pending: Any, legal_set: set
    ) -> None:
        st = self.env.state
        p0 = st.players[0]
        change_title = str(pending.meta.get("change_title", "变化卡"))
        effects = list(pending.meta.get("effects", []))
        is_target_phase = pending.kind == "SHOP_TARGET"
        coach_on = bool(self.chk_coach.isChecked())

        skip_action = (
            Action(ActionType.SELECT_CARD_SKIP)
            if is_target_phase
            else Action(ActionType.CHANGE_EFFECT_SKIP)
        )
        self.btn_change_skip.setText("放弃")
        skip_enabled = skip_action in legal_set
        skip_pct = self._coach_prob_pct(skip_action) if skip_enabled else None
        skip_rec = bool(
            skip_enabled and self._coach_top_action == skip_action
        )
        self._style_skip_button(
            self.btn_change_skip, skip_enabled, skip_rec, skip_pct
        )

        # 阶段 1：先确定候选牌 / 本地暂选状态 / 暂选牌的 4 效果实时预览建议
        selected_idx: Optional[int] = None
        selected_card: Optional[Card] = None
        preview_advice: Optional[CoachAdvice] = None
        preview_probs: Dict[Action, float] = {}
        preview_option_by_action: Dict[Action, Any] = {}
        preview_top_action: Optional[Action] = None
        if is_target_phase:
            idxs = list(pending.meta.get("deck_indices", []))
            if not idxs:
                idxs = list(range(len(p0.deck_cards)))
            candidates: List[Tuple[int, Card]] = []
            for pos, deck_idx in enumerate(idxs):
                card = (
                    pending.cards[pos]
                    if pos < len(pending.cards)
                    else p0.deck_cards[int(deck_idx)]
                )
                candidates.append((int(deck_idx), card))
            self._last_change_candidates = candidates
            valid_idxs = {int(d) for d, _ in candidates}
            raw_selected = self._selected_change_deck_idx
            if raw_selected is not None and int(raw_selected) in valid_idxs:
                selected_idx = int(raw_selected)
                self._selected_change_deck_idx = selected_idx
                selected_card = next(
                    (
                        c
                        for d, c in candidates
                        if int(d) == selected_idx
                    ),
                    None,
                )
            else:
                selected_idx = None
                self._selected_change_deck_idx = None
            target_index: Optional[int] = None
            if selected_idx is not None and coach_on:
                preview_advice = self._preview_change_effect_advice(selected_idx)
                if preview_advice is not None:
                    for opt in preview_advice.options:
                        preview_probs[opt.action] = float(opt.prob)
                        preview_option_by_action[opt.action] = opt
                    effect_opts = [
                        opt
                        for opt in preview_advice.options
                        if opt.action.kind == ActionType.CHANGE_EFFECT_PICK
                    ]
                    if effect_opts:
                        preview_top_action = effect_opts[0].action
                    self._last_coach_advice = preview_advice
                    self.coach_advice = preview_advice
                    sel_txt = (
                        _format_card_text(selected_card)
                        if selected_card is not None
                        else f"#{selected_idx}"
                    )
                    self.shop_coach_card.update_advice(
                        preview_advice,
                        True,
                        "SHOP",
                        context=(
                            f"变化卡效果预览：已暂选 {sel_txt} · "
                            f"金币 {int(p0.gold)}"
                        ),
                    )
        else:
            target_index = pending.meta.get("target_index")
            if target_index is None and pending.meta.get("deck_index") is not None:
                target_index = pending.meta.get("deck_index")
            if self._last_change_candidates:
                candidates = list(self._last_change_candidates)
            else:
                target_card = pending.cards[0] if pending.cards else None
                candidates = (
                    [(int(target_index or 0), target_card)]
                    if target_card is not None
                    else []
                )

        # 标题与提示（阶段 1 强调可自由改选；阶段 2 兼容外部直接注入）
        if is_target_phase:
            if selected_idx is None or selected_card is None:
                self.lbl_change_title.setText(
                    f"【{change_title}】先点右侧任选 1 张目标牌"
                    "（可随时点其他牌改选），再点左侧效果确认"
                )
                self.lbl_effects_title.setText(
                    "预抽变化效果（先点右侧选 1 张牌）"
                )
            else:
                self.lbl_change_title.setText(
                    f"【{change_title}】已选中 "
                    f"{_format_card_text(selected_card)}，"
                    "点左侧效果执行或点其他牌更换目标（再点一次取消）"
                )
                self.lbl_effects_title.setText(
                    "预抽变化效果（已按当前暂选牌实时 Go 预测）"
                )
        else:
            target_txt = ""
            if pending.cards:
                target_txt = _format_card_text(pending.cards[0])
            self.lbl_change_title.setText(
                f"【{change_title}】阶段 2/2：已选目标 {target_txt}，"
                "请选择 1 项变化效果"
            )
            self.lbl_effects_title.setText("选择变化效果（4 选 1）")

        # 左侧 4 项预抽变化效果
        for idx, btn in enumerate(self.effect_buttons):
            if idx < len(effects):
                eff = effects[idx]
                icon, label = self._effect_icon_and_label(eff)
                btn.setVisible(True)
                if is_target_phase:
                    if selected_idx is None:
                        btn.setEnabled(False)
                        btn.setText(f"{icon} {label}\n（先点右侧选 1 张牌）")
                        btn.setProperty("coachRec", False)
                        btn.setToolTip("先点右侧任选 1 张目标牌，再点效果执行")
                        btn.setStyleSheet(
                            "QPushButton { background-color: #0B0F17; "
                            "color: #94A3B8; border: 1px solid #1E293B; "
                            "border-radius: 9px; padding: 4px 8px; "
                            "font-size: 12px; font-weight: bold; }"
                        )
                    else:
                        btn.setEnabled(True)
                        action = Action(ActionType.CHANGE_EFFECT_PICK, idx)
                        preview_pct = preview_probs.get(action)
                        if preview_pct is not None:
                            raw_pct = preview_pct * 100.0
                            pct_txt = (
                                "<1%" if raw_pct < 1.0 else f"{raw_pct:.0f}%"
                            )
                        else:
                            pct_txt = None
                        rec = bool(
                            preview_top_action is not None
                            and preview_top_action == action
                        )
                        if pct_txt is not None:
                            rec_txt = (
                                f"★ 🧠 Go 推荐 {pct_txt}"
                                if rec
                                else f"🧠 Go 推荐 {pct_txt}"
                            )
                        else:
                            rec_txt = "（点击确认此效果）"
                        btn.setText(f"{icon} {label}\n{rec_txt}".strip())
                        btn.setProperty("coachRec", rec)
                        opt = preview_option_by_action.get(action)
                        if opt is not None:
                            btn.setToolTip(
                                f"{opt.label} · Go 推荐 "
                                f"{opt.prob * 100:.1f}%"
                            )
                        border = (
                            "3px solid #FACC15"
                            if rec
                            else "1px solid #334155"
                        )
                        btn.setStyleSheet(
                            "QPushButton { background-color: #111827; "
                            "color: #E2E8F0; "
                            f"border: {border}; border-radius: 9px; "
                            "padding: 4px 8px; font-size: 12px; "
                            "font-weight: bold; } "
                            "QPushButton:hover:enabled { border-color: #FACC15; "
                            "color: #FACC15; } "
                            "QPushButton:disabled { color: #64748B; "
                            "border-color: #1E293B; background-color: #0B0F17; }"
                        )
                else:
                    action = Action(ActionType.CHANGE_EFFECT_PICK, idx)
                    enabled = action in legal_set
                    btn.setEnabled(enabled)
                    pct = self._coach_prob_pct(action) if enabled else None
                    rec = bool(
                        enabled and self._coach_top_action == action
                    )
                    txt = (
                        f"{icon} {label}\n"
                        + (
                            f"★ 🧠 Go 推荐 {_fmt_coach_pct(pct)}"
                            if rec
                            else (
                                f"🧠 Go 推荐 {_fmt_coach_pct(pct)}"
                                if pct is not None
                                else ""
                            )
                        )
                    ).strip()
                    btn.setText(txt)
                    btn.setProperty("coachRec", rec)
                    border = "3px solid #FACC15" if rec else "1px solid #334155"
                    btn.setStyleSheet(
                        "QPushButton { background-color: #111827; color: #E2E8F0; "
                        f"border: {border}; border-radius: 9px; padding: 4px 8px; "
                        "font-size: 12px; font-weight: bold; } "
                        "QPushButton:hover:enabled { border-color: #FACC15; "
                        "color: #FACC15; } "
                        "QPushButton:disabled { color: #64748B; "
                        "border-color: #1E293B; background-color: #0B0F17; }"
                    )
            else:
                btn.setVisible(False)
                btn.setEnabled(False)
                btn.setText("—")
                btn.setProperty("coachRec", False)
        self._effect_buttons = self.effect_buttons

        # 候选牌列表（两排 4+3）
        _clear_layout(self.change_top_layout)
        _clear_layout(self.change_bottom_layout)
        self.target_card_buttons = []
        self._target_card_buttons = self.target_card_buttons
        self.target_badges = []

        for pos, (deck_idx, card) in enumerate(candidates[:7]):
            if is_target_phase:
                wrapper, badge, btn = self._make_choice_card_block(
                    card,
                    124,
                    176,
                    on_click=lambda i=deck_idx: self._on_target_card_clicked(
                        int(i)
                    ),
                )
                btn.setEnabled(True)
                is_selected = bool(
                    selected_idx is not None
                    and int(deck_idx) == int(selected_idx)
                )
                if is_selected:
                    _style_coach_badge_label(
                        badge,
                        "✓ 已选目标（点他牌可改选）",
                        recommended=True,
                    )
                    btn.set_selected(True)
                    btn.setProperty("coachRec", True)
                else:
                    action = Action(ActionType.SELECT_CARD, int(deck_idx))
                    pct = self._coach_prob_pct(action)
                    rec = bool(self._coach_top_action == action)
                    pct_txt = (
                        (
                            "<1%"
                            if pct < 1.0
                            else f"{pct:.0f}%"
                        )
                        if pct is not None
                        else ""
                    )
                    txt = (
                        f"★ 🧠 Go 推荐 {pct_txt}"
                        if rec and pct is not None
                        else (
                            f"🧠 Go 推荐 {pct_txt}"
                            if pct is not None
                            else ""
                        )
                    )
                    _style_coach_badge_label(badge, txt, recommended=rec)
                    btn.setProperty("coachRec", rec)
                    btn.set_selected(False)
                btn.setProperty("changeSelected", is_selected)
            else:
                is_selected = (
                    target_index is not None and int(deck_idx) == int(target_index)
                )
                wrapper, badge, btn = self._make_choice_card_block(
                    card, 124, 176, on_click=lambda: None
                )
                btn.setEnabled(False)
                txt = "✓ 已选目标" if is_selected else ""
                _style_coach_badge_label(badge, txt, recommended=is_selected)
                btn.setProperty("coachRec", is_selected)
                btn.set_selected(is_selected)
            if pos < 4:
                self.change_top_layout.addWidget(wrapper)
            else:
                self.change_bottom_layout.addWidget(wrapper)
            self.target_card_buttons.append(btn)
            self.target_badges.append(badge)
        self._target_card_buttons = self.target_card_buttons
        self._target_buttons = self.target_card_buttons
        self.btn_target_skip = self.btn_change_skip
        self.btn_effect_skip = self.btn_change_skip

    def _refresh_suit_subpage(
        self, obs: Any, pending: Any, legal_set: set
    ) -> None:
        bid = str(pending.meta.get("blessing_id", ""))
        bname = str(
            pending.meta.get("blessing_name")
            or self.db.by_id.get(bid, {}).get("name", bid)
        )
        info = self.db.by_id.get(bid, {})
        desc = str(info.get("description", ""))
        counts = Counter(
            c.suit.value
            for c in self.env.state.players[0].deck_cards
            if c.suit != Suit.WILD and c.enchantment != "wild"
        )
        self.lbl_suit_title.setText(f"【{bname}】选择主花色")
        self.lbl_suit_hint.setText(
            f"{desc}\n请点击下方一张花色卡片确认绑定（牌库各花色张数见卡片）。"
        )
        for idx, btn in enumerate(self.suit_choice_buttons):
            action = Action(ActionType.CHOOSE_SUIT, idx)
            enabled = action in legal_set
            pct = self._coach_prob_pct(action) if enabled else None
            rec = bool(enabled and self._coach_top_action == action)
            count = int(counts.get(btn.suit.value, 0))
            btn.update_state(count, pct, enabled, rec)

    # ------------------------------------------------------------------
    # 终局页面
    # ------------------------------------------------------------------

    def _ranked_players(self) -> List[Any]:
        def _rank_key(p: Any) -> Tuple[int, int, int, int, int, int]:
            return (
                1 if p.alive else 0,
                p.hp_carrot,
                p.eliminated_round if p.eliminated_round is not None else 999,
                p.round_settled_score,
                p.gold,
                -p.seat,
            )

        return sorted(self.env.state.players, key=_rank_key, reverse=True)

    def _refresh_done_view(self) -> None:
        st = self.env.state
        ranked = self._ranked_players()
        winner = ranked[0] if ranked else None
        winner_seat = (
            int(st.winner_seats[0])
            if getattr(st, "winner_seats", None)
            else (winner.seat if winner is not None else None)
        )
        if winner_seat is not None:
            wname = "P0 (你)" if winner_seat == 0 else f"P{winner_seat}"
            self.lbl_done_banner.setText(
                f"🏆 对局结束 · 冠军：{wname}（共 {st.round_num} 轮）"
            )
        else:
            self.lbl_done_banner.setText("🏆 对局结束")
        rewards = self.env.config.terminal_rank_rewards
        self.done_table.setRowCount(len(ranked))
        for row_idx, pl in enumerate(ranked):
            seat_txt = "P0 (你)" if pl.seat == 0 else f"P{pl.seat}"
            hp_txt = (
                f"{pl.hp_carrot}/{pl.hp_max} (存活)"
                if pl.alive
                else f"0/{pl.hp_max} (R{pl.eliminated_round}淘汰)"
            )
            b_names = (
                "、".join(
                    self.db.by_id.get(bid, {}).get("name", bid)
                    for bid in pl.blessing_ids
                )
                or "无"
            )
            rew = rewards[row_idx] if row_idx < len(rewards) else 0.0
            cells = [
                f"第 {row_idx + 1} 名",
                seat_txt,
                hp_txt,
                f"🪙 {pl.gold}",
                b_names,
                f"{rew:+.2f}",
            ]
            for col_idx, txt in enumerate(cells):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                    if col_idx != 4
                    else Qt.AlignmentFlag.AlignLeft
                    | Qt.AlignmentFlag.AlignVCenter
                )
                self.done_table.setItem(row_idx, col_idx, item)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def _parse_cli_args(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="《终末地 · 巫数乱斗》巫术乱斗Go 单机版"
    )
    parser.add_argument(
        "--difficulty",
        choices=list(ALL_SUPPORTED_DIFFICULTY_KEYS),
        default="god",
        help="初始 AI 难度（默认 god=👑神；可选 god/master/mortal/cat 及旧版兼容键）",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="启动即开启默认混编桌（P1=👑神 / P2=⚔️大师 / P3=🧑凡人）",
    )
    parser.add_argument(
        "--pool",
        choices=["full51", "m2", "m1"],
        default="full51",
        help="初始祝福池（默认 full51）",
    )
    parser.add_argument(
        "--shop-timer",
        dest="shop_timer",
        choices=["strict60", "normal90", "off"],
        default="strict60",
        help="商店限时预设（默认 strict60 实机严格 60s）",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_cli_args(argv)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei UI", 10))
    win = WitchcraftGoWindow(
        initial_difficulty=args.difficulty,
        initial_mixed_seats=bool(getattr(args, "mixed", False)),
        initial_pool=args.pool,
        shop_timer=args.shop_timer,
    )
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
