from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PyQt6.QtCore import QPoint, QRect, QSize, Qt
from PyQt6.QtGui import QFont, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLayout,
    QLayoutItem,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.models import VALID_RANKS, Card, Suit
from core.shop_advisor import BlessingDB, ShopRecommendation, evaluate_shop_plan
from core.solver import solve_turn
from sim import (
    Action,
    ActionType,
    ActorCriticNet,
    CoachAdvice,
    FULL_IMPLEMENTED_BLESSINGS,
    HeuristicBot,
    ISMCTSBot,
    ISMCTSConfig,
    M1_IMPLEMENTED_BLESSINGS,
    M2_IMPLEMENTED_BLESSINGS,
    PlayerObservation,
    PlayerSimState,
    RLBot,
    RandomBot,
    SimRulesConfig,
    WitchcraftBrawlEnv,
    WitchcraftGoCoach,
)
from sim.blessings_engine import (
    CHOOSE_SUIT_ORDER,
    SUIT_CHOICE_BLESSINGS,
    apply_blessing_suit_choice,
    ensure_blessing_params,
)
from sim.state import PendingChoice
from ui.asset_loader import (
    CapturedAssetLoader,
    discover_rl_checkpoints,
    safe_asset_slug,
)

_ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_BLESSINGS_PATH = _ROOT_DIR / "data" / "blessings.json"
_TITLE_DEV = "《巫术乱斗》Headless 模拟器 · 规则实测交互台"
_TITLE_STANDALONE = "《终末地 · 巫数乱斗》离线单机客户端 v1"
_DIFFICULTY_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("新手 (随机)", "random"),
    ("进阶 (规则启发)", "heuristic"),
    ("大师 (ISMCTS)", "ismcts"),
    ("宗师 (RL+ISMCTS)", "rl_ismcts"),
)

_ENCHANT_META: Dict[str, Tuple[str, str, str]] = {
    "gold": ("黄金", "#FACC15", "#111827"),
    "kingdom": ("王国", "#38BDF8", "#082F49"),
    "wild": ("多彩", "#E879F9", "#2E1065"),
    "rewind": ("回溯", "#34D399", "#064E3B"),
}

_PHASE_CN: Dict[str, str] = {
    "TABLE": "牌桌阶段(TABLE)",
    "SHOP": "商店阶段(SHOP)",
    "DONE": "终局结算(DONE)",
}

_SUIT_ITEMS: List[Tuple[str, Suit]] = [
    ("♠ 黑桃", Suit.SPADES),
    ("♥ 红桃", Suit.HEARTS),
    ("♦ 方块", Suit.DIAMONDS),
    ("♣ 梅花", Suit.CLUBS),
]

_ENCH_ITEMS: List[Tuple[str, Optional[str]]] = [
    ("无附术", None),
    ("rewind (回溯)", "rewind"),
    ("gold (黄金)", "gold"),
    ("kingdom (王国)", "kingdom"),
    ("wild (多彩)", "wild"),
]

_SHOP_ACTION_COLORS: Dict[str, Tuple[str, str]] = {
    "必买": ("#10B981", "#052E16"),
    "强烈推荐": ("#34D399", "#052E16"),
    "买不起先锁定": ("#F59E0B", "#1F1300"),
    "已锁定(攒钱买)": ("#FBBF24", "#1F1300"),
    "推荐": ("#38BDF8", "#082F49"),
    "可考虑": ("#64748B", "#F8FAFC"),
    "慎占槽/跳过": ("#475569", "#E2E8F0"),
    "冲突避坑": ("#EF4444", "#FFFFFF"),
    "槽满不可买": ("#7F1D1D", "#FECACA"),
    "已持有/跳过": ("#334155", "#94A3B8"),
}

_BLESSING_SUIT_PARAM_KEY: Dict[str, str] = {
    "morph_suit": "morph_suit",
    "converge_suit": "converge_suit",
    "grow_strong": "grow_strong_suit",
}


def _suit_badge_from_value(value: Any) -> str:
    """把绑定的花色值（spades/hearts/...）格式化为 '♠黑桃' 徽标。"""
    if value is None:
        return ""
    try:
        s = Suit(str(value))
    except ValueError:
        return str(value)
    return f"{s.symbol}{s.cn_name}"


def _bound_suit_badge(blessing_id: str, params: Dict[str, Any]) -> str:
    key = _BLESSING_SUIT_PARAM_KEY.get(blessing_id)
    if not key:
        return ""
    val = params.get(key)
    if not val:
        return ""
    return f" [主色: {_suit_badge_from_value(val)}]"

_DARK_QSS = """
QMainWindow, QWidget#RootWidget {
    background-color: #0D1117;
    color: #E6EDF3;
    font-family: "Microsoft YaHei UI", "PingFang SC", "SimHei", sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #131922;
    border: 1px solid #263042;
    border-radius: 8px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: bold;
    color: #93C5FD;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}
QFrame.PanelCard {
    background-color: #161E29;
    border: 1px solid #2A3649;
    border-radius: 8px;
}
QFrame.ShopCard {
    background-color: #161E29;
    border: 1px solid #2E3B4E;
    border-radius: 10px;
}
QFrame.PokerCard {
    background-color: #1E293B;
    border: 1px solid #475569;
    border-radius: 7px;
}
QFrame.PokerCardSmall {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 5px;
}
QLabel {
    color: #E6EDF3;
}
QPushButton {
    background-color: #1F2937;
    color: #F1F5F9;
    border: 1px solid #374151;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover:enabled {
    background-color: #2B394D;
    border-color: #60A5FA;
}
QPushButton:pressed:enabled {
    background-color: #1E3A5F;
}
QPushButton:disabled {
    background-color: #111827;
    color: #4B5563;
    border-color: #1F2937;
}
QPushButton#PrimaryDrawBtn {
    background-color: #0284C7;
    color: #FFFFFF;
    border: 1px solid #38BDF8;
    font-size: 15px;
    padding: 10px 24px;
}
QPushButton#PrimaryDrawBtn:hover:enabled {
    background-color: #0369A1;
}
QPushButton#PrimaryStandBtn {
    background-color: #D97706;
    color: #FFFFFF;
    border: 1px solid #FBBF24;
    font-size: 15px;
    padding: 10px 24px;
}
QPushButton#PrimaryStandBtn:hover:enabled {
    background-color: #B45309;
}
QPushButton#RewindKeepBtn {
    background-color: #059669;
    color: #FFFFFF;
    border: 1px solid #34D399;
    font-size: 14px;
    padding: 9px 18px;
}
QPushButton#RewindDiscardBtn {
    background-color: #7C3AED;
    color: #FFFFFF;
    border: 1px solid #C084FC;
    font-size: 14px;
    padding: 9px 18px;
}
QPushButton#AccentBtn {
    background-color: #1D4ED8;
    color: #FFFFFF;
    border: 1px solid #60A5FA;
}
QPushButton#AccentBtn:hover:enabled {
    background-color: #1E40AF;
}
QPushButton#FinishShopBtn {
    background-color: #059669;
    color: #FFFFFF;
    border: 1px solid #34D399;
    padding: 8px 18px;
    font-size: 14px;
}
QComboBox, QSpinBox {
    background-color: #161E29;
    color: #F1F5F9;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 4px 8px;
    min-height: 24px;
}
QComboBox QAbstractItemView {
    background-color: #161E29;
    color: #F1F5F9;
    selection-background-color: #2563EB;
}
QCheckBox {
    color: #CBD5E1;
    spacing: 6px;
}
QTabWidget::pane {
    border: 1px solid #263042;
    background-color: #131922;
    border-radius: 6px;
}
QTabBar::tab {
    background-color: #161E29;
    color: #94A3B8;
    border: 1px solid #263042;
    padding: 6px 12px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}
QTabBar::tab:selected {
    background-color: #1E293B;
    color: #F8FAFC;
    border-bottom-color: #1E293B;
}
QPlainTextEdit {
    background-color: #0B1017;
    color: #D1D5DB;
    border: 1px solid #263042;
    border-radius: 6px;
    font-family: "Consolas", "Microsoft YaHei UI", monospace;
    font-size: 12px;
}
QTableWidget {
    background-color: #131922;
    color: #E6EDF3;
    gridline-color: #263042;
    border: 1px solid #263042;
    border-radius: 6px;
}
QHeaderView::section {
    background-color: #1E293B;
    color: #93C5FD;
    padding: 6px;
    border: 1px solid #263042;
    font-weight: bold;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
"""


class FlowLayout(QLayout):
    """自动换行流式布局（支持 3~15+ 张手牌与牌库网格自适应缩放）。"""

    def __init__(self, parent: Optional[QWidget] = None, margin: int = 4, spacing: int = 6) -> None:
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
        effective = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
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


def _suit_color(suit: Suit) -> str:
    if suit in (Suit.HEARTS, Suit.DIAMONDS):
        return "#FF4D8D"
    if suit == Suit.WILD:
        return "#E879F9"
    return "#E2F1FF"


def _format_card_text(card: Card) -> str:
    ench_cn = _ENCHANT_META[card.enchantment][0] if card.enchantment in _ENCHANT_META else ""
    if ench_cn:
        return f"{card.suit.symbol}{card.rank}[{ench_cn}]"
    return f"{card.suit.symbol}{card.rank}"


def _format_card_paren(card: Card) -> str:
    ench_cn = _ENCHANT_META[card.enchantment][0] if card.enchantment in _ENCHANT_META else ""
    base = f"{card.suit.symbol}{card.rank}"
    return f"{base}({ench_cn})" if ench_cn else base


def _make_poker_card_widget(
    card: Card,
    compact: bool = False,
    asset_loader: Optional[CapturedAssetLoader] = None,
) -> QFrame:
    frame = QFrame()
    frame.setProperty("class", "PokerCardSmall" if compact else "PokerCard")
    color = _suit_color(card.suit)

    if compact:
        frame.setFixedSize(64, 56)
        img_w, img_h = 54, 34
    else:
        frame.setFixedSize(78, 96)
        img_w, img_h = 68, 70

    border_color = "#475569"
    if card.enchantment in _ENCHANT_META:
        border_color = _ENCHANT_META[card.enchantment][1]
    frame.setStyleSheet(
        f"QFrame {{ background-color: #1E293B; border: 1.5px solid {border_color}; border-radius: 7px; }}"
    )

    card_pixmap = (
        asset_loader.get_card_pixmap(card, img_w, img_h)
        if asset_loader is not None
        else None
    )

    lay = QVBoxLayout(frame)
    lay.setContentsMargins(3, 3, 3, 3)
    lay.setSpacing(1 if card_pixmap is not None else 2)

    if card_pixmap is not None:
        lbl_img = QLabel()
        lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_img.setStyleSheet("border: none; background: transparent;")
        lbl_img.setPixmap(card_pixmap)
        lay.addWidget(lbl_img, 1)

        if card.enchantment in _ENCHANT_META:
            cn, bg, fg = _ENCHANT_META[card.enchantment]
            badge_txt = f"{card.suit.symbol}{card.rank}·{cn}" if not compact else f"{card.suit.symbol}{card.rank}"
            lbl_badge = QLabel(badge_txt)
            lbl_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_badge.setStyleSheet(
                f"background-color: {bg}; color: {fg}; border-radius: 3px; "
                f"font-size: {'9px' if compact else '10px'}; font-weight: bold; padding: 1px 2px; border: none;"
            )
            lay.addWidget(lbl_badge)
        else:
            lbl_badge = QLabel(f"{card.suit.symbol}{card.rank}")
            lbl_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_badge.setStyleSheet(
                f"background-color: #0F172A; color: {color}; border-radius: 3px; "
                f"font-size: {'9px' if compact else '10px'}; font-weight: bold; padding: 1px 2px; border: none;"
            )
            lay.addWidget(lbl_badge)
        frame.setToolTip(_format_card_text(card))
        return frame

    lbl_main = QLabel(f"{card.suit.symbol} {card.rank}")
    lbl_main.setAlignment(Qt.AlignmentFlag.AlignCenter)
    font_px = 13 if compact else 17
    lbl_main.setStyleSheet(f"color: {color}; font-weight: bold; font-size: {font_px}px; border: none;")
    lay.addWidget(lbl_main)

    if not compact:
        lbl_val = QLabel(f"{card.base_value}点" if not card.is_ace else "1/11点")
        lbl_val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_val.setStyleSheet("color: #94A3B8; font-size: 10px; border: none;")
        lay.addWidget(lbl_val)

    if card.enchantment in _ENCHANT_META:
        cn, bg, fg = _ENCHANT_META[card.enchantment]
        lbl_ench = QLabel(cn)
        lbl_ench.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_ench.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border-radius: 3px; "
            f"font-size: {'10px' if compact else '11px'}; font-weight: bold; padding: 1px 3px; border: none;"
        )
        lay.addWidget(lbl_ench)
    else:
        lbl_plain = QLabel("普通" if not compact else " ")
        lbl_plain.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_plain.setStyleSheet("color: #64748B; font-size: 10px; border: none;")
        lay.addWidget(lbl_plain)

    frame.setToolTip(_format_card_text(card))
    return frame


def _reconcile_table_decks(player: PlayerSimState) -> None:
    """沙盒在牌桌阶段改动 deck_cards（如授勋/精英化/变形）后，保持 hand+remaining+discarded+pending == deck_cards 守恒。"""
    pending_cards: List[Card] = []
    if player.pending_choice is not None and player.pending_choice.kind in ("TABLE_REWIND", "TABLE_ENLIST"):
        pending_cards = list(player.pending_choice.cards)

    pool = Counter(player.deck_cards)

    def _keep_valid(seq: List[Card]) -> List[Card]:
        kept: List[Card] = []
        for c in seq:
            if pool[c] > 0:
                pool[c] -= 1
                kept.append(c)
        return kept

    player.hand = _keep_valid(player.hand)
    player.discarded = _keep_valid(player.discarded)
    if player.pending_choice is not None and player.pending_choice.kind in ("TABLE_REWIND", "TABLE_ENLIST"):
        player.pending_choice.cards = _keep_valid(pending_cards)

    rem: List[Card] = []
    for c in player.deck_cards:
        if pool[c] > 0:
            pool[c] -= 1
            rem.append(c)
    player.remaining_deck = rem


class _OpponentCardWidget(QFrame):
    """上方单个对手信息卡片（P1 / P2 / P3）。"""

    def __init__(self, seat: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.seat = seat
        self.setProperty("class", "PanelCard")
        self.setStyleSheet(
            "QFrame { background-color: #161E29; border: 1px solid #2A3649; border-radius: 8px; }"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(5)

        top_row = QHBoxLayout()
        self.lbl_name = QLabel(f"P{seat}")
        self.lbl_name.setStyleSheet("font-size: 15px; font-weight: bold; color: #F8FAFC; border: none;")
        self.lbl_start = QLabel("⚑起始")
        self.lbl_start.setStyleSheet(
            "background-color: #F59E0B; color: #111827; border-radius: 4px; "
            "padding: 1px 6px; font-size: 11px; font-weight: bold; border: none;"
        )
        self.lbl_start.hide()
        self.lbl_status = QLabel("决策中")
        self.lbl_status.setStyleSheet(
            "background-color: #1D4ED8; color: #FFFFFF; border-radius: 4px; "
            "padding: 2px 7px; font-size: 11px; font-weight: bold; border: none;"
        )
        top_row.addWidget(self.lbl_name)
        top_row.addWidget(self.lbl_start)
        top_row.addStretch(1)
        top_row.addWidget(self.lbl_status)
        lay.addLayout(top_row)

        self.lbl_stats = QLabel("萝卜 10/10 | 💰 3 | 点数 ?/21 | 牌库 10")
        self.lbl_stats.setWordWrap(True)
        self.lbl_stats.setStyleSheet("color: #CBD5E1; font-size: 12px; border: none;")
        lay.addWidget(self.lbl_stats)

        bless_row = QWidget()
        bless_row.setStyleSheet("border: none; background: transparent;")
        self.blessings_layout = FlowLayout(bless_row, margin=0, spacing=4)
        lay.addWidget(bless_row)

        self.god_box = QWidget()
        self.god_box.setStyleSheet("border: none; background-color: #0F172A; border-radius: 5px;")
        god_lay = QVBoxLayout(self.god_box)
        god_lay.setContentsMargins(6, 5, 6, 5)
        god_lay.setSpacing(4)
        self.lbl_god_top = QLabel("上帝视角 · 牌堆顶: -")
        self.lbl_god_top.setStyleSheet("color: #FBBF24; font-size: 11px; font-weight: bold; border: none;")
        god_lay.addWidget(self.lbl_god_top)
        god_cards_host = QWidget()
        god_cards_host.setStyleSheet("border: none; background: transparent;")
        self.god_cards_layout = FlowLayout(god_cards_host, margin=0, spacing=4)
        god_lay.addWidget(god_cards_host)
        self.god_box.hide()
        lay.addWidget(self.god_box)

    def update_view(
        self,
        env: WitchcraftBrawlEnv,
        obs: PlayerObservation,
        db: BlessingDB,
        god_view: bool,
        asset_loader: Optional[CapturedAssetLoader] = None,
    ) -> None:
        p = env.state.players[self.seat]
        ov = next((o for o in obs.opponents if o.seat == self.seat), None)
        is_start = env.state.start_player_seat == self.seat
        self.lbl_start.setVisible(is_start)

        if god_view:
            alive = p.alive
            hp, hp_max = p.hp_carrot, p.hp_max
            gold = p.gold
            score_val: Optional[int] = p.current_raw_score() if env.state.phase == "TABLE" else p.round_settled_score
            limit_val = p.round_limit if env.state.phase == "TABLE" else p.base_point_limit
            extra_val = p.round_extra_points if env.state.phase == "TABLE" else p.perm_extra_points
            dec_done = p.decision_done
            busted = p.is_busted
            rem_cnt = len(p.remaining_deck)
            deck_tot = len(p.deck_cards)
            bids = list(p.blessing_ids)
        elif ov is not None:
            alive = ov.alive
            hp, hp_max = ov.hp_carrot, ov.hp_max
            gold = ov.gold
            score_val = ov.visible_score
            limit_val = ov.point_limit
            extra_val = ov.extra_points
            dec_done = ov.decision_done
            busted = ov.is_busted
            rem_cnt = max(0, ov.deck_total - ov.hand_count)
            deck_tot = ov.deck_total
            bids = list(ov.blessing_ids)
        else:
            alive = p.alive
            hp, hp_max = p.hp_carrot, p.hp_max
            gold = p.gold
            score_val = None
            limit_val = p.round_limit
            extra_val = p.round_extra_points
            dec_done = p.decision_done
            busted = p.is_busted
            rem_cnt = len(p.remaining_deck)
            deck_tot = len(p.deck_cards)
            bids = list(p.blessing_ids)

        if not alive:
            status_txt, status_bg, status_fg = "已淘汰", "#7F1D1D", "#FECACA"
        elif busted:
            status_txt, status_bg, status_fg = "已爆牌", "#DC2626", "#FFFFFF"
        elif dec_done:
            status_txt, status_bg, status_fg = "已停牌", "#059669", "#FFFFFF"
        else:
            status_txt, status_bg, status_fg = "决策中", "#2563EB", "#FFFFFF"

        self.lbl_status.setText(status_txt)
        self.lbl_status.setStyleSheet(
            f"background-color: {status_bg}; color: {status_fg}; border-radius: 4px; "
            "padding: 2px 7px; font-size: 11px; font-weight: bold; border: none;"
        )

        score_str = "?" if score_val is None else str(score_val)
        extra_str = f" (+{extra_val})" if extra_val else ""
        self.lbl_stats.setText(
            f"🥕 {hp}/{hp_max}  |  💰 {gold}  |  点数 {score_str}/{limit_val}{extra_str}  |  牌库剩 {rem_cnt}/{deck_tot}张"
        )

        _clear_layout(self.blessings_layout)
        if not bids:
            lbl_none = QLabel("祝福: 无")
            lbl_none.setStyleSheet("color: #64748B; font-size: 11px; border: none;")
            self.blessings_layout.addWidget(lbl_none)
        else:
            for bid in bids:
                binfo = db.by_id.get(bid, {})
                bname = binfo.get("name", bid)
                bdesc = binfo.get("description", "")
                occ = binfo.get("occupies_slot", True)
                tag = QLabel(bname)
                bg = "#1E3A5F" if occ else "#4C1D95"
                fg = "#BAE6FD" if occ else "#E9D5FF"
                tag.setStyleSheet(
                    f"background-color: {bg}; color: {fg}; border-radius: 4px; "
                    "padding: 2px 6px; font-size: 11px; border: none;"
                )
                tag.setToolTip(f"【{bname}】({'占槽' if occ else '额外不占槽'})\n{bdesc}")
                self.blessings_layout.addWidget(tag)

        if god_view and alive:
            self.god_box.show()
            top_txt = _format_card_text(p.remaining_deck[0]) if p.remaining_deck else "无"
            self.lbl_god_top.setText(f"上帝视角 · 手牌({len(p.hand)}) | 牌堆顶下一张: {top_txt}")
            _clear_layout(self.god_cards_layout)
            for c in p.hand:
                self.god_cards_layout.addWidget(
                    _make_poker_card_widget(c, compact=True, asset_loader=asset_loader)
                )
        else:
            self.god_box.hide()


class _ShopSlotCard(QFrame):
    """商店单槽商品卡。"""

    def __init__(self, slot_idx: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.slot_idx = slot_idx
        self.setProperty("class", "ShopCard")
        self.setStyleSheet(
            "QFrame { background-color: #161E29; border: 1px solid #2E3B4E; border-radius: 10px; }"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        header = QHBoxLayout()
        self.lbl_slot = QLabel(f"槽位 {slot_idx + 1}")
        self.lbl_slot.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: bold; border: none;")
        self.lbl_cat = QLabel("常规祝福")
        self.lbl_cat.setStyleSheet(
            "background-color: #1E3A5F; color: #93C5FD; border-radius: 4px; "
            "padding: 2px 6px; font-size: 11px; font-weight: bold; border: none;"
        )
        self.lbl_discount = QLabel("-50%")
        self.lbl_discount.setStyleSheet(
            "background-color: #FACC15; color: #111827; border-radius: 4px; "
            "padding: 2px 6px; font-size: 11px; font-weight: bold; border: none;"
        )
        self.lbl_discount.hide()
        self.lbl_lock = QLabel("🔒已锁定")
        self.lbl_lock.setStyleSheet(
            "background-color: #F59E0B; color: #111827; border-radius: 4px; "
            "padding: 2px 6px; font-size: 11px; font-weight: bold; border: none;"
        )
        self.lbl_lock.hide()
        header.addWidget(self.lbl_slot)
        header.addWidget(self.lbl_cat)
        header.addStretch(1)
        header.addWidget(self.lbl_discount)
        header.addWidget(self.lbl_lock)
        lay.addLayout(header)

        self.lbl_art = QLabel()
        self.lbl_art.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_art.setFixedHeight(74)
        self.lbl_art.setStyleSheet(
            "background-color: #0F172A; border: 1px solid #263042; border-radius: 6px;"
        )
        self.lbl_art.hide()
        lay.addWidget(self.lbl_art)

        title_row = QHBoxLayout()
        self.lbl_title = QLabel("空槽位")
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #F8FAFC; border: none;")
        self.lbl_price = QLabel("💰 -")
        self.lbl_price.setStyleSheet("font-size: 15px; font-weight: bold; color: #FACC15; border: none;")
        title_row.addWidget(self.lbl_title, 1)
        title_row.addWidget(self.lbl_price)
        lay.addLayout(title_row)

        self.lbl_desc = QLabel("")
        self.lbl_desc.setWordWrap(True)
        self.lbl_desc.setStyleSheet("color: #CBD5E1; font-size: 12px; border: none;")
        self.lbl_desc.setMinimumHeight(48)
        lay.addWidget(self.lbl_desc)

        advisor_box = QFrame()
        advisor_box.setStyleSheet("background-color: #0F172A; border: 1px solid #1E293B; border-radius: 6px;")
        adv_lay = QVBoxLayout(advisor_box)
        adv_lay.setContentsMargins(8, 6, 8, 6)
        adv_lay.setSpacing(3)
        adv_top = QHBoxLayout()
        self.lbl_adv_badge = QLabel("ShopAdvisor")
        self.lbl_adv_badge.setStyleSheet(
            "background-color: #334155; color: #E2E8F0; border-radius: 4px; "
            "padding: 1px 6px; font-size: 11px; font-weight: bold; border: none;"
        )
        self.lbl_adv_score = QLabel("-/10")
        self.lbl_adv_score.setStyleSheet("color: #93C5FD; font-size: 12px; font-weight: bold; border: none;")
        adv_top.addWidget(self.lbl_adv_badge)
        adv_top.addStretch(1)
        adv_top.addWidget(self.lbl_adv_score)
        adv_lay.addLayout(adv_top)
        self.lbl_adv_reason = QLabel("")
        self.lbl_adv_reason.setWordWrap(True)
        self.lbl_adv_reason.setStyleSheet("color: #94A3B8; font-size: 11px; border: none;")
        adv_lay.addWidget(self.lbl_adv_reason)
        lay.addWidget(advisor_box, 1)

        btn_row = QHBoxLayout()
        self.btn_buy = QPushButton("购买")
        self.btn_buy.setObjectName("AccentBtn")
        self.btn_lock = QPushButton("锁定")
        btn_row.addWidget(self.btn_buy, 1)
        btn_row.addWidget(self.btn_lock)
        lay.addLayout(btn_row)

    def set_art_pixmap(self, pixmap: Optional[QPixmap]) -> None:
        if pixmap is None or pixmap.isNull():
            self.lbl_art.clear()
            self.lbl_art.hide()
            return
        self.lbl_art.setPixmap(pixmap)
        self.lbl_art.show()


class SimPlaygroundWindow(QMainWindow):
    """《巫术乱斗》Headless 模拟器可视化交互台。"""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        standalone_mode: bool = False,
        asset_root: Optional[Path] = None,
        models_dir: Optional[Path] = None,
        initial_difficulty: Optional[str] = None,
        initial_pool: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.standalone_mode = bool(standalone_mode)
        self.asset_loader = CapturedAssetLoader(asset_root=asset_root)
        self.models_dir = Path(models_dir) if models_dir is not None else (_ROOT_DIR / "models")
        self._rl_net_cache: Dict[str, Tuple[float, ActorCriticNet]] = {}

        self.setWindowTitle(_TITLE_STANDALONE if self.standalone_mode else _TITLE_DEV)
        self.resize(1360, 860)

        self.db = BlessingDB(_DEFAULT_BLESSINGS_PATH)
        self.env = WitchcraftBrawlEnv(SimRulesConfig(table_turn_mode="turn_sync"), self.db)
        self._bots: Dict[int, Any] = {}
        self._coach: Optional[WitchcraftGoCoach] = None
        self._last_coach_advice: Optional[CoachAdvice] = None
        self._action_rng = random.Random(0)
        self._last_logged_summary_round: int = 0
        self._enlist_buttons: List[QPushButton] = []
        self._pack_buttons: List[QPushButton] = []
        self._target_card_buttons: List[QPushButton] = []

        self._build_ui()
        self.setStyleSheet(_DARK_QSS)
        self._refresh_rl_models(log_change=False)
        self._apply_initial_selections(
            initial_difficulty=initial_difficulty,
            initial_pool=initial_pool,
        )
        self._populate_sandbox_blessings()
        self._update_asset_badge()
        self._set_debug_panel_visible(not self.standalone_mode)
        self._connect_signals()
        self.new_game()

    def _apply_initial_selections(
        self,
        initial_difficulty: Optional[str] = None,
        initial_pool: Optional[str] = None,
    ) -> None:
        target_pool = initial_pool if initial_pool in ("m1", "m2", "full51") else (
            "full51" if self.standalone_mode else "m2"
        )
        pool_idx = self.combo_pool.findData(target_pool)
        if pool_idx >= 0:
            self.combo_pool.blockSignals(True)
            self.combo_pool.setCurrentIndex(pool_idx)
            self.combo_pool.blockSignals(False)

        has_ckpt = bool(self.combo_rl_model.currentData())
        if initial_difficulty in ("random", "heuristic", "ismcts", "rl_ismcts"):
            target_diff = initial_difficulty
        elif self.standalone_mode:
            target_diff = "rl_ismcts" if has_ckpt else "ismcts"
        else:
            target_diff = "heuristic"
        diff_idx = self.combo_difficulty.findData(target_diff)
        if diff_idx >= 0:
            self.combo_difficulty.blockSignals(True)
            self.combo_difficulty.setCurrentIndex(diff_idx)
            self.combo_difficulty.blockSignals(False)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("RootWidget")
        self.setCentralWidget(root)
        main_lay = QVBoxLayout(root)
        main_lay.setContentsMargins(10, 8, 10, 8)
        main_lay.setSpacing(8)

        # 1. Top Control Bar
        ctrl_frame = QFrame()
        ctrl_frame.setProperty("class", "PanelCard")
        ctrl_frame.setStyleSheet(
            "QFrame { background-color: #131922; border: 1px solid #263042; border-radius: 8px; }"
        )
        ctrl_lay = QVBoxLayout(ctrl_frame)
        ctrl_lay.setContentsMargins(10, 8, 10, 8)
        ctrl_lay.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)

        lbl_seed = QLabel("种子:")
        lbl_seed.setStyleSheet("border: none;")
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 9_999_999)
        self.seed_spin.setValue(2026)
        self.seed_spin.setFixedWidth(92)
        self.btn_random_seed = QPushButton("随机种子")
        self.btn_new_game = QPushButton("新开一局")
        self.btn_new_game.setObjectName("AccentBtn")

        lbl_ai = QLabel("AI难度:")
        lbl_ai.setStyleSheet("border: none;")
        self.combo_difficulty = QComboBox()
        for label, key in _DIFFICULTY_CHOICES:
            self.combo_difficulty.addItem(label, key)
        # 向后兼容旧属性名
        self.combo_ai = self.combo_difficulty

        lbl_ckpt = QLabel("RL权重:")
        lbl_ckpt.setStyleSheet("border: none;")
        self.combo_rl_model = QComboBox()
        self.combo_rl_model.setMinimumWidth(148)
        self.btn_refresh_models = QPushButton("刷新权重")

        lbl_mode = QLabel("牌桌模式:")
        lbl_mode.setStyleSheet("border: none;")
        self.combo_mode = QComboBox()
        self.combo_mode.addItem("turn_sync (官方同步开牌)", "turn_sync")
        self.combo_mode.addItem("sequential (顺序可见)", "sequential")

        lbl_pool = QLabel("祝福池:")
        lbl_pool.setStyleSheet("border: none;")
        self.combo_pool = QComboBox()
        self.combo_pool.addItem("M2 (29条已实现)", "m2")
        self.combo_pool.addItem("M1 (17条高频)", "m1")
        self.combo_pool.addItem("全51祝福 (M2-E 全量)", "full51")

        self.btn_toggle_debug = QPushButton("隐藏调试栏")

        row1.addWidget(lbl_seed)
        row1.addWidget(self.seed_spin)
        row1.addWidget(self.btn_random_seed)
        row1.addWidget(self.btn_new_game)
        row1.addSpacing(8)
        row1.addWidget(lbl_ai)
        row1.addWidget(self.combo_difficulty)
        row1.addWidget(lbl_ckpt)
        row1.addWidget(self.combo_rl_model)
        row1.addWidget(self.btn_refresh_models)
        row1.addWidget(lbl_mode)
        row1.addWidget(self.combo_mode)
        row1.addWidget(lbl_pool)
        row1.addWidget(self.combo_pool)
        row1.addStretch(1)
        row1.addWidget(self.btn_toggle_debug)
        ctrl_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(12)
        self.chk_rewind_keep = QCheckBox("回溯保留抽牌收益")
        self.chk_rewind_keep.setChecked(True)
        self.chk_shared_deck = QCheckBox("共享52张起手")
        self.chk_shared_deck.setChecked(True)
        self.chk_god_view = QCheckBox("上帝视角(查看对手暗牌)")
        self.chk_god_view.setChecked(False)
        self.chk_coach = QCheckBox("🧠 巫术乱斗Go 教练")
        self.chk_coach.setChecked(bool(self.standalone_mode))
        self.chk_coach.setStyleSheet(
            "QCheckBox { color: #38BDF8; font-weight: bold; }"
        )

        self.lbl_asset_badge = QLabel("🎨 官图: 牌面0/牌背0/祝福0")
        self.lbl_asset_badge.setStyleSheet(
            "background-color: #161E29; color: #93C5FD; border: 1px solid #2A3649; "
            "border-radius: 5px; padding: 3px 9px; font-size: 12px; font-weight: bold;"
        )

        self.lbl_status = QLabel("第 1 轮 · 第 1 回合 · 失败惩罚 -1 血 · 牌桌阶段(TABLE) · 起始标识 P0")
        self.lbl_status.setStyleSheet(
            "background-color: #1E293B; color: #38BDF8; border: 1px solid #334155; "
            "border-radius: 5px; padding: 4px 12px; font-weight: bold;"
        )

        row2.addWidget(self.chk_rewind_keep)
        row2.addWidget(self.chk_shared_deck)
        row2.addWidget(self.chk_god_view)
        row2.addWidget(self.chk_coach)
        row2.addWidget(self.lbl_asset_badge)
        row2.addStretch(1)
        row2.addWidget(self.lbl_status)
        ctrl_lay.addLayout(row2)
        main_lay.addWidget(ctrl_frame)

        # 2. Central Splitter: Left Arena (Coach Banner + QStackedWidget) + Right (Coach Detail + Sandbox + Log)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)

        center_container = QWidget()
        center_lay = QVBoxLayout(center_container)
        center_lay.setContentsMargins(0, 0, 0, 0)
        center_lay.setSpacing(6)

        self.coach_banner = QFrame()
        self.coach_banner.setObjectName("CoachBanner")
        self.coach_banner.setStyleSheet(
            "QFrame#CoachBanner { background-color: #0E2233; border: 1px solid #1E4968; "
            "border-left: 4px solid #38BDF8; border-radius: 7px; }"
        )
        banner_lay = QVBoxLayout(self.coach_banner)
        banner_lay.setContentsMargins(12, 7, 12, 7)
        banner_lay.setSpacing(3)
        self.lbl_coach_headline = QLabel("🧠 巫术乱斗Go · 准备就绪")
        self.lbl_coach_headline.setWordWrap(True)
        self.lbl_coach_headline.setStyleSheet(
            "color: #FDE047; font-size: 14px; font-weight: bold; border: none; background: transparent;"
        )
        self.lbl_coach_detail = QLabel("")
        self.lbl_coach_detail.setWordWrap(True)
        self.lbl_coach_detail.setStyleSheet(
            "color: #BAE6FD; font-size: 12px; border: none; background: transparent;"
        )
        banner_lay.addWidget(self.lbl_coach_headline)
        banner_lay.addWidget(self.lbl_coach_detail)
        self.coach_banner.setVisible(bool(self.standalone_mode))
        center_lay.addWidget(self.coach_banner)

        self.center_stack = QStackedWidget()
        self.center_stack.addWidget(self._build_table_view())
        self.center_stack.addWidget(self._build_shop_view())
        self.center_stack.addWidget(self._build_done_view())
        center_lay.addWidget(self.center_stack, 1)

        self.right_panel = self._build_right_panel()

        self.splitter.addWidget(center_container)
        self.splitter.addWidget(self.right_panel)
        self.splitter.setStretchFactor(0, 7)
        self.splitter.setStretchFactor(1, 3)
        self.splitter.setSizes([940, 400])
        main_lay.addWidget(self.splitter, 1)

    def _build_table_view(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(8)

        # Opponents row (P1, P2, P3)
        opp_row = QHBoxLayout()
        opp_row.setSpacing(8)
        self.opponent_cards: Dict[int, _OpponentCardWidget] = {}
        for seat in (1, 2, 3):
            card = _OpponentCardWidget(seat)
            self.opponent_cards[seat] = card
            opp_row.addWidget(card, 1)
        lay.addLayout(opp_row)

        # Self (P0) Panel
        self_frame = QFrame()
        self_frame.setProperty("class", "PanelCard")
        self_frame.setStyleSheet(
            "QFrame { background-color: #131922; border: 1px solid #2A3649; border-radius: 8px; }"
        )
        self_lay = QVBoxLayout(self_frame)
        self_lay.setContentsMargins(10, 10, 10, 10)
        self_lay.setSpacing(8)

        # P0 Header + KPI bar
        kpi_row = QHBoxLayout()
        self.lbl_p0_title = QLabel("P0 (你)")
        self.lbl_p0_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #38BDF8; border: none;")
        self.lbl_p0_start = QLabel("⚑起始")
        self.lbl_p0_start.setStyleSheet(
            "background-color: #F59E0B; color: #111827; border-radius: 4px; "
            "padding: 2px 7px; font-size: 11px; font-weight: bold; border: none;"
        )
        self.lbl_p0_kpi = QLabel("萝卜 10/10 | 金块 💰 3 | 点数: 0 / 21 | 牌库剩 9 张 | 牌堆顶咒符: 普通")
        self.lbl_p0_kpi.setWordWrap(True)
        self.lbl_p0_kpi.setStyleSheet(
            "background-color: #1E293B; color: #F8FAFC; border: 1px solid #334155; "
            "border-radius: 5px; padding: 5px 10px; font-weight: bold;"
        )
        kpi_row.addWidget(self.lbl_p0_title)
        kpi_row.addWidget(self.lbl_p0_start)
        kpi_row.addWidget(self.lbl_p0_kpi, 1)
        self_lay.addLayout(kpi_row)

        # 牌堆顶预览 + 精确反推候选牌（显眼大卡片）
        topdeck_panel = QFrame()
        topdeck_panel.setProperty("class", "PanelCard")
        topdeck_panel.setStyleSheet(
            "QFrame { background-color: #0F172A; border: 1.5px solid #1D4ED8; border-radius: 8px; }"
        )
        td_lay = QHBoxLayout(topdeck_panel)
        td_lay.setContentsMargins(10, 8, 10, 8)
        td_lay.setSpacing(12)

        self.topdeck_back_frame = QFrame()
        self.topdeck_back_frame.setFixedSize(112, 136)
        back_lay = QVBoxLayout(self.topdeck_back_frame)
        back_lay.setContentsMargins(5, 5, 5, 5)
        back_lay.setSpacing(2)
        self.topdeck_back_img_label = QLabel()
        self.topdeck_back_img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.topdeck_back_img_label.setStyleSheet("border: none; background: transparent;")
        self.topdeck_back_img_label.hide()
        back_lay.addWidget(self.topdeck_back_img_label, 1)
        self.topdeck_back_label = QLabel("普通\n蓝背")
        self.topdeck_back_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.topdeck_back_label.setStyleSheet(
            "color: #FFFFFF; font-size: 15px; font-weight: bold; border: none;"
        )
        back_lay.addWidget(self.topdeck_back_label)
        td_lay.addWidget(self.topdeck_back_frame)

        td_text_lay = QVBoxLayout()
        td_text_lay.setSpacing(5)
        self.lbl_topdeck_title = QLabel("牌堆顶预览 · 条件过滤精确反推")
        self.lbl_topdeck_title.setStyleSheet(
            "color: #93C5FD; font-size: 13px; font-weight: bold; border: none;"
        )
        self.lbl_topdeck_candidates = QLabel("等待牌堆顶信息...")
        self.lbl_topdeck_candidates.setWordWrap(True)
        self.lbl_topdeck_candidates.setStyleSheet(
            "color: #F8FAFC; font-size: 14px; font-weight: bold; border: none;"
        )
        td_text_lay.addWidget(self.lbl_topdeck_title)
        td_text_lay.addWidget(self.lbl_topdeck_candidates, 1)
        td_lay.addLayout(td_text_lay, 1)
        self_lay.addWidget(topdeck_panel)
        # 兼容语义别名，便于外部测试/脚本直接读取牌堆顶预览组件。
        self.topdeck_preview_card = self.topdeck_back_frame
        self.lbl_topdeck_preview = self.lbl_topdeck_candidates
        self.lbl_topdeck_back = self.topdeck_back_label

        # Visual Hand Area
        hand_grp = QGroupBox("己方手牌")
        hand_grp_lay = QVBoxLayout(hand_grp)
        hand_grp_lay.setContentsMargins(6, 6, 6, 6)
        self.hand_host = QWidget()
        self.hand_flow = FlowLayout(self.hand_host, margin=4, spacing=8)
        hand_scroll = QScrollArea()
        hand_scroll.setWidgetResizable(True)
        hand_scroll.setMinimumHeight(112)
        hand_scroll.setMaximumHeight(230)
        hand_scroll.setWidget(self.hand_host)
        hand_grp_lay.addWidget(hand_scroll)
        self_lay.addWidget(hand_grp)

        # AI Advice Bar
        self.lbl_ai_advice = QLabel("AI 建议：计算中...")
        self.lbl_ai_advice.setWordWrap(True)
        self.lbl_ai_advice.setStyleSheet(
            "background-color: #0F172A; color: #E2E8F0; border: 1px solid #1E3A5F; "
            "border-radius: 6px; padding: 8px 10px; font-size: 12px;"
        )
        self_lay.addWidget(self.lbl_ai_advice)

        # Dynamic Action Buttons Stack (TABLE_MAIN / TABLE_REWIND / TABLE_ENLIST)
        self.action_stack = QStackedWidget()

        # Page 0: TABLE_MAIN
        page_main = QWidget()
        main_act_lay = QHBoxLayout(page_main)
        main_act_lay.setContentsMargins(0, 2, 0, 2)
        main_act_lay.setSpacing(12)
        self.btn_draw = QPushButton("抽牌 (DRAW)")
        self.btn_draw.setObjectName("PrimaryDrawBtn")
        self.btn_stand = QPushButton("停牌 (STAND)")
        self.btn_stand.setObjectName("PrimaryStandBtn")
        main_act_lay.addWidget(self.btn_draw, 1)
        main_act_lay.addWidget(self.btn_stand, 1)
        self.action_stack.addWidget(page_main)

        # Page 1: TABLE_REWIND
        page_rewind = QFrame()
        page_rewind.setStyleSheet(
            "QFrame { background-color: #064E3B; border: 1.5px solid #34D399; border-radius: 8px; }"
        )
        rw_lay = QHBoxLayout(page_rewind)
        rw_lay.setContentsMargins(10, 8, 10, 8)
        rw_lay.setSpacing(12)
        self.rewind_card_holder = QVBoxLayout()
        self.lbl_rewind_hint = QLabel("抽到回溯牌！选择保留入手牌或回溯弃置：")
        self.lbl_rewind_hint.setWordWrap(True)
        self.lbl_rewind_hint.setStyleSheet("color: #ECFDF5; font-weight: bold; font-size: 13px; border: none;")
        self.btn_rewind_keep = QPushButton("保留入手牌 (REWIND_KEEP)")
        self.btn_rewind_keep.setObjectName("RewindKeepBtn")
        self.btn_rewind_discard = QPushButton("回溯弃置 (REWIND_DISCARD)")
        self.btn_rewind_discard.setObjectName("RewindDiscardBtn")
        rw_lay.addLayout(self.rewind_card_holder)
        rw_right = QVBoxLayout()
        rw_right.addWidget(self.lbl_rewind_hint)
        rw_btns = QHBoxLayout()
        rw_btns.addWidget(self.btn_rewind_keep)
        rw_btns.addWidget(self.btn_rewind_discard)
        rw_right.addLayout(rw_btns)
        rw_lay.addLayout(rw_right, 1)
        self.action_stack.addWidget(page_rewind)

        # Page 2: TABLE_ENLIST
        page_enlist = QFrame()
        page_enlist.setStyleSheet(
            "QFrame { background-color: #1E1B4B; border: 1.5px solid #818CF8; border-radius: 8px; }"
        )
        enl_lay = QVBoxLayout(page_enlist)
        enl_lay.setContentsMargins(10, 8, 10, 8)
        enl_lay.setSpacing(6)
        lbl_enl = QLabel("入伍检查触发！从以下 3 张亮出候选牌中选择 1 张 (ENLIST_PICK)：")
        lbl_enl.setStyleSheet("color: #E0E7FF; font-weight: bold; border: none;")
        enl_lay.addWidget(lbl_enl)
        enl_btns = QHBoxLayout()
        enl_btns.setSpacing(10)
        self.enlist_buttons: List[QPushButton] = []
        for idx in range(3):
            b = QPushButton(f"选择此牌 #{idx}")
            b.setObjectName("AccentBtn")
            b.setMinimumHeight(42)
            self.enlist_buttons.append(b)
            enl_btns.addWidget(b, 1)
        enl_lay.addLayout(enl_btns)
        self.action_stack.addWidget(page_enlist)

        self_lay.addWidget(self.action_stack)

        # Tabs: Blessings & Deck Details
        self.self_tabs = QTabWidget()

        tab_bless = QWidget()
        tb_lay = QVBoxLayout(tab_bless)
        tb_lay.setContentsMargins(6, 6, 6, 6)
        self.blessings_text = QPlainTextEdit()
        self.blessings_text.setReadOnly(True)
        self.blessings_text.setMinimumHeight(110)
        tb_lay.addWidget(self.blessings_text)
        self.self_tabs.addTab(tab_bless, "已持祝福 (0/4 常规 + 0 额外)")

        tab_deck = QWidget()
        td_lay = QVBoxLayout(tab_deck)
        td_lay.setContentsMargins(6, 6, 6, 6)
        self.deck_detail_text = QPlainTextEdit()
        self.deck_detail_text.setReadOnly(True)
        self.deck_detail_text.setMinimumHeight(110)
        td_lay.addWidget(self.deck_detail_text)
        self.self_tabs.addTab(tab_deck, "牌库明细")

        self_lay.addWidget(self.self_tabs, 1)
        lay.addWidget(self_frame, 1)

        scroll.setWidget(container)
        return scroll

    def _build_shop_view(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(10)

        # Top Resource & Slot Bar
        self.lbl_shop_kpi = QLabel("萝卜 10/10 | 金块 💰 3 | 常规祝福槽 0/4 | 牌库 10 张 | 基础上限 21 / 永久额外 +0")
        self.lbl_shop_kpi.setWordWrap(True)
        self.lbl_shop_kpi.setStyleSheet(
            "background-color: #1E293B; color: #F8FAFC; border: 1px solid #334155; "
            "border-radius: 6px; padding: 8px 12px; font-size: 14px; font-weight: bold;"
        )
        lay.addWidget(self.lbl_shop_kpi)

        self.lbl_shop_price_banner = QLabel("✨ 本轮首次购买常规祝福 -50% 半价 (¥3)")
        self.lbl_shop_price_banner.setWordWrap(True)
        self.lbl_shop_price_banner.setStyleSheet(
            "background-color: #052E16; color: #86EFAC; border: 1px solid #22C55E; "
            "border-radius: 6px; padding: 7px 12px; font-size: 13px; font-weight: bold;"
        )
        lay.addWidget(self.lbl_shop_price_banner)

        self.shop_stack = QStackedWidget()

        # Page 0: Main 3-slot shelf
        shelf_page = QWidget()
        shelf_lay = QVBoxLayout(shelf_page)
        shelf_lay.setContentsMargins(0, 0, 0, 0)
        shelf_lay.setSpacing(10)

        self.lbl_shop_headline = QLabel("商店建议加载中...")
        self.lbl_shop_headline.setWordWrap(True)
        self.lbl_shop_headline.setStyleSheet(
            "background-color: #0F172A; color: #93C5FD; border: 1px solid #1E3A5F; "
            "border-radius: 6px; padding: 8px 10px; font-size: 13px;"
        )
        shelf_lay.addWidget(self.lbl_shop_headline)

        shelf_cards_scroll = QScrollArea()
        shelf_cards_scroll.setWidgetResizable(True)
        shelf_cards_scroll.setMinimumHeight(312)
        shelf_cards_host = QWidget()
        shelf_cards_host.setMinimumWidth(5 * 178 + 4 * 10)
        cards_row = QHBoxLayout(shelf_cards_host)
        cards_row.setContentsMargins(0, 0, 0, 0)
        cards_row.setSpacing(10)
        self.shop_slot_cards: List[_ShopSlotCard] = []
        self.shop_buy_buttons: List[QPushButton] = []
        self.shop_lock_buttons: List[QPushButton] = []
        for idx in range(5):
            scard = _ShopSlotCard(idx)
            scard.setMinimumWidth(178)
            self.shop_slot_cards.append(scard)
            self.shop_buy_buttons.append(scard.btn_buy)
            self.shop_lock_buttons.append(scard.btn_lock)
            cards_row.addWidget(scard, 1)
        shelf_cards_scroll.setWidget(shelf_cards_host)
        shelf_lay.addWidget(shelf_cards_scroll, 1)

        action_bar = QHBoxLayout()
        action_bar.setSpacing(12)
        self.btn_shop_refresh = QPushButton("刷新商店 (💰 0)")
        self.btn_shop_refresh.setMinimumHeight(40)
        self.btn_shop_finish = QPushButton("结束购买进入下轮 (FINISH_SHOP)")
        self.btn_shop_finish.setObjectName("FinishShopBtn")
        self.btn_shop_finish.setMinimumHeight(40)
        action_bar.addWidget(self.btn_shop_refresh, 1)
        action_bar.addWidget(self.btn_shop_finish, 2)
        shelf_lay.addLayout(action_bar)

        self.shop_stack.addWidget(shelf_page)

        # Page 1: SHOP_PACK inline sub-choice
        pack_page = QFrame()
        pack_page.setStyleSheet(
            "QFrame { background-color: #161E29; border: 1.5px solid #38BDF8; border-radius: 10px; }"
        )
        pack_lay = QVBoxLayout(pack_page)
        pack_lay.setContentsMargins(16, 16, 16, 16)
        pack_lay.setSpacing(12)
        self.lbl_pack_title = QLabel("打开卡包：请选择 1 张加入牌库")
        self.lbl_pack_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #38BDF8; border: none;")
        pack_lay.addWidget(self.lbl_pack_title)

        pack_cards_row = QHBoxLayout()
        pack_cards_row.setSpacing(12)
        self.pack_buttons = []
        for idx in range(3):
            b = QPushButton(f"候选牌 #{idx}")
            b.setObjectName("AccentBtn")
            b.setMinimumHeight(88)
            self.pack_buttons.append(b)
            pack_cards_row.addWidget(b, 1)
        pack_lay.addLayout(pack_cards_row)

        self.btn_pack_skip = QPushButton("跳过不要 (PACK_SKIP)")
        self.btn_pack_skip.setMinimumHeight(38)
        pack_lay.addWidget(self.btn_pack_skip)
        pack_lay.addStretch(1)
        self.shop_stack.addWidget(pack_page)

        # Page 2: SHOP_TARGET inline sub-choice
        target_page = QFrame()
        target_page.setStyleSheet(
            "QFrame { background-color: #161E29; border: 1.5px solid #C084FC; border-radius: 10px; }"
        )
        target_lay = QVBoxLayout(target_page)
        target_lay.setContentsMargins(14, 14, 14, 14)
        target_lay.setSpacing(10)
        self.lbl_target_title = QLabel("选择 1 张牌执行变化卡")
        self.lbl_target_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #E879F9; border: none;")
        target_lay.addWidget(self.lbl_target_title)
        self.lbl_target_effects = QLabel("预抽 4 项候选效果将在此同步显示")
        self.lbl_target_effects.setWordWrap(True)
        self.lbl_target_effects.setStyleSheet(
            "background-color: #2E1065; color: #F5D0FE; border: 1px solid #A855F7; "
            "border-radius: 6px; padding: 6px 10px; font-size: 13px; font-weight: bold;"
        )
        target_lay.addWidget(self.lbl_target_effects)

        target_scroll = QScrollArea()
        target_scroll.setWidgetResizable(True)
        self.target_grid_host = QWidget()
        self.target_flow = FlowLayout(self.target_grid_host, margin=6, spacing=8)
        target_scroll.setWidget(self.target_grid_host)
        target_lay.addWidget(target_scroll, 1)
        self.btn_target_skip = QPushButton("放弃选牌 (SELECT_CARD_SKIP)")
        self.btn_target_skip.setMinimumHeight(38)
        target_lay.addWidget(self.btn_target_skip)
        self.shop_stack.addWidget(target_page)

        # Page 3: SHOP_CHANGE_EFFECT 阶段 B（4 选 1 效果 / 放弃）
        effect_page = QFrame()
        effect_page.setStyleSheet(
            "QFrame { background-color: #161E29; border: 1.5px solid #F59E0B; border-radius: 10px; }"
        )
        effect_lay = QVBoxLayout(effect_page)
        effect_lay.setContentsMargins(14, 14, 14, 14)
        effect_lay.setSpacing(10)
        self.lbl_effect_title = QLabel("阶段 B/2：请选择 1 项变化效果")
        self.lbl_effect_title.setStyleSheet(
            "font-size: 16px; font-weight: bold; color: #FBBF24; border: none;"
        )
        self.lbl_effect_title.setWordWrap(True)
        effect_lay.addWidget(self.lbl_effect_title)

        self.effect_target_holder = QHBoxLayout()
        self.effect_target_holder.setSpacing(10)
        effect_lay.addLayout(self.effect_target_holder)

        self.effect_buttons_host = QWidget()
        self.effect_flow = FlowLayout(self.effect_buttons_host, margin=2, spacing=10)
        self._effect_buttons: List[QPushButton] = []
        for idx in range(4):
            b = QPushButton(f"效果 #{idx + 1}")
            b.setObjectName("AccentBtn")
            b.setMinimumSize(220, 62)
            self._effect_buttons.append(b)
            self.effect_flow.addWidget(b)
        effect_lay.addWidget(self.effect_buttons_host, 1)

        self.btn_effect_skip = QPushButton("放弃本次变化 (CHANGE_EFFECT_SKIP)")
        self.btn_effect_skip.setMinimumHeight(38)
        effect_lay.addWidget(self.btn_effect_skip)
        self.shop_stack.addWidget(effect_page)
        self.change_effect_buttons = self._effect_buttons
        self.btn_change_effect_skip = self.btn_effect_skip
        self.lbl_change_effect_title = self.lbl_effect_title

        # Page 4: SHOP_CHOOSE_SUIT 选花色祝福内联交互（变形/汇聚/壮大）
        suit_page = QFrame()
        suit_page.setStyleSheet(
            "QFrame { background-color: #1E1B4B; border: 1.5px solid #FACC15; border-radius: 10px; }"
        )
        suit_lay = QVBoxLayout(suit_page)
        suit_lay.setContentsMargins(14, 14, 14, 14)
        suit_lay.setSpacing(10)
        self.lbl_suit_title = QLabel("请选择祝福绑定的主花色 (SHOP_CHOOSE_SUIT)")
        self.lbl_suit_title.setWordWrap(True)
        self.lbl_suit_title.setStyleSheet(
            "font-size: 16px; font-weight: bold; color: #FDE68A; border: none;"
        )
        suit_lay.addWidget(self.lbl_suit_title)
        self.lbl_suit_hint = QLabel("")
        self.lbl_suit_hint.setWordWrap(True)
        self.lbl_suit_hint.setStyleSheet("color: #E0E7FF; font-size: 13px; border: none;")
        suit_lay.addWidget(self.lbl_suit_hint)
        suit_btns_row = QHBoxLayout()
        suit_btns_row.setSpacing(12)
        self.suit_choice_buttons: List[QPushButton] = []
        for idx in range(4):
            b = QPushButton(f"花色 #{idx}")
            b.setMinimumHeight(86)
            b.setStyleSheet(
                "QPushButton { background-color: #1E293B; color: #F8FAFC; border: 1.5px solid #FACC15; "
                "border-radius: 8px; padding: 10px; font-size: 14px; font-weight: bold; } "
                "QPushButton:hover:enabled { background-color: #312E81; }"
            )
            self.suit_choice_buttons.append(b)
            suit_btns_row.addWidget(b, 1)
        suit_lay.addLayout(suit_btns_row)
        suit_lay.addStretch(1)
        self.shop_stack.addWidget(suit_page)

        lay.addWidget(self.shop_stack, 1)

        # 常驻「己方牌库与已持祝福」双页签面板（所有商店状态/子选择状态下均可见）
        self.shop_self_tabs = QTabWidget()
        self.shop_self_tabs.setMinimumHeight(150)
        shop_deck_tab = QWidget()
        sdt_lay = QVBoxLayout(shop_deck_tab)
        sdt_lay.setContentsMargins(6, 6, 6, 6)
        self.shop_deck_text = QPlainTextEdit()
        self.shop_deck_text.setReadOnly(True)
        self.shop_deck_text.setMinimumHeight(110)
        sdt_lay.addWidget(self.shop_deck_text)
        self.shop_self_tabs.addTab(shop_deck_tab, "牌库明细 (共 0 张 | ♠0 ♥0 ♦0 ♣0)")

        shop_bless_tab = QWidget()
        sbt_lay = QVBoxLayout(shop_bless_tab)
        sbt_lay.setContentsMargins(6, 6, 6, 6)
        self.shop_blessings_text = QPlainTextEdit()
        self.shop_blessings_text.setReadOnly(True)
        self.shop_blessings_text.setMinimumHeight(110)
        sbt_lay.addWidget(self.shop_blessings_text)
        self.shop_self_tabs.addTab(shop_bless_tab, "已持祝福 (0/4 常规 + 0 额外)")
        lay.addWidget(self.shop_self_tabs, 1)

        scroll.setWidget(container)
        return scroll

    def _build_done_view(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(12)

        self.lbl_done_banner = QLabel("对局结束 · 最终排名结算")
        self.lbl_done_banner.setStyleSheet("font-size: 20px; font-weight: bold; color: #FACC15;")
        lay.addWidget(self.lbl_done_banner)

        self.done_table = QTableWidget(4, 6)
        self.done_table.setHorizontalHeaderLabels(
            ["名次", "席位", "最终血量", "金块", "持有祝福", "终局奖励分"]
        )
        self.done_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.done_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.done_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        lay.addWidget(self.done_table, 1)

        self.btn_play_again = QPushButton("再来一局")
        self.btn_play_again.setObjectName("AccentBtn")
        self.btn_play_again.setMinimumHeight(44)
        lay.addWidget(self.btn_play_again)
        return panel

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 0, 0)
        lay.setSpacing(8)

        # WitchcraftGo Coach Full Detail Box
        coach_grp = QGroupBox("🧠 巫术乱斗Go · 教练明细")
        coach_lay = QVBoxLayout(coach_grp)
        coach_lay.setSpacing(4)
        self.ai_advice_box = QPlainTextEdit()
        self.ai_advice_box.setReadOnly(True)
        self.ai_advice_box.setMinimumHeight(135)
        self.ai_advice_box.setMaximumHeight(210)
        self.ai_advice_box.setStyleSheet(
            "QPlainTextEdit { background-color: #0E1B2A; color: #E0F2FE; "
            "border: 1px solid #1E3A5F; border-radius: 5px; font-size: 12px; }"
        )
        coach_lay.addWidget(self.ai_advice_box)
        lay.addWidget(coach_grp)

        # Sandbox Rules Testing Toolbar
        sb_grp = QGroupBox("沙盒规则测试工具 (针对 P0)")
        sb_lay = QVBoxLayout(sb_grp)
        sb_lay.setSpacing(6)

        row_gold = QHBoxLayout()
        self.btn_sandbox_gold = QPushButton("+10 金块")
        self.btn_sandbox_gold.setObjectName("AccentBtn")
        row_gold.addWidget(self.btn_sandbox_gold)
        sb_lay.addLayout(row_gold)

        row_bless = QHBoxLayout()
        self.combo_sandbox_blessing = QComboBox()
        self.btn_sandbox_grant_blessing = QPushButton("赋予P0")
        row_bless.addWidget(self.combo_sandbox_blessing, 1)
        row_bless.addWidget(self.btn_sandbox_grant_blessing)
        sb_lay.addLayout(row_bless)

        row_topdeck = QGridLayout()
        row_topdeck.setSpacing(4)
        self.combo_sandbox_rank = QComboBox()
        for r in VALID_RANKS:
            self.combo_sandbox_rank.addItem(r, r)
        self.combo_sandbox_suit = QComboBox()
        for label, s in _SUIT_ITEMS:
            self.combo_sandbox_suit.addItem(label, s)
        self.combo_sandbox_ench = QComboBox()
        for label, ench in _ENCH_ITEMS:
            self.combo_sandbox_ench.addItem(label, ench)
        self.btn_sandbox_topdeck = QPushButton("置顶牌库")
        self.btn_sandbox_topdeck.setObjectName("AccentBtn")

        row_topdeck.addWidget(self.combo_sandbox_rank, 0, 0)
        row_topdeck.addWidget(self.combo_sandbox_suit, 0, 1)
        row_topdeck.addWidget(self.combo_sandbox_ench, 1, 0)
        row_topdeck.addWidget(self.btn_sandbox_topdeck, 1, 1)
        sb_lay.addLayout(row_topdeck)

        lay.addWidget(sb_grp)

        # Structured Real-time Rule Log
        log_grp = QGroupBox("实时规则日志")
        log_lay = QVBoxLayout(log_grp)
        log_lay.setSpacing(6)
        log_head = QHBoxLayout()
        log_head.addStretch(1)
        self.btn_clear_log = QPushButton("清空日志")
        log_head.addWidget(self.btn_clear_log)
        log_lay.addLayout(log_head)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        log_lay.addWidget(self.log_view, 1)
        lay.addWidget(log_grp, 1)

        return panel

    def _populate_sandbox_blessings(self) -> None:
        pool_mode = self.combo_pool.currentData()
        if pool_mode == "m1":
            pool_ids = M1_IMPLEMENTED_BLESSINGS
        elif pool_mode == "full51":
            pool_ids = FULL_IMPLEMENTED_BLESSINGS
        else:
            pool_ids = M2_IMPLEMENTED_BLESSINGS
        items = []
        for bid in pool_ids:
            b = self.db.by_id.get(bid, {})
            name = b.get("name", bid)
            occ = b.get("occupies_slot", True)
            items.append((0 if occ else 1, name, bid))
        items.sort(key=lambda t: (t[0], t[1]))

        prev_id = self.combo_sandbox_blessing.currentData()
        self.combo_sandbox_blessing.blockSignals(True)
        self.combo_sandbox_blessing.clear()
        for occ_flag, name, bid in items:
            suffix = " [额外]" if occ_flag == 1 else ""
            self.combo_sandbox_blessing.addItem(f"{name}{suffix} ({bid})", bid)
        if prev_id:
            idx = self.combo_sandbox_blessing.findData(prev_id)
            if idx >= 0:
                self.combo_sandbox_blessing.setCurrentIndex(idx)
        self.combo_sandbox_blessing.blockSignals(False)

    def _connect_signals(self) -> None:
        self.btn_random_seed.clicked.connect(self._on_random_seed)
        self.btn_new_game.clicked.connect(lambda: self.new_game())
        self.btn_play_again.clicked.connect(lambda: self.new_game())
        self.btn_toggle_debug.clicked.connect(self._on_toggle_debug_panel)

        self.combo_difficulty.currentIndexChanged.connect(self._on_ai_changed)
        self.combo_rl_model.currentIndexChanged.connect(self._on_rl_model_changed)
        self.btn_refresh_models.clicked.connect(lambda: self._refresh_rl_models(log_change=True))
        self.combo_mode.currentIndexChanged.connect(self._on_rules_reset_needed)
        self.combo_pool.currentIndexChanged.connect(self._on_pool_changed)
        self.chk_shared_deck.toggled.connect(self._on_rules_reset_needed)
        self.chk_rewind_keep.toggled.connect(self._on_rewind_keep_toggled)
        self.chk_god_view.toggled.connect(lambda _: self.refresh_ui())
        self.chk_coach.toggled.connect(self._on_coach_toggled)

        self.btn_draw.clicked.connect(lambda: self.submit_human_action(Action(ActionType.DRAW)))
        self.btn_stand.clicked.connect(lambda: self.submit_human_action(Action(ActionType.STAND)))
        self.btn_rewind_keep.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.REWIND_KEEP))
        )
        self.btn_rewind_discard.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.REWIND_DISCARD))
        )
        for idx, btn in enumerate(self.enlist_buttons):
            btn.clicked.connect(
                lambda _checked=False, i=idx: self.submit_human_action(Action(ActionType.ENLIST_PICK, i))
            )

        for idx, btn in enumerate(self.shop_buy_buttons):
            btn.clicked.connect(
                lambda _checked=False, i=idx: self.submit_human_action(Action(ActionType.BUY_SLOT, i))
            )
        for idx, btn in enumerate(self.shop_lock_buttons):
            btn.clicked.connect(
                lambda _checked=False, i=idx: self.submit_human_action(Action(ActionType.TOGGLE_LOCK, i))
            )
        self.btn_shop_refresh.clicked.connect(lambda: self.submit_human_action(Action(ActionType.REFRESH)))
        self.btn_shop_finish.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.FINISH_SHOP))
        )
        for idx, btn in enumerate(self.pack_buttons):
            btn.clicked.connect(
                lambda _checked=False, i=idx: self.submit_human_action(Action(ActionType.PACK_PICK, i))
            )
        self.btn_pack_skip.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.PACK_SKIP))
        )
        self.btn_target_skip.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.SELECT_CARD_SKIP))
        )
        for idx, btn in enumerate(self._effect_buttons):
            btn.clicked.connect(
                lambda _checked=False, i=idx: self.submit_human_action(
                    Action(ActionType.CHANGE_EFFECT_PICK, i)
                )
            )
        self.btn_effect_skip.clicked.connect(
            lambda: self.submit_human_action(Action(ActionType.CHANGE_EFFECT_SKIP))
        )
        for idx, btn in enumerate(self.suit_choice_buttons):
            btn.clicked.connect(
                lambda _checked=False, i=idx: self.submit_human_action(
                    Action(ActionType.CHOOSE_SUIT, i)
                )
            )

        self.btn_sandbox_gold.clicked.connect(lambda: self.sandbox_add_gold(10))
        self.btn_sandbox_grant_blessing.clicked.connect(lambda: self.sandbox_grant_blessing())
        self.btn_sandbox_topdeck.clicked.connect(lambda: self.sandbox_topdeck_card())
        self.btn_clear_log.clicked.connect(self.log_view.clear)

    # ------------------------------------------------------------------
    # Config & Match Lifecycle
    # ------------------------------------------------------------------

    def _build_config_from_ui(self) -> SimRulesConfig:
        mode = str(self.combo_mode.currentData() or "turn_sync")
        pool_mode = str(self.combo_pool.currentData() or "m2")
        return SimRulesConfig(
            table_turn_mode=mode,
            blessing_pool_mode=pool_mode,
            m1_implemented_only=(pool_mode == "m1"),
            rewind_keeps_on_draw_effects=bool(self.chk_rewind_keep.isChecked()),
            shared_starter_deck_52=bool(self.chk_shared_deck.isChecked()),
        )

    def _update_asset_badge(self) -> None:
        cov = self.asset_loader.coverage_summary()
        self.lbl_asset_badge.setText(
            f"🎨 官图: 牌面{cov['cards']}/牌背{cov['enchant_backs']}/祝福{cov['blessings']}"
        )
        self.lbl_asset_badge.setToolTip(
            f"素材目录: {self.asset_loader.asset_root}\n"
            f"牌面(cards): {cov['cards']} PNG\n"
            f"牌背(enchant_backs): {cov['enchant_backs']} PNG\n"
            f"祝福(blessings): {cov['blessings']} PNG\n"
            f"卡包(packs): {cov['packs']} PNG\n"
            f"变化卡(changes): {cov['changes']} PNG"
        )

    def _set_debug_panel_visible(self, visible: bool) -> None:
        self.right_panel.setVisible(bool(visible))
        self.btn_toggle_debug.setText("隐藏调试栏" if visible else "调试栏")

    def _on_toggle_debug_panel(self) -> None:
        self._set_debug_panel_visible(self.right_panel.isHidden())

    def _refresh_rl_models(self, log_change: bool = False) -> None:
        prev_path = str(self.combo_rl_model.currentData() or "")
        ckpts = discover_rl_checkpoints(self.models_dir)
        self.combo_rl_model.blockSignals(True)
        self.combo_rl_model.clear()
        if not ckpts:
            self.combo_rl_model.addItem("（无本地权重）", "")
            self.combo_rl_model.setToolTip(f"未在 {self.models_dir} 发现 *.npz 权重文件")
        else:
            for idx, path in enumerate(ckpts):
                self.combo_rl_model.addItem(path.name, str(path))
                self.combo_rl_model.setItemData(idx, str(path), Qt.ItemDataRole.ToolTipRole)
            keep_idx = self.combo_rl_model.findData(prev_path) if prev_path else -1
            self.combo_rl_model.setCurrentIndex(keep_idx if keep_idx >= 0 else 0)
            self.combo_rl_model.setToolTip(str(self.combo_rl_model.currentData() or ""))
        self.combo_rl_model.blockSignals(False)
        if log_change:
            self._rebuild_bots()
            self._sync_coach()
            self._append_log(
                f"[设置] 已刷新 RL 权重列表：发现 {len(ckpts)} 个 .npz（目录: {self.models_dir}）"
            )
            if self.chk_coach.isChecked():
                god_view = bool(self.chk_god_view.isChecked())
                obs = self.env.observe(0, mode="oracle" if god_view else "public")
                self._refresh_coach_ui(obs)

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
            self._append_log(f"[警告] 加载 RL 权重失败 ({ckpt_path.name}): {exc}")
            return None
        self._rl_net_cache[path_str] = (mtime, net)
        return net

    def _rebuild_bots(self) -> None:
        ai_kind = str(self.combo_difficulty.currentData() or "heuristic")
        self._bots = {}
        rl_net: Optional[ActorCriticNet] = None
        rl_fallback = False
        if ai_kind == "rl_ismcts":
            ckpt_path_str = str(self.combo_rl_model.currentData() or "")
            rl_net = self._load_rl_net(ckpt_path_str)
            if rl_net is None:
                rl_fallback = True
        for seat in range(1, self.env.config.num_players):
            if ai_kind == "random":
                self._bots[seat] = RandomBot()
            elif ai_kind == "ismcts":
                self._bots[seat] = ISMCTSBot(
                    self.db,
                    self.env.config,
                    ISMCTSConfig(num_simulations=32),
                    env=self.env,
                )
            elif ai_kind == "rl_ismcts":
                if rl_net is not None:
                    self._bots[seat] = RLBot(
                        rl_net,
                        self.db,
                        scope=rl_net.scope,
                        table_backend="ismcts",
                        env=self.env,
                        ismcts_sims=36,
                        deterministic=True,
                    )
                else:
                    self._bots[seat] = ISMCTSBot(
                        self.db,
                        self.env.config,
                        ISMCTSConfig(num_simulations=32),
                        env=self.env,
                    )
            else:
                self._bots[seat] = HeuristicBot(self.db, self.env)
        if rl_fallback:
            self._append_log(
                "[降级] 未检测到可用 RL 权重(.npz)或加载失败，已自动优雅降级为 大师 (ISMCTS)。"
            )

    def _on_random_seed(self) -> None:
        self.seed_spin.setValue(random.randint(1, 999_999))
        self.new_game()

    def _on_ai_changed(self) -> None:
        self._rebuild_bots()
        self._append_log(f"[设置] AI 难度切换为: {self.combo_difficulty.currentText()}")

    def _on_rl_model_changed(self) -> None:
        ckpt = str(self.combo_rl_model.currentData() or "")
        self.combo_rl_model.setToolTip(ckpt or f"未在 {self.models_dir} 发现 *.npz 权重文件")
        label = Path(ckpt).name if ckpt else "无权重"
        self._sync_coach()
        if self.combo_difficulty.currentData() == "rl_ismcts":
            self._rebuild_bots()
            self._append_log(f"[设置] RL 权重热切换为: {label}")
        else:
            self._append_log(f"[设置] 巫术乱斗Go 教练权重同步为: {label}")
        if self.chk_coach.isChecked():
            god_view = bool(self.chk_god_view.isChecked())
            obs = self.env.observe(0, mode="oracle" if god_view else "public")
            self._refresh_coach_ui(obs)

    def _sync_coach(self) -> None:
        ckpt_path_str = str(self.combo_rl_model.currentData() or "")
        rl_net = self._load_rl_net(ckpt_path_str) if ckpt_path_str else None
        model_name = Path(ckpt_path_str).name if (ckpt_path_str and rl_net is not None) else ""
        if self._coach is None:
            self._coach = WitchcraftGoCoach(
                db=self.db,
                config=self.env.config,
                net=rl_net,
                model_name=model_name,
                ismcts_sims=36,
            )
        else:
            self._coach.db = self.db
            self._coach.config = self.env.config
            self._coach.set_model(rl_net, model_name=model_name)

    def _on_coach_toggled(self, _checked: bool) -> None:
        self._sync_coach()
        god_view = bool(self.chk_god_view.isChecked())
        obs = self.env.observe(0, mode="oracle" if god_view else "public")
        self._refresh_coach_ui(obs)

    def _on_pool_changed(self) -> None:
        self._populate_sandbox_blessings()
        self.new_game()

    def _on_rules_reset_needed(self) -> None:
        self.new_game()

    def _on_rewind_keep_toggled(self, checked: bool) -> None:
        self.env.config.rewind_keeps_on_draw_effects = bool(checked)
        self._append_log(
            f"[设置] 回溯保留抽牌收益 -> {'开启(实机规则)' if checked else '关闭(消融对比)'}"
        )

    def new_game(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed_spin.setValue(int(seed))
        cur_seed = int(self.seed_spin.value())

        cfg = self._build_config_from_ui()
        self.env = WitchcraftBrawlEnv(cfg, self.db)
        self._refresh_rl_models(log_change=False)
        self._rebuild_bots()
        self._sync_coach()
        self._action_rng = random.Random(cur_seed ^ 0x5F3759DF)
        self._last_logged_summary_round = 0

        self.env.reset(cur_seed)
        self.log_view.clear()
        self._append_log(
            f"=== 新开对局 | 种子={cur_seed} | 模式={cfg.table_turn_mode} | "
            f"祝福池={cfg.blessing_pool_mode.upper()} | AI={self.combo_difficulty.currentText()} | "
            f"共享52张={cfg.shared_starter_deck_52} | 回溯保留收益={cfg.rewind_keeps_on_draw_effects} ==="
        )
        p0 = self.env.state.players[0]
        init_hand = ", ".join(_format_card_text(c) for c in p0.hand)
        self._append_log(f"[发牌] R1 P0(你) 起手牌: [{init_hand}] -> 点数 {p0.current_raw_score()}/{p0.round_limit}")

        self.advance_until_human_turn()
        self.refresh_ui()

    # ------------------------------------------------------------------
    # Step & Bot Advancement Controller
    # ------------------------------------------------------------------

    def _append_log(self, msg: str) -> None:
        self.log_view.appendPlainText(msg)

    def _snapshot_players(self) -> Dict[int, Dict[str, Any]]:
        snap: Dict[int, Dict[str, Any]] = {}
        for p in self.env.state.players:
            snap[p.seat] = {
                "alive": p.alive,
                "hand_len": len(p.hand),
                "hand": list(p.hand),
                "round_limit": p.round_limit,
                "base_limit": p.base_point_limit,
                "gold": p.gold,
                "is_busted": p.is_busted,
                "decision_done": p.decision_done,
                "pending_kind": p.pending_choice.kind if p.pending_choice else None,
                "pending_cards": list(p.pending_choice.cards) if p.pending_choice else [],
                "pending_meta": (
                    dict(p.pending_choice.meta) if p.pending_choice else {}
                ),
                "remaining_deck": list(p.remaining_deck),
                "used_once": set(p.once_per_round_used),
                "revive": p.revive_triggered_this_round,
                "discarded_len": len(p.discarded),
            }
        return snap

    def _describe_action(self, seat: int, action: Action) -> str:
        p = self.env.state.players[seat]
        if action.kind == ActionType.DRAW:
            return "抽牌 (DRAW)"
        if action.kind == ActionType.STAND:
            return "停牌 (STAND)"
        if action.kind == ActionType.REWIND_KEEP:
            c = p.pending_choice.cards[0] if p.pending_choice and p.pending_choice.cards else None
            return f"保留回溯牌 ({_format_card_text(c)})" if c else "保留入手牌 (REWIND_KEEP)"
        if action.kind == ActionType.REWIND_DISCARD:
            c = p.pending_choice.cards[0] if p.pending_choice and p.pending_choice.cards else None
            return f"回溯弃置 ({_format_card_text(c)})" if c else "回溯弃置 (REWIND_DISCARD)"
        if action.kind == ActionType.ENLIST_PICK and action.arg is not None:
            c = p.pending_choice.cards[action.arg] if p.pending_choice and action.arg < len(p.pending_choice.cards) else None
            return f"入伍检查选择 #{action.arg} ({_format_card_text(c)})" if c else f"入伍选择 #{action.arg}"
        if action.kind == ActionType.BUY_SLOT and action.arg is not None:
            it = p.shop_items[action.arg]
            title = it.title if it else f"槽{action.arg + 1}"
            price = it.price if it else 0
            return f"购买槽位{action.arg + 1}【{title}】(💰{price})"
        if action.kind == ActionType.TOGGLE_LOCK and action.arg is not None:
            it = p.shop_items[action.arg]
            title = it.title if it else f"槽{action.arg + 1}"
            op = "解锁" if p.shop_locked[action.arg] else "锁定"
            return f"{op}槽位{action.arg + 1}【{title}】"
        if action.kind == ActionType.REFRESH:
            return f"刷新商店 (💰{self.env.shop_engine.refresh_cost(p)})"
        if action.kind == ActionType.FINISH_SHOP:
            return "结束购买 (FINISH_SHOP)"
        if action.kind == ActionType.PACK_PICK and action.arg is not None:
            c = p.pending_choice.cards[action.arg] if p.pending_choice and action.arg < len(p.pending_choice.cards) else None
            return f"牌包选入 ({_format_card_text(c)})" if c else f"牌包选入 #{action.arg}"
        if action.kind == ActionType.PACK_SKIP:
            return "跳过牌包 (PACK_SKIP)"
        if action.kind == ActionType.SELECT_CARD and action.arg is not None:
            c = p.deck_cards[action.arg] if action.arg < len(p.deck_cards) else None
            return f"变化目标牌 ({_format_card_text(c)})" if c else f"选择牌 #{action.arg}"
        if action.kind == ActionType.SELECT_CARD_SKIP:
            return "放弃选牌 (SELECT_CARD_SKIP)"
        if action.kind == ActionType.CHANGE_EFFECT_PICK and action.arg is not None:
            effects = (
                p.pending_choice.meta.get("effects", [])
                if p.pending_choice is not None
                else []
            )
            if 0 <= action.arg < len(effects):
                eff = effects[action.arg]
                label = eff[2] if isinstance(eff, (list, tuple)) and len(eff) >= 3 else str(eff)
                return f"阶段B变化效果【{label}】"
            return f"阶段B变化效果 #{action.arg}"
        if action.kind == ActionType.CHANGE_EFFECT_SKIP:
            return "放弃本次变化 (CHANGE_EFFECT_SKIP)"
        if action.kind == ActionType.CHOOSE_SUIT and action.arg is not None:
            if 0 <= action.arg < len(CHOOSE_SUIT_ORDER):
                badge = _suit_badge_from_value(CHOOSE_SUIT_ORDER[action.arg].value)
                return f"选择主花色 {badge} (CHOOSE_SUIT {action.arg})"
            return f"选择主花色 (CHOOSE_SUIT {action.arg})"
        return f"{action.kind.value}({action.arg})"

    def _log_suit_choice_effect(self, eff: Dict[str, Any]) -> None:
        bid = str(eff.get("blessing_id", ""))
        bname = str(
            eff.get("blessing_name")
            or self.db.by_id.get(bid, {}).get("name", bid)
        )
        badge = _suit_badge_from_value(eff.get("suit"))
        morph = eff.get("morph")
        delta = int(eff.get("base_point_limit_delta", 0) or 0)
        if bid == "morph_suit":
            if (
                isinstance(morph, dict)
                and morph.get("old") is not None
                and morph.get("new") is not None
            ):
                self._append_log(
                    f"  ↳ 变形绑定主色 {badge}，已将 {_format_card_text(morph['old'])} "
                    f"变为 {_format_card_text(morph['new'])}，基础上限 {delta:+d}"
                )
            else:
                self._append_log(
                    f"  ↳ 变形绑定主色 {badge}，牌库中已无可变牌，基础上限 {delta:+d}"
                )
        else:
            self._append_log(f"  ↳ {bname}绑定主色 {badge}")

    def _log_step_diffs(
        self,
        actor_seat: int,
        action: Action,
        action_desc: str,
        prev_round: int,
        prev_turn: int,
        prev_phase: str,
        before: Dict[int, Dict[str, Any]],
        info: Dict[str, Any],
    ) -> None:
        tag = f"P{actor_seat}(你)" if actor_seat == 0 else f"P{actor_seat}"
        self._append_log(f"[R{prev_round} T{prev_turn} {prev_phase}] {tag}: {action_desc}")

        # If round did NOT just settle, log per-player table changes (covers turn_sync simultaneous reveal too!)
        summary = self.env.state.last_round_summary
        new_summary_round = summary.get("round_num") if summary else None
        settled_now = bool(info.get("round_settled")) or (
            new_summary_round is not None and new_summary_round != self._last_logged_summary_round
        )

        if prev_phase == "TABLE" and not settled_now:
            for p in self.env.state.players:
                b = before.get(p.seat)
                if not b or not p.alive:
                    continue
                ptag = f"P{p.seat}(你)" if p.seat == 0 else f"P{p.seat}"
                notes: List[str] = []

                b_rem = b.get("remaining_deck", [])
                top_before = b_rem[0] if b_rem else None
                drew_now = len(p.remaining_deck) < len(b_rem)
                if (
                    drew_now
                    and top_before is not None
                    and top_before.enchantment in ("gold", "kingdom")
                    and self.env.config.is_enchantment_consumed(top_before.enchantment)
                ):
                    if top_before.enchantment == "gold":
                        notes.append(
                            f"【黄金附术】{_format_card_text(top_before)} 触发 +5 金后立即消耗为普通牌"
                        )
                    else:
                        notes.append(
                            f"【王国附术】{_format_card_text(top_before)} 触发上限 +3 后立即消耗为普通牌"
                        )

                if len(p.hand) > b["hand_len"]:
                    new_cards = p.hand[b["hand_len"] :]
                    cards_str = ", ".join(_format_card_text(c) for c in new_cards)
                    notes.append(f"入手 {cards_str} -> {p.current_raw_score()}/{p.round_limit}")
                elif (
                    p.pending_choice is not None
                    and p.pending_choice.kind == "TABLE_REWIND"
                    and b["pending_kind"] != "TABLE_REWIND"
                ):
                    rc = p.pending_choice.cards[0]
                    notes.append(f"抽到回溯牌 {_format_card_text(rc)} (待选择保留/弃置)")
                elif (
                    p.pending_choice is not None
                    and p.pending_choice.kind == "TABLE_ENLIST"
                    and b["pending_kind"] != "TABLE_ENLIST"
                ):
                    cands = ", ".join(_format_card_text(c) for c in p.pending_choice.cards)
                    notes.append(f"入伍检查亮牌: [{cands}]")
                elif len(p.discarded) > b["discarded_len"] and b["pending_kind"] == "TABLE_REWIND":
                    dc = p.discarded[-1]
                    notes.append(f"回溯弃置 {_format_card_text(dc)}，当前 {p.current_raw_score()}/{p.round_limit}")

                lim_delta = p.round_limit - b["round_limit"]
                if lim_delta != 0:
                    notes.append(f"上限 {lim_delta:+d} (当前 {p.round_limit})")

                gold_delta = p.gold - b["gold"]
                if gold_delta != 0:
                    notes.append(f"金块 {gold_delta:+d} (当前 💰{p.gold})")

                new_once = p.once_per_round_used - b["used_once"]
                for bid in sorted(new_once):
                    bname = self.db.by_id.get(bid, {}).get("name", bid)
                    notes.append(f"防爆触发【{bname}】")

                if p.is_busted and not b["is_busted"]:
                    rev_note = "（复生触发: 上限+1, 金+3, 扣血-1）" if p.revive_triggered_this_round else ""
                    notes.append(f"💥爆牌{rev_note}")

                if notes:
                    self._append_log(f"  ↳ {ptag}: " + " | ".join(notes))

        if prev_phase == "SHOP" and self.env.state.phase == "SHOP":
            p0_now = self.env.state.players[0]
            b0 = before.get(0, {})
            pending_now = p0_now.pending_choice
            effect_info = info.get("effect") if isinstance(info.get("effect"), dict) else {}
            if (
                action.kind == ActionType.BUY_SLOT
                and pending_now is not None
                and pending_now.kind == "SHOP_CHOOSE_SUIT"
            ):
                self._append_log(
                    f"  ↳ 购入选花色祝福【{pending_now.meta.get('blessing_name', '')}】："
                    "请在商店面板从 4 种花色中指定绑定主花色"
                )
            if action.kind == ActionType.BUY_SLOT and effect_info.get("first_buy_half_price_bumped"):
                self._append_log(
                    f"  ↳ 本轮首个常规祝福已购入【{effect_info.get('blessing_name', '')}】："
                    f"货架剩余常规祝福立即涨价 "
                    f"¥{effect_info.get('old_regular_price', self.env.config.regular_blessing_half_price)} → "
                    f"¥{effect_info.get('new_regular_price', self.env.config.regular_blessing_price)}"
                    "（本轮刷新出的常规祝福同为 ¥6；锁定可留至下轮重置为 ¥3）"
                )
            if action.kind == ActionType.CHOOSE_SUIT:
                self._log_suit_choice_effect(effect_info)
            if action.kind == ActionType.REFRESH:
                shelf_txt = ", ".join(
                    f"{i + 1}.{it.title}(¥{it.price}"
                    f"{',-' + str(it.discount_pct) + '%' if it.discount_pct else ''}"
                    f"{'锁定' if it.is_locked else ''})"
                    for i, it in enumerate(p0_now.shop_items)
                    if it is not None
                )
                if p0_now.bought_regular_blessing_this_round:
                    price_note = "本轮已享首买半价，常规祝福恢复 ¥6 (0%)"
                else:
                    price_note = "本轮尚未首买，常规祝福仍为 -50% 半价 ¥3"
                self._append_log(
                    f"  ↳ 刷新商店：{price_note}；锁槽保留自身价格；P0 货架: [{shelf_txt}]"
                )
            if (
                action.kind == ActionType.BUY_SLOT
                and pending_now is not None
                and pending_now.kind == "SHOP_TARGET"
            ):
                change_title = str(pending_now.meta.get("change_title", "变化卡"))
                idxs = list(pending_now.meta.get("deck_indices", []))
                cand_txt = "、".join(_format_card_text(c) for c in pending_now.cards)
                self._append_log(
                    f"  ↳ 变化卡阶段A（7选1）：【{change_title}】随机亮出 {len(pending_now.cards)} 张"
                    f"（牌库索引 {idxs}）：{cand_txt}；可选择1张或放弃选牌"
                )
            elif (
                action.kind == ActionType.SELECT_CARD
                and pending_now is not None
                and pending_now.kind == "SHOP_CHANGE_EFFECT"
            ):
                change_title = str(pending_now.meta.get("change_title", "变化卡"))
                target = pending_now.cards[0] if pending_now.cards else None
                effects = list(pending_now.meta.get("effects", []))
                eff_txt = "、".join(
                    str(e[2]) for e in effects if isinstance(e, (list, tuple)) and len(e) >= 3
                )
                self._append_log(
                    f"  ↳ 变化卡阶段B（4选1）：【{change_title}】目标 "
                    f"{_format_card_text(target) if target else '-'}；可选效果：{eff_txt}；可执行或放弃"
                )
            elif action.kind == ActionType.SELECT_CARD_SKIP:
                self._append_log("  ↳ 变化卡阶段A：已放弃选牌，牌库不发生任何改动")
            elif action.kind == ActionType.CHANGE_EFFECT_PICK:
                prev_effects = list(b0.get("pending_meta", {}).get("effects", []))
                label = "?"
                if action.arg is not None and 0 <= action.arg < len(prev_effects):
                    eff = prev_effects[action.arg]
                    label = str(eff[2]) if isinstance(eff, (list, tuple)) and len(eff) >= 3 else str(eff)
                self._append_log(
                    f"  ↳ 变化卡阶段B：精准执行【{label}】 -> 牌库现 {len(p0_now.deck_cards)} 张"
                )
            elif action.kind == ActionType.CHANGE_EFFECT_SKIP:
                self._append_log("  ↳ 变化卡阶段B：已放弃本次变化，目标牌保持原样")

        if settled_now and summary and new_summary_round != self._last_logged_summary_round:
            self._last_logged_summary_round = int(new_summary_round)
            rnum = summary["round_num"]
            pen = summary["penalty"]
            parts: List[str] = []
            for seat in sorted(summary["scores"].keys()):
                sc = summary["scores"][seat]
                busted = summary["busted"].get(seat, False)
                dmg = summary["damages"].get(seat, 0)
                gg = summary["gold_gains"].get(seat, 0)
                hp_now = self.env.state.players[seat].hp_carrot
                st_str = "爆牌(0)" if busted else f"{sc}分"
                parts.append(f"P{seat}:{st_str} -血{dmg}(剩{hp_now}) +金{gg}")
            elim = summary.get("eliminated", [])
            elim_str = f" | 淘汰: {['P'+str(s) for s in elim]}" if elim else ""
            self._append_log(f"=== 第 {rnum} 轮结算 (惩罚-{pen}血) === " + " ; ".join(parts) + elim_str)
            for seat in sorted(summary["scores"].keys()):
                pl = self.env.state.players[seat]
                if "all_souls" in pl.blessing_ids:
                    hand_before = list((before.get(seat) or {}).get("hand", []))
                    plain_cnt = sum(1 for c in hand_before if c.enchantment is None)
                    kept_cnt = len(hand_before) - plain_cnt
                    self._append_log(
                        f"  ↳ P{seat}【众魂】结算：仅给 {plain_cnt} 张无附术手牌贴附术；"
                        f"已有附术 {kept_cnt} 张保留不覆盖"
                    )
            if self.env.state.phase == "SHOP":
                p0 = self.env.state.players[0]
                items_str = ", ".join(
                    f"{i+1}.{it.title}(💰{it.price}{',-50%' if it.discount_pct else ''})"
                    for i, it in enumerate(p0.shop_items)
                    if it is not None
                )
                self._append_log(
                    f"--- 进入第 {rnum} 轮商店 | 起始标识->P{self.env.state.start_player_seat} | P0货架: [{items_str}] ---"
                )
                locked_notes: List[str] = []
                for i, it in enumerate(p0.shop_items):
                    if it is None or not it.is_locked:
                        continue
                    matched_lock = self.env._match_shop_blessing(it)
                    if matched_lock is None:
                        continue
                    if bool(matched_lock.get("occupies_slot", True)):
                        disc_txt = f" -{it.discount_pct}%" if it.discount_pct else ""
                        locked_notes.append(
                            f"槽{i + 1}锁定常规祝福【{it.title}】跨轮重置为 ¥{it.price}{disc_txt}"
                        )
                    else:
                        disc_txt = f" -{it.discount_pct}%" if it.discount_pct else " (0% 原价)"
                        locked_notes.append(
                            f"槽{i + 1}锁定额外祝福【{it.title}】保持锁定价格 ¥{it.price}{disc_txt}"
                        )
                if locked_notes:
                    self._append_log("  ↳ " + " | ".join(locked_notes))

        if prev_phase == "SHOP" and self.env.state.phase == "TABLE":
            p0 = self.env.state.players[0]
            if p0.alive:
                init_hand = ", ".join(_format_card_text(c) for c in p0.hand)
                self._append_log(
                    f"--- 进入第 {self.env.state.round_num} 轮牌桌 | 起始标识 P{self.env.state.start_player_seat} | "
                    f"P0起手: [{init_hand}] ({p0.current_raw_score()}/{p0.round_limit}) ---"
                )

        if self.env.state.done:
            ranked = self._ranked_players()
            rank_str = " | ".join(
                f"第{idx+1}名 P{pl.seat}({'存活 '+str(pl.hp_carrot)+'血' if pl.alive else '淘汰R'+str(pl.eliminated_round)}, 💰{pl.gold})"
                for idx, pl in enumerate(ranked)
            )
            self._append_log(f"=== 对局终局 === {rank_str}")

    def submit_human_action(self, action: Action) -> None:
        if self.env.state.done or self.env.current_actor() != 0:
            return
        legal = self.env.legal_actions(0)
        if action not in legal:
            self._append_log(f"[警告] 非法操作忽略: {action}")
            return

        before = self._snapshot_players()
        prev_round = self.env.state.round_num
        prev_turn = self.env.state.turn_num
        prev_phase = self.env.state.phase
        desc = self._describe_action(0, action)

        _st, _rew, _done, info = self.env.step(0, action)
        self._log_step_diffs(0, action, desc, prev_round, prev_turn, prev_phase, before, info)

        self.advance_until_human_turn()
        self.refresh_ui()

    def advance_until_human_turn(self) -> None:
        guard = 0
        max_steps = 5000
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
            obs = self.env.observe(actor, mode="public")
            action = bot.select_action(obs, legal, self._action_rng)

            before = self._snapshot_players()
            prev_round = self.env.state.round_num
            prev_turn = self.env.state.turn_num
            prev_phase = self.env.state.phase
            desc = self._describe_action(actor, action)

            _st, _rew, _done, info = self.env.step(actor, action)
            self._log_step_diffs(actor, action, desc, prev_round, prev_turn, prev_phase, before, info)
            guard += 1

    # ------------------------------------------------------------------
    # Sandbox Testing Tools
    # ------------------------------------------------------------------

    def sandbox_add_gold(self, amount: int = 10) -> None:
        p0 = self.env.state.players[0]
        p0.gold += int(amount)
        self._append_log(f"[沙盒] P0 金块 +{amount} (当前: 💰{p0.gold})")
        self.refresh_ui()

    def sandbox_grant_blessing(self, blessing_id: Optional[str] = None) -> None:
        bid = blessing_id or str(self.combo_sandbox_blessing.currentData() or "")
        if not bid:
            return
        p0 = self.env.state.players[0]
        binfo = self.db.by_id.get(bid, {})
        bname = binfo.get("name", bid)
        if bid in p0.blessing_ids:
            self._append_log(f"[沙盒] P0 已持有【{bname}】({bid})，未重复添加")
            return

        base_before = p0.base_point_limit

        if bid in SUIT_CHOICE_BLESSINGS:
            if self.env.state.phase == "SHOP" and p0.pending_choice is None:
                p0.blessing_ids.append(bid)
                p0.pending_choice = PendingChoice(
                    kind="SHOP_CHOOSE_SUIT",
                    cards=[],
                    meta={"blessing_id": bid, "blessing_name": bname},
                )
                self._append_log(
                    f"[沙盒] 赋予 P0 选花色祝福【{bname}】({bid})：请在商店面板选择绑定主花色"
                )
                self.refresh_ui()
                return

            p0.blessing_ids.append(bid)
            obs = self.env.observe(0, mode="public")
            legal = [Action(ActionType.CHOOSE_SUIT, i) for i in range(4)]
            rec_act = HeuristicBot(self.db, self.env)._decide_choose_suit(
                obs, self.env.to_game_state(0), legal
            )
            suit_idx = int(rec_act.arg) if rec_act.arg is not None else 0
            chosen_suit = CHOOSE_SUIT_ORDER[suit_idx]
            suit_res = apply_blessing_suit_choice(p0, bid, chosen_suit, self.env._rng)
            if self.env.state.phase == "TABLE":
                base_delta = p0.base_point_limit - base_before
                if base_delta != 0:
                    p0.round_limit += base_delta
                _reconcile_table_decks(p0)
            self._append_log(
                f"[沙盒] 赋予 P0 祝福【{bname}】({bid}) | "
                f"上限={p0.round_limit if self.env.state.phase == 'TABLE' else p0.base_point_limit} | "
                f"牌库={len(p0.deck_cards)}张"
            )
            self._log_suit_choice_effect(
                {
                    "blessing_id": bid,
                    "blessing_name": bname,
                    "suit": chosen_suit.value,
                    "morph": suit_res.get("morph"),
                    "base_point_limit_delta": suit_res.get("base_point_limit_delta", 0),
                }
            )
            self.refresh_ui()
            return

        p0.blessing_ids.append(bid)
        self.env.registry.dispatch_single(
            bid,
            "on_acquire",
            p0,
            rng=self.env._rng,
            config=self.env.config,
        )
        ensure_blessing_params(p0, self.env._rng)

        if self.env.state.phase == "TABLE":
            base_delta = p0.base_point_limit - base_before
            if base_delta != 0:
                p0.round_limit += base_delta
            if bid == "disarmament":
                while len(p0.hand) > self.env.config.disarmament_hand_limit:
                    evicted = p0.hand.pop(0)
                    p0.discarded.append(evicted)
                    if p0.score_override is not None:
                        p0.score_override_hand_len = max(0, p0.score_override_hand_len - 1)
            _reconcile_table_decks(p0)

        self._append_log(
            f"[沙盒] 赋予 P0 祝福【{bname}】({bid}) | 上限={p0.round_limit if self.env.state.phase == 'TABLE' else p0.base_point_limit} | 牌库={len(p0.deck_cards)}张"
        )
        self.refresh_ui()

    def sandbox_topdeck_card(
        self,
        rank: Optional[str] = None,
        suit: Optional[Suit] = None,
        enchantment: Optional[str] = None,
    ) -> None:
        r = rank if rank is not None else str(self.combo_sandbox_rank.currentData() or "10")
        s = suit if suit is not None else (self.combo_sandbox_suit.currentData() or Suit.HEARTS)
        e = enchantment if enchantment is not None else self.combo_sandbox_ench.currentData()

        card = Card(rank=r, suit=s, enchantment=e)
        p0 = self.env.state.players[0]
        p0.deck_cards.insert(0, card)
        p0.remaining_deck.insert(0, card)

        self._append_log(
            f"[沙盒] P0 塞牌堆顶: {_format_card_text(card)} (牌库总 {len(p0.deck_cards)} 张, 剩余 {len(p0.remaining_deck)} 张)"
        )
        self.refresh_ui()

    # ------------------------------------------------------------------
    # UI Refresh
    # ------------------------------------------------------------------

    def _ranked_players(self) -> List[PlayerSimState]:
        def _rank_key(p: PlayerSimState) -> Tuple[int, int, int, int, int, int]:
            return (
                1 if p.alive else 0,
                p.hp_carrot,
                p.eliminated_round if p.eliminated_round is not None else 999,
                p.round_settled_score,
                p.gold,
                -p.seat,
            )

        return sorted(self.env.state.players, key=_rank_key, reverse=True)

    def refresh_ui(self) -> None:
        st = self.env.state
        pen = self.env.config.failure_penalty(st.round_num)
        phase_cn = _PHASE_CN.get(st.phase, st.phase)
        self.lbl_status.setText(
            f"第 {st.round_num} 轮 · 第 {st.turn_num} 回合 · 失败惩罚 -{pen} 血 · {phase_cn} · 起始标识 P{st.start_player_seat}"
        )

        god_view = bool(self.chk_god_view.isChecked())
        obs = self.env.observe(0, mode="oracle" if god_view else "public")

        if st.done or st.phase == "DONE":
            self.center_stack.setCurrentIndex(2)
            self._refresh_done_view()
        elif st.phase == "SHOP":
            self.center_stack.setCurrentIndex(1)
            self._refresh_shop_view(obs)
        else:
            self.center_stack.setCurrentIndex(0)
            self._refresh_table_view(obs, god_view)

        self._refresh_coach_ui(obs)

    def _refresh_coach_ui(self, obs: PlayerObservation) -> None:
        st = self.env.state
        enabled = bool(self.chk_coach.isChecked())
        is_p0_turn = (
            (not st.done)
            and st.phase != "DONE"
            and self.env.current_actor() == 0
        )
        legal = self.env.legal_actions(0) if is_p0_turn else []

        if not enabled:
            self.coach_banner.hide()
            self._last_coach_advice = None
            if st.done or st.phase == "DONE":
                self.ai_advice_box.setPlainText(
                    "对局已结束。勾选顶栏「🧠 巫术乱斗Go 教练」可在新局实时开启全阶段建议。"
                )
            elif st.phase == "SHOP":
                p0 = st.players[0]
                if p0.pending_choice is not None:
                    self.ai_advice_box.setPlainText(
                        f"当前处于商店子选择 ({p0.pending_choice.kind})。\n"
                        "勾选顶栏「🧠 巫术乱斗Go 教练」可获取全选项推荐概率。"
                    )
                else:
                    self.ai_advice_box.setPlainText(self.lbl_shop_headline.text())
            else:
                self.ai_advice_box.setPlainText(self.lbl_ai_advice.text())
            return

        if not is_p0_turn or not legal:
            self.coach_banner.hide()
            self._last_coach_advice = None
            self.ai_advice_box.setPlainText(
                "🧠 巫术乱斗Go 教练：当前非 P0 操作回合或对局已结束，等待下一操作节点。"
            )
            return

        self._sync_coach()
        assert self._coach is not None
        advice = self._coach.advise(obs, legal)
        self._last_coach_advice = advice

        self.lbl_coach_headline.setText(
            f"🧠 巫术乱斗Go · {advice.stage_label}  |  {advice.headline}"
        )
        compact_lines = advice.compact_bar_text.splitlines()
        second_line = compact_lines[1] if len(compact_lines) > 1 else ""
        val_tag = f"  ·  V={advice.state_value:+.2f}" if advice.state_value is not None else ""
        meta_prefix = f"[{advice.engine_label}{val_tag} · {advice.elapsed_ms:.0f}ms]"
        self.lbl_coach_detail.setText(
            f"{meta_prefix}  {second_line}" if second_line else meta_prefix
        )
        self.coach_banner.show()
        self.ai_advice_box.setPlainText("\n".join(advice.detail_lines))

    def _refresh_table_view(self, obs: PlayerObservation, god_view: bool) -> None:
        for seat, card_widget in self.opponent_cards.items():
            card_widget.update_view(
                self.env, obs, self.db, god_view, asset_loader=self.asset_loader
            )

        p0 = self.env.state.players[0]
        self.lbl_p0_start.setVisible(self.env.state.start_player_seat == 0)

        ench_name = (
            _ENCHANT_META[obs.next_card_enchantment][0]
            if obs.next_card_enchantment in _ENCHANT_META
            else ("普通" if p0.remaining_deck else "牌库已空")
        )
        top_extra = f" ({_format_card_text(p0.remaining_deck[0])})" if (god_view and p0.remaining_deck) else ""
        extra_str = f" (+{obs.round_extra_points})" if obs.round_extra_points else ""
        bust_str = " [已爆牌]" if obs.is_busted else (" [已停牌]" if obs.decision_done else "")
        self.lbl_p0_kpi.setText(
            f"萝卜 {obs.hp_carrot}/{obs.hp_max}  |  金块 💰 {obs.gold}  |  "
            f"点数: {obs.current_score} / {obs.round_limit}{extra_str}{bust_str}  |  "
            f"牌库剩 {len(p0.remaining_deck)} 张  |  牌堆顶咒符: {ench_name}{top_extra}"
        )

        # 牌堆顶预览大卡片 + 条件过滤精确反推下张候选牌
        rem_cards = list(obs.remaining_deck)
        top_ench = obs.next_card_enchantment if obs.next_card_enchantment in _ENCHANT_META else None
        self.lbl_topdeck_title.setText(
            f"牌堆顶预览 · 条件过滤精确反推（剩余牌库 {len(rem_cards)} 张）"
        )
        if not rem_cards:
            self.topdeck_back_img_label.clear()
            self.topdeck_back_img_label.hide()
            self.topdeck_back_frame.setStyleSheet(
                "QFrame { background-color: #1F2937; border: 2px dashed #475569; border-radius: 10px; }"
            )
            self.topdeck_back_label.setText("牌库\n已空")
            self.topdeck_back_label.setStyleSheet(
                "color: #64748B; font-size: 14px; font-weight: bold; border: none;"
            )
            self.lbl_topdeck_candidates.setText("牌库已空，无候选牌可反推。")
        elif top_ench is not None:
            cn, bg, fg = _ENCHANT_META[top_ench]
            back_pm = self.asset_loader.get_enchant_back_pixmap(top_ench, 96, 98)
            if back_pm is not None:
                self.topdeck_back_frame.setStyleSheet(
                    f"QFrame {{ background-color: #0F172A; border: 2px solid {bg}; border-radius: 10px; }}"
                )
                self.topdeck_back_img_label.setPixmap(back_pm)
                self.topdeck_back_img_label.show()
                self.topdeck_back_label.setText(f"{cn}卡背")
                self.topdeck_back_label.setStyleSheet(
                    f"color: {bg}; font-size: 12px; font-weight: bold; border: none;"
                )
            else:
                self.topdeck_back_img_label.clear()
                self.topdeck_back_img_label.hide()
                self.topdeck_back_frame.setStyleSheet(
                    f"QFrame {{ background-color: {bg}; border: 2px solid #F8FAFC; border-radius: 10px; }}"
                )
                self.topdeck_back_label.setText(f"{cn}\n卡背")
                self.topdeck_back_label.setStyleSheet(
                    f"color: {fg}; font-size: 15px; font-weight: bold; border: none;"
                )
            candidates = [c for c in rem_cards if c.enchantment == top_ench]
            candidates.sort(key=lambda c: (c.base_value, c.suit.value, c.rank))
            if len(candidates) == 1:
                self.lbl_topdeck_candidates.setText(
                    f"🎯 100% 锁定下张牌：{_format_card_paren(candidates[0])}"
                )
            elif candidates:
                cand_txt = "、".join(_format_card_paren(c) for c in candidates)
                self.lbl_topdeck_candidates.setText(
                    f"下张必为【{cn}】附术，候选 {len(candidates)} 张：{cand_txt}"
                )
            else:
                self.lbl_topdeck_candidates.setText(
                    f"下张为【{cn}】附术（牌库中尚未同步到对应附术牌，已平滑回退旧概率模型）"
                )
        else:
            back_pm = self.asset_loader.get_enchant_back_pixmap("plain", 96, 98)
            if back_pm is not None:
                self.topdeck_back_frame.setStyleSheet(
                    "QFrame { background-color: #0F172A; border: 2px solid #60A5FA; border-radius: 10px; }"
                )
                self.topdeck_back_img_label.setPixmap(back_pm)
                self.topdeck_back_img_label.show()
                self.topdeck_back_label.setText("普通蓝背")
                self.topdeck_back_label.setStyleSheet(
                    "color: #93C5FD; font-size: 12px; font-weight: bold; border: none;"
                )
            else:
                self.topdeck_back_img_label.clear()
                self.topdeck_back_img_label.hide()
                self.topdeck_back_frame.setStyleSheet(
                    "QFrame { background-color: #1D4ED8; border: 2px solid #93C5FD; border-radius: 10px; }"
                )
                self.topdeck_back_label.setText("普通\n蓝背")
                self.topdeck_back_label.setStyleSheet(
                    "color: #FFFFFF; font-size: 15px; font-weight: bold; border: none;"
                )
            candidates = [c for c in rem_cards if c.enchantment not in _ENCHANT_META]
            candidates.sort(key=lambda c: (c.base_value, c.suit.value, c.rank))
            excluded = len(rem_cards) - len(candidates)
            if candidates:
                cand_txt = "、".join(_format_card_paren(c) for c in candidates)
                self.lbl_topdeck_candidates.setText(
                    f"下张为【普通蓝背】（已排除 {excluded} 张附术牌），"
                    f"候选 {len(candidates)} 张：{cand_txt}"
                )
            else:
                self.lbl_topdeck_candidates.setText(
                    f"下张为【普通蓝背】（已排除 {excluded} 张附术牌），但牌库中暂无可匹配普通牌"
                )

        # Visual Hand
        _clear_layout(self.hand_flow)
        for c in p0.hand:
            self.hand_flow.addWidget(
                _make_poker_card_widget(c, compact=False, asset_loader=self.asset_loader)
            )

        # AI Advice
        if p0.is_busted:
            self.lbl_ai_advice.setText("🤖 AI 建议：当前已爆牌，本轮结算 0 分。")
        elif p0.decision_done:
            self.lbl_ai_advice.setText(
                f"🤖 AI 建议：已停牌锁定当前点数 {obs.current_score}（额外 +{obs.round_extra_points}），等待同桌结算。"
            )
        elif len(p0.remaining_deck) == 0:
            self.lbl_ai_advice.setText("🤖 AI 建议：剩余牌库为 0 张，建议直接停牌 (STAND)。")
        else:
            gs = self.env.to_game_state(0)
            res = solve_turn(gs)
            hooks_txt = "、".join(res.active_blessing_hooks) if res.active_blessing_hooks else "无"
            self.lbl_ai_advice.setText(
                f"🤖 AI 建议：【{res.recommendation_cn}】 | 停牌分 {res.stand_final_score} · "
                f"抽牌期望 {res.draw_expected_score:.2f} · 下次爆牌率 {res.immediate_bust_prob*100:.1f}%\n"
                f"   生效钩子：{hooks_txt}\n"
                f"   解析：{res.reason}"
            )

        # Dynamic Action Buttons strictly from legal_actions(0)
        legal = self.env.legal_actions(0) if (not self.env.state.done and self.env.current_actor() == 0) else []
        legal_set = set(legal)

        if p0.pending_choice is not None and p0.pending_choice.kind == "TABLE_REWIND":
            self.action_stack.setCurrentIndex(1)
            _clear_layout(self.rewind_card_holder)
            rcard = p0.pending_choice.cards[0]
            self.rewind_card_holder.addWidget(
                _make_poker_card_widget(rcard, compact=False, asset_loader=self.asset_loader)
            )
            self.lbl_rewind_hint.setText(
                f"抽到回溯牌 {_format_card_text(rcard)}！当前 {obs.current_score}/{obs.round_limit}，请选择保留或弃置："
            )
            self.btn_rewind_keep.setEnabled(Action(ActionType.REWIND_KEEP) in legal_set)
            self.btn_rewind_discard.setEnabled(Action(ActionType.REWIND_DISCARD) in legal_set)
        elif p0.pending_choice is not None and p0.pending_choice.kind == "TABLE_ENLIST":
            self.action_stack.setCurrentIndex(2)
            cands = p0.pending_choice.cards
            for idx, btn in enumerate(self.enlist_buttons):
                if idx < len(cands):
                    btn.setVisible(True)
                    btn.setText(f"选择 {_format_card_text(cands[idx])} (ENLIST_PICK {idx})")
                    btn.setEnabled(Action(ActionType.ENLIST_PICK, idx) in legal_set)
                else:
                    btn.setVisible(False)
        else:
            self.action_stack.setCurrentIndex(0)
            self.btn_draw.setEnabled(Action(ActionType.DRAW) in legal_set)
            self.btn_stand.setEnabled(Action(ActionType.STAND) in legal_set)

        # Self Blessings & Deck Drawer
        self._refresh_self_tabs(p0, god_view)

    def _refresh_self_tabs(self, p0: PlayerSimState, god_view: bool) -> None:
        reg_cnt = self.env.shop_engine.count_regular_slots(p0)
        ext_cnt = len(p0.blessing_ids) - reg_cnt
        self.self_tabs.setTabText(0, f"已持祝福 ({reg_cnt}/{self.env.config.regular_blessing_slots} 常规 + {ext_cnt} 额外)")

        if not p0.blessing_ids:
            self.blessings_text.setPlainText("当前未持有任何祝福。")
        else:
            lines: List[str] = []
            for bid in p0.blessing_ids:
                b = self.db.by_id.get(bid, {})
                bname = b.get("name", bid)
                occ = b.get("occupies_slot", True)
                slot_lbl = "常规占槽" if occ else "额外不占槽"
                desc = b.get("description", "")
                extra_param = _bound_suit_badge(bid, p0.blessing_params)
                lines.append(f"• 【{bname}】{extra_param} ({slot_lbl})\n  {desc}")
            self.blessings_text.setPlainText("\n".join(lines))

        if god_view:
            rem_list = list(p0.remaining_deck)
            rem_title = f"剩余牌库 ({len(rem_list)}张 · 上帝视角真实发牌顺序：顶→底)"
        else:
            rem_list = sorted(p0.remaining_deck, key=lambda c: (c.suit.value, c.rank, c.enchantment or ""))
            rem_title = f"剩余牌库 ({len(rem_list)}张 · 按花色点数排序)"

        all_list = sorted(p0.deck_cards, key=lambda c: (c.suit.value, c.rank, c.enchantment or ""))
        rem_str = " ".join(_format_card_text(c) for c in rem_list) or "空"
        disc_str = " ".join(_format_card_text(c) for c in p0.discarded) or "空"
        all_str = " ".join(_format_card_text(c) for c in all_list) or "空"
        self.deck_detail_text.setPlainText(
            f"{rem_title}:\n  {rem_str}\n\n"
            f"弃牌堆 ({len(p0.discarded)}张):\n  {disc_str}\n\n"
            f"全部牌库 ({len(all_list)}张):\n  {all_str}"
        )

    def _update_shop_price_banner(self, p0: PlayerSimState) -> None:
        if not self.env.config.first_regular_blessing_half_price_per_round:
            self.lbl_shop_price_banner.setText("常规祝福按条件折扣生成（首买半价规则已关闭）")
            self.lbl_shop_price_banner.setStyleSheet(
                "background-color: #1E293B; color: #CBD5E1; border: 1px solid #334155; "
                "border-radius: 6px; padding: 7px 12px; font-size: 13px; font-weight: bold;"
            )
            return
        if not p0.bought_regular_blessing_this_round:
            self.lbl_shop_price_banner.setText(
                f"✨ 本轮首次购买常规祝福 -50% 半价 (¥{self.env.config.regular_blessing_half_price})"
            )
            self.lbl_shop_price_banner.setStyleSheet(
                "background-color: #052E16; color: #86EFAC; border: 1px solid #22C55E; "
                "border-radius: 6px; padding: 7px 12px; font-size: 13px; font-weight: bold;"
            )
        else:
            self.lbl_shop_price_banner.setText(
                f"本轮已享首买半价 · 剩余常规祝福恢复 ¥{self.env.config.regular_blessing_price}"
                "（锁定可留至下轮重置为 ¥3）"
            )
            self.lbl_shop_price_banner.setStyleSheet(
                "background-color: #451A03; color: #FCD34D; border: 1px solid #F59E0B; "
                "border-radius: 6px; padding: 7px 12px; font-size: 13px; font-weight: bold;"
            )

    def _refresh_shop_self_tabs(self, p0: PlayerSimState) -> None:
        """商店常驻「己方牌库与已持祝福」双页签面板（所有子选择状态下均可见）。"""
        suit_order = (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS)
        counts: Dict[Suit, int] = {s: 0 for s in suit_order}
        wild_cnt = 0
        for c in p0.deck_cards:
            if c.suit == Suit.WILD or c.enchantment == "wild":
                wild_cnt += 1
            elif c.suit in counts:
                counts[c.suit] += 1
        self.shop_self_tabs.setTabText(
            0,
            f"牌库明细 (共 {len(p0.deck_cards)} 张 | "
            f"♠{counts[Suit.SPADES]} ♥{counts[Suit.HEARTS]} "
            f"♦{counts[Suit.DIAMONDS]} ♣{counts[Suit.CLUBS]})",
        )
        deck_lines: List[str] = [
            f"己方牌库共 {len(p0.deck_cards)} 张 | "
            f"♠黑桃 {counts[Suit.SPADES]} · ♥红桃 {counts[Suit.HEARTS]} · "
            f"♦方块 {counts[Suit.DIAMONDS]} · ♣梅花 {counts[Suit.CLUBS]}"
            + (f" · 多彩/万能 {wild_cnt}" if wild_cnt else "")
        ]
        for suit in suit_order:
            group = sorted(
                [c for c in p0.deck_cards if c.suit == suit],
                key=lambda c: (c.rank, c.enchantment or ""),
            )
            group_txt = " ".join(_format_card_text(c) for c in group) or "（无）"
            deck_lines.append(f"{suit.symbol} {suit.cn_name} ({len(group)} 张): {group_txt}")
        wild_group = sorted(
            [c for c in p0.deck_cards if c.suit == Suit.WILD or c.enchantment == "wild"],
            key=lambda c: (c.suit.value, c.rank, c.enchantment or ""),
        )
        if wild_group:
            deck_lines.append(
                f"★ 多彩/万能 ({len(wild_group)} 张): "
                + " ".join(_format_card_text(c) for c in wild_group)
            )
        self.shop_deck_text.setPlainText("\n".join(deck_lines))

        reg_cnt = self.env.shop_engine.count_regular_slots(p0)
        ext_cnt = len(p0.blessing_ids) - reg_cnt
        self.shop_self_tabs.setTabText(
            1,
            f"已持祝福 ({reg_cnt}/{self.env.config.regular_blessing_slots} 常规 + {ext_cnt} 额外)",
        )
        if not p0.blessing_ids:
            self.shop_blessings_text.setPlainText("当前未持有任何祝福。")
        else:
            blines: List[str] = []
            for bid in p0.blessing_ids:
                b = self.db.by_id.get(bid, {})
                bname = b.get("name", bid)
                occ = b.get("occupies_slot", True)
                slot_lbl = "常规占槽" if occ else "额外不占槽"
                desc = b.get("description", "")
                bd = _bound_suit_badge(bid, p0.blessing_params)
                blines.append(f"• 【{bname}】{bd} ({slot_lbl})\n  {desc}")
            self.shop_blessings_text.setPlainText("\n".join(blines))

    def _refresh_shop_view(self, obs: PlayerObservation) -> None:
        p0 = self.env.state.players[0]
        reg_cnt = self.env.shop_engine.count_regular_slots(p0)
        self.lbl_shop_kpi.setText(
            f"萝卜 {obs.hp_carrot}/{obs.hp_max}  |  金块 💰 {obs.gold}  |  "
            f"常规祝福槽 {reg_cnt}/{self.env.config.regular_blessing_slots}  |  "
            f"牌库 {len(p0.deck_cards)} 张  |  基础上限 {obs.base_point_limit} / 永久额外 +{obs.perm_extra_points}  |  "
            f"⏱ {obs.shop_time_remaining:.1f}s"
        )
        self._update_shop_price_banner(p0)
        self._refresh_shop_self_tabs(p0)

        legal = self.env.legal_actions(0) if (not self.env.state.done and self.env.current_actor() == 0) else []
        legal_set = set(legal)

        if p0.pending_choice is not None and p0.pending_choice.kind == "SHOP_PACK":
            self.shop_stack.setCurrentIndex(1)
            pack_title = str(p0.pending_choice.meta.get("pack_title", "卡包"))
            self.lbl_pack_title.setText(f"打开【{pack_title}】：点击 1 张加入牌库，或跳过不要")
            cands = p0.pending_choice.cards
            for idx, btn in enumerate(self.pack_buttons):
                if idx < len(cands):
                    btn.setVisible(True)
                    btn.setText(f"加入 {_format_card_text(cands[idx])}\n(PACK_PICK {idx})")
                    btn.setEnabled(Action(ActionType.PACK_PICK, idx) in legal_set)
                else:
                    btn.setVisible(False)
            self.btn_pack_skip.setEnabled(Action(ActionType.PACK_SKIP) in legal_set)
            return

        if p0.pending_choice is not None and p0.pending_choice.kind == "SHOP_TARGET":
            self.shop_stack.setCurrentIndex(2)
            change_title = str(p0.pending_choice.meta.get("change_title", "变化卡"))
            idxs = list(p0.pending_choice.meta.get("deck_indices", []))
            if not idxs:
                idxs = list(range(len(p0.deck_cards)))
            self.lbl_target_title.setText(
                f"阶段 A/2 ·【{change_title}】从牌库随机亮出的 {len(p0.pending_choice.cards)} 张中"
                "选 1 张目标（也可放弃选牌）："
            )
            effects = list(p0.pending_choice.meta.get("effects", []))
            if effects:
                eff_txt = "   |   ".join(
                    f"{i + 1}. "
                    + (
                        str(e[2])
                        if isinstance(e, (list, tuple)) and len(e) >= 3
                        else str(e)
                    )
                    for i, e in enumerate(effects)
                )
                self.lbl_target_effects.setText(
                    f"⚡ 同屏预抽 {len(effects)} 项候选效果（与右侧候选牌联动）：{eff_txt}"
                )
            else:
                self.lbl_target_effects.setText("预抽 4 项候选效果：未提供")
            _clear_layout(self.target_flow)
            self._target_card_buttons = []
            for pos, deck_idx in enumerate(idxs):
                card = (
                    p0.pending_choice.cards[pos]
                    if pos < len(p0.pending_choice.cards)
                    else p0.deck_cards[deck_idx]
                )
                b = QPushButton(f"牌库#{deck_idx + 1} {_format_card_text(card)}")
                b.setMinimumSize(116, 46)
                color = _suit_color(card.suit)
                b.setStyleSheet(
                    f"QPushButton {{ background-color: #1E293B; color: {color}; border: 1px solid #475569; "
                    "border-radius: 6px; padding: 6px 8px; font-weight: bold; }} "
                    "QPushButton:hover:enabled { border-color: #E879F9; background-color: #2E1065; }"
                )
                b.setEnabled(Action(ActionType.SELECT_CARD, int(deck_idx)) in legal_set)
                b.clicked.connect(
                    lambda _checked=False, i=int(deck_idx): self.submit_human_action(
                        Action(ActionType.SELECT_CARD, i)
                    )
                )
                self._target_card_buttons.append(b)
                self.target_flow.addWidget(b)
            self.btn_target_skip.setEnabled(
                Action(ActionType.SELECT_CARD_SKIP) in legal_set
            )
            return

        if p0.pending_choice is not None and p0.pending_choice.kind == "SHOP_CHANGE_EFFECT":
            self.shop_stack.setCurrentIndex(3)
            change_title = str(p0.pending_choice.meta.get("change_title", "变化卡"))
            effects = list(p0.pending_choice.meta.get("effects", []))
            target_card = p0.pending_choice.cards[0] if p0.pending_choice.cards else None
            self.lbl_effect_title.setText(
                f"阶段 B/2 ·【{change_title}】已选目标 "
                f"{_format_card_text(target_card) if target_card else '-'}："
                f"请从以下 {len(effects)} 项效果中选 1 项（或放弃本次变化）："
            )
            _clear_layout(self.effect_target_holder)
            if target_card is not None:
                self.effect_target_holder.addWidget(
                    _make_poker_card_widget(
                        target_card, compact=False, asset_loader=self.asset_loader
                    )
                )
            self.effect_target_holder.addStretch(1)
            for idx, btn in enumerate(self._effect_buttons):
                if idx < len(effects):
                    eff = effects[idx]
                    label = (
                        str(eff[2])
                        if isinstance(eff, (list, tuple)) and len(eff) >= 3
                        else str(eff)
                    )
                    btn.setVisible(True)
                    btn.setText(f"{label}\n(CHANGE_EFFECT_PICK {idx})")
                    btn.setEnabled(Action(ActionType.CHANGE_EFFECT_PICK, idx) in legal_set)
                else:
                    btn.setVisible(False)
            self.btn_effect_skip.setEnabled(
                Action(ActionType.CHANGE_EFFECT_SKIP) in legal_set
            )
            return

        if p0.pending_choice is not None and p0.pending_choice.kind == "SHOP_CHOOSE_SUIT":
            self.shop_stack.setCurrentIndex(4)
            bid = str(p0.pending_choice.meta.get("blessing_id", ""))
            bname = str(
                p0.pending_choice.meta.get("blessing_name")
                or self.db.by_id.get(bid, {}).get("name", bid)
            )
            binfo = self.db.by_id.get(bid, {})
            desc = str(binfo.get("description", ""))
            counts = Counter(
                c.suit.value
                for c in p0.deck_cards
                if c.suit != Suit.WILD and c.enchantment != "wild"
            )
            # HeuristicBot 推荐花色
            try:
                rec_act = HeuristicBot(self.db, self.env)._decide_choose_suit(
                    obs,
                    self.env.to_game_state(0),
                    [Action(ActionType.CHOOSE_SUIT, i) for i in range(4)],
                )
                rec_idx = int(rec_act.arg) if rec_act.arg is not None else 0
            except Exception:
                rec_idx = 0
            rec_suit = CHOOSE_SUIT_ORDER[rec_idx]
            rec_badge = _suit_badge_from_value(rec_suit.value)
            self.lbl_suit_title.setText(
                f"【{bname}】需要绑定主花色：请点击下方 4 种花色之一 (SHOP_CHOOSE_SUIT)"
            )
            self.lbl_suit_hint.setText(
                f"{desc}\n"
                f"💡 HeuristicBot 推荐花色：{rec_badge}（牌库 {counts.get(rec_suit.value, 0)} 张）"
            )
            for idx, btn in enumerate(self.suit_choice_buttons):
                suit = CHOOSE_SUIT_ORDER[idx]
                btn.setText(
                    f"{suit.symbol} {suit.cn_name} (牌库 {counts.get(suit.value, 0)} 张)\n"
                    f"(CHOOSE_SUIT {idx})"
                )
                btn.setEnabled(Action(ActionType.CHOOSE_SUIT, idx) in legal_set)
            return

        # Normal shop shelf: R1=3 slots, R2+=5 slots
        self.shop_stack.setCurrentIndex(0)
        plan = evaluate_shop_plan(self.env.to_game_state(0), self.db)
        rec_by_slot: Dict[int, ShopRecommendation] = {r.slot_index: r for r in plan.recommendations}
        shelf_rule_txt = (
            "R1 固定3槽纯常规祝福"
            if self.env.state.round_num == 1
            else f"R2+ 固定5槽（常规槽 {reg_cnt}/{self.env.config.regular_blessing_slots}）"
        )

        self.lbl_shop_headline.setText(
            f"🧭 流派诊断：{plan.diagnosis.primary_route.label} | 当前货架：{shelf_rule_txt}\n"
            f"{plan.headline}\n"
            f"💡 刷新建议：{plan.refresh_advice}"
        )

        slot_count = len(p0.shop_items)
        for idx, scard in enumerate(self.shop_slot_cards):
            if idx >= slot_count:
                scard.hide()
                continue
            scard.show()
            it = p0.shop_items[idx]
            buy_act = Action(ActionType.BUY_SLOT, idx)
            lock_act = Action(ActionType.TOGGLE_LOCK, idx)
            scard.btn_buy.setEnabled(buy_act in legal_set)
            scard.btn_lock.setEnabled(lock_act in legal_set)

            if it is None:
                scard.lbl_cat.setText("已售空")
                scard.lbl_cat.setStyleSheet(
                    "background-color: #1E293B; color: #64748B; border-radius: 4px; padding: 2px 6px; font-size: 11px; border: none;"
                )
                scard.set_art_pixmap(None)
                scard.lbl_discount.hide()
                scard.lbl_lock.hide()
                scard.lbl_title.setText("已购买 / 空槽位")
                scard.lbl_price.setText("-")
                scard.lbl_desc.setText("该槽位商品本轮已购买。")
                scard.lbl_adv_badge.setText("-")
                scard.lbl_adv_badge.setStyleSheet(
                    "background-color: #1E293B; color: #64748B; border-radius: 4px; padding: 1px 6px; font-size: 11px; border: none;"
                )
                scard.lbl_adv_score.setText("")
                scard.lbl_adv_reason.setText("")
                scard.btn_lock.setText("锁定")
                continue

            matched = self.env._match_shop_blessing(it)
            art_pm: Optional[QPixmap] = None
            if matched is not None:
                occ = bool(matched.get("occupies_slot", True))
                cat_txt = "常规祝福" if occ else "额外祝福"
                cat_bg, cat_fg = ("#1E3A5F", "#93C5FD") if occ else ("#4C1D95", "#E9D5FF")
                art_pm = self.asset_loader.get_shop_art_pixmap(
                    "blessings", str(matched.get("id", "")), 144, 68
                )
            elif self.env._is_change_card(it.title):
                cat_txt, cat_bg, cat_fg = "变化卡", "#701A75", "#F5D0FE"
                art_pm = self.asset_loader.get_shop_art_pixmap(
                    "changes", safe_asset_slug(it.title), 144, 68
                )
            else:
                cat_txt, cat_bg, cat_fg = "牌包", "#065F46", "#A7F3D0"
                art_pm = self.asset_loader.get_shop_art_pixmap(
                    "packs", safe_asset_slug(it.title), 144, 68
                )
            scard.set_art_pixmap(art_pm)

            scard.lbl_cat.setText(cat_txt)
            scard.lbl_cat.setStyleSheet(
                f"background-color: {cat_bg}; color: {cat_fg}; border-radius: 4px; "
                "padding: 2px 6px; font-size: 11px; font-weight: bold; border: none;"
            )
            if it.discount_pct > 0:
                scard.lbl_discount.setText(f"-{it.discount_pct}%")
                scard.lbl_discount.show()
            else:
                scard.lbl_discount.hide()
            scard.lbl_lock.setVisible(bool(it.is_locked))
            scard.btn_lock.setText("解锁" if it.is_locked else "锁定")
            scard.lbl_title.setText(it.title)
            scard.lbl_price.setText(f"💰 {it.price if it.price is not None else 0}")
            scard.lbl_desc.setText(it.description)

            rec = rec_by_slot.get(idx)
            if rec is not None:
                abg, afg = _SHOP_ACTION_COLORS.get(rec.action, ("#334155", "#F8FAFC"))
                scard.lbl_adv_badge.setText(rec.action)
                scard.lbl_adv_badge.setStyleSheet(
                    f"background-color: {abg}; color: {afg}; border-radius: 4px; "
                    "padding: 2px 7px; font-size: 11px; font-weight: bold; border: none;"
                )
                scard.lbl_adv_score.setText(f"{rec.score:.1f}/10")
                scard.lbl_adv_reason.setText(rec.reason)
            else:
                scard.lbl_adv_badge.setText("评估中")
                scard.lbl_adv_score.setText("")
                scard.lbl_adv_reason.setText("")

        ref_cost = obs.shop_refresh_cost
        self.btn_shop_refresh.setText(f"刷新商店 (💰 {ref_cost})")
        self.btn_shop_refresh.setEnabled(Action(ActionType.REFRESH) in legal_set)
        self.btn_shop_finish.setEnabled(Action(ActionType.FINISH_SHOP) in legal_set)

    def _refresh_done_view(self) -> None:
        ranked = self._ranked_players()
        rewards_tbl = self.env.config.terminal_rank_rewards
        winner = ranked[0] if ranked else None
        if winner is not None:
            wname = f"P{winner.seat}(你)" if winner.seat == 0 else f"P{winner.seat}"
            self.lbl_done_banner.setText(f"🏆 对局结束 · 冠军：{wname}（共 {self.env.state.round_num} 轮）")

        self.done_table.setRowCount(len(ranked))
        for row_idx, pl in enumerate(ranked):
            seat_txt = f"P{pl.seat} (你)" if pl.seat == 0 else f"P{pl.seat}"
            hp_txt = f"{pl.hp_carrot}/{pl.hp_max} (存活)" if pl.alive else f"0/{pl.hp_max} (R{pl.eliminated_round}淘汰)"
            b_names = "、".join(
                self.db.by_id.get(bid, {}).get("name", bid) for bid in pl.blessing_ids
            ) or "无"
            rew = rewards_tbl[row_idx] if row_idx < len(rewards_tbl) else 0.0

            cells = [
                f"第 {row_idx + 1} 名",
                seat_txt,
                hp_txt,
                f"💰 {pl.gold}",
                b_names,
                f"{rew:+.2f}",
            ]
            for col_idx, txt in enumerate(cells):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter if col_idx != 4 else Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                self.done_table.setItem(row_idx, col_idx, item)


def _parse_cli_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="《巫术乱斗》PyQt6 单机桌面客户端 / 规则实测交互台")
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="启动纯净单机游玩模式（默认全51祝福、宗师/大师AI、收起调试栏）",
    )
    parser.add_argument(
        "--difficulty",
        choices=["random", "heuristic", "ismcts", "rl_ismcts"],
        default=None,
        help="指定初始 AI 难度",
    )
    parser.add_argument(
        "--pool",
        choices=["m1", "m2", "full51"],
        default=None,
        help="指定初始祝福池",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_cli_args(argv)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei UI", 10))
    win = SimPlaygroundWindow(
        standalone_mode=bool(args.standalone),
        initial_difficulty=args.difficulty,
        initial_pool=args.pool,
    )
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
