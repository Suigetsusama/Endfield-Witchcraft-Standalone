from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional


class Suit(str, Enum):
    SPADES = "spades"
    DIAMONDS = "diamonds"
    CLUBS = "clubs"
    HEARTS = "hearts"
    WILD = "wild"  # 多彩附术牌：视为任意花色

    @property
    def symbol(self) -> str:
        return {
            Suit.SPADES: "♠",
            Suit.DIAMONDS: "♦",
            Suit.CLUBS: "♣",
            Suit.HEARTS: "♥",
            Suit.WILD: "★",
        }[self]

    @property
    def cn_name(self) -> str:
        return {
            Suit.SPADES: "黑桃",
            Suit.DIAMONDS: "方块",
            Suit.CLUBS: "梅花",
            Suit.HEARTS: "红桃",
            Suit.WILD: "多彩",
        }[self]


VALID_RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
PORTRAIT_RANKS = frozenset({"J", "Q", "K"})
NUMBER_RANKS_2_TO_10 = frozenset({"2", "3", "4", "5", "6", "7", "8", "9", "10"})


def rank_base_value(rank: str) -> int:
    r = rank.upper()
    if r == "A":
        return 11
    if r in ("J", "Q", "K", "10"):
        return 10
    return int(r)


@dataclass(frozen=True)
class Card:
    rank: str
    suit: Suit = Suit.SPADES
    enchantment: Optional[str] = None  # e.g., "wild", "gold", "rewind", "kingdom"

    def __post_init__(self) -> None:
        r = self.rank.upper()
        if r == "1":
            r = "A"
        if r not in VALID_RANKS:
            raise ValueError(f"Unsupported card rank: {self.rank}")
        object.__setattr__(self, "rank", r)

    @property
    def is_ace(self) -> bool:
        return self.rank == "A"

    @property
    def is_portrait(self) -> bool:
        return self.rank in PORTRAIT_RANKS

    @property
    def base_value(self) -> int:
        return rank_base_value(self.rank)

    def short_str(self) -> str:
        tag = f"({self.enchantment})" if self.enchantment else ""
        return f"{self.suit.symbol}{self.rank}{tag}"


@dataclass
class OpponentState:
    seat: str  # "top" | "left" | "right"
    name: str = ""
    visible_score: Optional[int] = None
    extra_points: int = 0
    point_limit: int = 21
    decision_done: bool = False
    is_busted: bool = False

    @property
    def settled_visible_score(self) -> Optional[int]:
        if self.visible_score is None or self.is_busted:
            return None
        return self.visible_score + max(0, self.extra_points)


@dataclass
class OpponentScout:
    """独立存储侦察到的对手情报，与己方 GameState 字段完全隔离，绝不污染己方构筑。"""
    name: str
    hp_carrot: Optional[int] = None
    hp_max: Optional[int] = None
    gold: Optional[int] = None
    point_limit: Optional[int] = None
    extra_points: Optional[int] = None
    blessing_ids: List[str] = field(default_factory=list)
    blessing_names: List[str] = field(default_factory=list)
    deck_total: int = 0
    suit_counts: Dict[str, int] = field(default_factory=dict)  # e.g. {"黑桃": 5, "方块": 2}
    deck_cards: List[Card] = field(default_factory=list)
    last_tab: str = ""  # "blessings" | "deck" | "hand"
    _pending_blessing_sig: Optional[Tuple[str, ...]] = field(default=None, repr=False, compare=False)


@dataclass
class ShopItem:
    slot_index: int
    title: str
    description: str
    price: Optional[int] = None
    discount_pct: int = 0
    is_locked: bool = False


@dataclass
class GameState:
    round_num: int = 1
    turn_num: int = 1
    failure_penalty: int = 1

    # Player resources
    hp_carrot: int = 10
    hp_max: int = 10
    gold: int = 0

    # Round scoring
    point_limit: int = 21
    extra_points: int = 0  # 结算额外点数（不导致爆牌）
    current_score_ocr: Optional[int] = None
    builtin_bust_rate_ocr: Optional[float] = None

    # Cards
    hand: List[Card] = field(default_factory=list)
    hand_suits_known: bool = True  # True=来自信息面板牌库或精确手牌，False=仅从牌桌底部扫到点数（不污染花色判断）
    remaining_deck: List[Card] = field(default_factory=list)
    discarded: List[Card] = field(default_factory=list)
    deck_count_ocr: Optional[int] = None  # 商店左下角实时读出的牌库张数
    deck_read_incomplete: bool = False  # True=最近一次 TAB 牌库读不全（防误导概率提示）
    next_card_enchantment: Optional[str] = None  # 牌堆顶预览的下一张咒符: None | "rewind" | "gold" | "wild" | "kingdom"

    # Blessings (IDs from data/blessings.json, plus raw OCR names for unknown ones)
    blessing_ids: List[str] = field(default_factory=list)
    blessing_names: List[str] = field(default_factory=list)
    blessing_count_ocr: Optional[int] = None  # 商店左下角实时读出的已占常规祝福槽数
    blessing_count_max: int = 4
    manual_archetype: Optional[str] = None  # None = 自动识别；否则为手动指定的流派 ID（如 "flush"）

    # Opponents
    opponents: Dict[str, OpponentState] = field(default_factory=dict)
    scouted_opponents: Dict[str, OpponentScout] = field(default_factory=dict)

    # Shop
    shop_items: List[ShopItem] = field(default_factory=list)
    shop_refresh_cost: Optional[int] = None  # 商店右上刷新按钮实时费用（0=免费刷新）
    revive_used_this_round: bool = False  # 本轮「复生」是否已触发过（每轮限1次）

    def effective_hand_points(self) -> int:
        if self.hand:
            return calc_hand_value_with_blessings(self.hand, self.point_limit, self.blessing_ids)
        return self.current_score_ocr or 0


def calc_hand_value(cards: List[Card], limit: int) -> int:
    """计算当前手牌点数，A 自动按 11 或 1 向下调整以避免爆牌。"""
    total = 0
    aces = 0
    for c in cards:
        if c.is_ace:
            aces += 1
            total += 11
        else:
            total += c.base_value
    while total > limit and aces > 0:
        total -= 10
        aces -= 1
    return total


def calc_hand_value_with_blessings(
    cards: List[Card],
    limit: int,
    blessing_ids: Iterable[str] = (),
) -> int:
    """计算含手牌点数修正祝福（如「歌莉娅」2~10 数字牌 +10 计入爆牌）的当前点数，保留软 A 自动降 1 防爆。"""
    has_goliath = "goliath" in set(blessing_ids)
    total = 0
    aces = 0
    for c in cards:
        if c.is_ace:
            aces += 1
            total += 11
        else:
            total += c.base_value
            if has_goliath and c.rank in NUMBER_RANKS_2_TO_10:
                total += 10
    while total > limit and aces > 0:
        total -= 10
        aces -= 1
    return total


def is_hand_flush(cards: List[Card]) -> bool:
    """判断手牌是否全部同花色（至少 1 张牌，WILD 视为任意花色）。"""
    if not cards:
        return False
    concrete_suits = {c.suit for c in cards if c.suit != Suit.WILD and c.enchantment != "wild"}
    return len(concrete_suits) <= 1


def is_hand_portrait_only(cards: List[Card]) -> bool:
    if not cards:
        return False
    return all(c.is_portrait for c in cards)
