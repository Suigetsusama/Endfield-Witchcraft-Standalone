from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from core.models import Card, ShopItem, calc_hand_value


class ActionType(str, Enum):
    DRAW = "DRAW"
    STAND = "STAND"
    REWIND_KEEP = "REWIND_KEEP"
    REWIND_DISCARD = "REWIND_DISCARD"
    ENLIST_PICK = "ENLIST_PICK"
    BUY_SLOT = "BUY_SLOT"
    TOGGLE_LOCK = "TOGGLE_LOCK"
    REFRESH = "REFRESH"
    FINISH_SHOP = "FINISH_SHOP"
    PACK_PICK = "PACK_PICK"
    PACK_SKIP = "PACK_SKIP"
    SELECT_CARD = "SELECT_CARD"
    SELECT_CARD_SKIP = "SELECT_CARD_SKIP"
    CHANGE_EFFECT_PICK = "CHANGE_EFFECT_PICK"
    CHANGE_EFFECT_SKIP = "CHANGE_EFFECT_SKIP"
    CHOOSE_SUIT = "CHOOSE_SUIT"  # arg: 0..3 -> 0=spades, 1=hearts, 2=diamonds, 3=clubs


@dataclass(frozen=True)
class Action:
    kind: ActionType
    arg: Optional[int] = None


@dataclass
class PendingChoice:
    kind: str  # "TABLE_REWIND" | "TABLE_ENLIST" | "SHOP_PACK" | "SHOP_TARGET" | "SHOP_CHANGE_EFFECT" | "SHOP_CHOOSE_SUIT"
    cards: List[Card] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PlayerSimState:
    seat: int
    name: str
    alive: bool = True
    eliminated_round: Optional[int] = None

    # Cross-round persistent
    hp_carrot: int = 10
    hp_max: int = 10
    gold: int = 3
    base_point_limit: int = 21
    perm_extra_points: int = 0
    deck_cards: List[Card] = field(default_factory=list)
    blessing_ids: List[str] = field(default_factory=list)
    blessing_params: Dict[str, Any] = field(default_factory=dict)

    # Table transient
    hand: List[Card] = field(default_factory=list)
    remaining_deck: List[Card] = field(default_factory=list)
    discarded: List[Card] = field(default_factory=list)
    round_limit: int = 21
    round_extra_points: int = 0
    round_score_bonus: int = 0
    score_override: Optional[int] = None
    score_override_hand_len: int = 0
    decision_done: bool = False
    is_busted: bool = False
    once_per_round_used: Set[str] = field(default_factory=set)
    kings_triggers_this_round: int = 0
    round_settled_score: int = 0
    revive_triggered_this_round: bool = False

    # Shop transient
    shop_items: List[Optional[ShopItem]] = field(default_factory=lambda: [None, None, None])
    shop_locked: List[bool] = field(default_factory=lambda: [False, False, False])
    shop_refresh_count: int = 0
    shop_actions_taken: int = 0
    shop_done: bool = False
    bought_regular_blessing_this_round: bool = False
    pending_choice: Optional[PendingChoice] = None
    shop_time_remaining: float = 90.0

    # M2-E 祝福运行态（均带默认值，向后兼容）
    temp_cards_this_round: List[Card] = field(default_factory=list)
    last_drawn_suit: Optional[Suit] = None
    last_drawn_was_portrait: bool = False
    cannot_gain_gold: bool = False

    def current_raw_score(self) -> int:
        if self.score_override is not None:
            tail = self.hand[self.score_override_hand_len :]
            total = self.score_override + self.round_score_bonus
            aces = 0
            for c in tail:
                if c.is_ace:
                    aces += 1
                    total += 11
                else:
                    total += c.base_value
            while total > self.round_limit and aces > 0:
                total -= 10
                aces -= 1
            return total
        eff_limit = self.round_limit - self.round_score_bonus
        return calc_hand_value(self.hand, eff_limit) + self.round_score_bonus


@dataclass
class MatchSimState:
    seed: int
    round_num: int = 1
    turn_num: int = 1
    phase: str = "TABLE"  # "TABLE" | "SHOP" | "DONE"
    active_seat: Optional[int] = 0
    start_player_seat: int = 0
    turn_visible_snapshot: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    players: List[PlayerSimState] = field(default_factory=list)
    elimination_order: List[int] = field(default_factory=list)
    winner_seats: List[int] = field(default_factory=list)
    done: bool = False
    last_round_summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PublicOpponentView:
    seat: int
    name: str
    alive: bool
    hp_carrot: int
    hp_max: int
    gold: int
    point_limit: int
    extra_points: int
    visible_score: Optional[int]
    decision_done: bool
    is_busted: bool
    blessing_ids: List[str] = field(default_factory=list)
    deck_total: int = 0
    suit_counts: Dict[str, int] = field(default_factory=dict)
    hand_count: int = 0
    deck_known: bool = True
    top_enchant_known: bool = True
    hand: List[Card] = field(default_factory=list)
    remaining_deck: List[Card] = field(default_factory=list)
    discarded: List[Card] = field(default_factory=list)
    next_card_enchantment: Optional[str] = None
    blessing_params: Dict[str, Any] = field(default_factory=dict)
    round_score_bonus: int = 0
    once_per_round_used: List[str] = field(default_factory=list)


@dataclass
class PlayerObservation:
    seat: int
    name: str
    round_num: int
    turn_num: int
    phase: str
    failure_penalty: int
    alive: bool
    hp_carrot: int
    hp_max: int
    gold: int
    base_point_limit: int
    perm_extra_points: int
    round_limit: int
    round_extra_points: int
    current_score: int
    is_busted: bool
    decision_done: bool
    hand: List[Card] = field(default_factory=list)
    deck_cards: List[Card] = field(default_factory=list)
    remaining_deck: List[Card] = field(default_factory=list)
    discarded: List[Card] = field(default_factory=list)
    next_card_enchantment: Optional[str] = None
    blessing_ids: List[str] = field(default_factory=list)
    blessing_params: Dict[str, Any] = field(default_factory=dict)
    shop_items: List[Optional[ShopItem]] = field(default_factory=lambda: [None, None, None])
    shop_locked: List[bool] = field(default_factory=lambda: [False, False, False])
    shop_refresh_count: int = 0
    shop_refresh_cost: int = 0
    shop_done: bool = False
    bought_regular_blessing_this_round: bool = False
    pending_choice: Optional[PendingChoice] = None
    opponents: List[PublicOpponentView] = field(default_factory=list)
    obs_mode: str = "public"
    oracle_state: Optional[MatchSimState] = None
    round_score_bonus: int = 0
    shop_time_remaining: float = 90.0
    revive_used_this_round: bool = False
    once_per_round_used: List[str] = field(default_factory=list)
    start_player_seat: int = 0
