from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from core.models import VALID_RANKS, Card, Suit
from core.shop_advisor import BlessingDB
from sim.blessings_engine import (
    ALL_ENCHANTMENTS,
    CHOOSE_SUIT_ORDER,
    FULL_IMPLEMENTED_BLESSINGS,
    LEGACY_51_BLESSINGS,
)
from sim.config import SimRulesConfig
from sim.state import Action, ActionType, PlayerObservation, PublicOpponentView

# ---------------------------------------------------------------------------
# 固定、确定性、零人工偏置的客观特征索引表
# ---------------------------------------------------------------------------

LEGACY_51_BLESSING_ID_LIST: Tuple[str, ...] = tuple(sorted(LEGACY_51_BLESSINGS))
BLESSING_ID_LIST: Tuple[str, ...] = tuple(sorted(FULL_IMPLEMENTED_BLESSINGS))
BLESSING_ID_TO_IDX: Dict[str, int] = {bid: i for i, bid in enumerate(BLESSING_ID_LIST)}
NUM_BLESSINGS: int = len(BLESSING_ID_LIST)

RANK_LIST: Tuple[str, ...] = tuple(VALID_RANKS)
RANK_TO_IDX: Dict[str, int] = {r: i for i, r in enumerate(RANK_LIST)}
NUM_RANKS: int = len(RANK_LIST)  # 13

SUIT_LIST: Tuple[Suit, ...] = tuple(CHOOSE_SUIT_ORDER)  # spades, hearts, diamonds, clubs
SUIT_VALUE_TO_IDX: Dict[str, int] = {s.value: i for i, s in enumerate(SUIT_LIST)}
NUM_SUITS: int = len(SUIT_LIST)  # 4

ENCHANT_LIST: Tuple[str, ...] = tuple(ALL_ENCHANTMENTS)  # gold, kingdom, wild, rewind
ENCHANT_TO_IDX: Dict[str, int] = {e: i for i, e in enumerate(ENCHANT_LIST)}
NUM_ENCHANTS: int = len(ENCHANT_LIST)  # 4

TOP_ENCHANT_LIST: Tuple[Optional[str], ...] = (None,) + ENCHANT_LIST  # 5-hot
TOP_ENCHANT_TO_IDX: Dict[Optional[str], int] = {
    e: i for i, e in enumerate(TOP_ENCHANT_LIST)
}
NUM_TOP_ENCHANTS: int = len(TOP_ENCHANT_LIST)  # 5

PHASE_LIST: Tuple[str, ...] = ("TABLE", "SHOP")
PHASE_TO_IDX: Dict[str, int] = {p: i for i, p in enumerate(PHASE_LIST)}
NUM_PHASES: int = len(PHASE_LIST)  # 2

PENDING_CHOICE_LIST: Tuple[Optional[str], ...] = (
    None,
    "TABLE_REWIND",
    "TABLE_ENLIST",
    "SHOP_PACK",
    "SHOP_TARGET",
    "SHOP_CHANGE_EFFECT",
    "SHOP_CHOOSE_SUIT",
)
PENDING_CHOICE_TO_IDX: Dict[Optional[str], int] = {
    k: i for i, k in enumerate(PENDING_CHOICE_LIST)
}
NUM_PENDING_CHOICES: int = len(PENDING_CHOICE_LIST)  # 7

ACTION_TYPE_LIST: Tuple[ActionType, ...] = tuple(ActionType)
ACTION_TYPE_TO_IDX: Dict[ActionType, int] = {
    a: i for i, a in enumerate(ACTION_TYPE_LIST)
}
NUM_ACTION_TYPES: int = len(ACTION_TYPE_LIST)  # 16

_DEFAULT_CFG = SimRulesConfig()
PACK_TYPE_LIST: Tuple[str, ...] = tuple(_DEFAULT_CFG.pack_types)  # 7
CHANGE_TYPE_LIST: Tuple[str, ...] = tuple(_DEFAULT_CFG.change_card_types)  # 3
CHANGE_EFFECT_KIND_LIST: Tuple[str, ...] = ("rank", "suit", "enchant", "delete")
CHANGE_EFFECT_KIND_TO_IDX: Dict[str, int] = {
    k: i for i, k in enumerate(CHANGE_EFFECT_KIND_LIST)
}

# ---------------------------------------------------------------------------
# 状态与动作向量定长维度布局
# ---------------------------------------------------------------------------

GLOBAL_SCALAR_DIM: int = 20
DECK_STATS_DIM: int = (
    NUM_RANKS + NUM_SUITS + NUM_ENCHANTS + NUM_TOP_ENCHANTS + NUM_RANKS + NUM_SUITS
)  # 13+4+4+5+13+4 = 43

MAX_OPPONENTS: int = 3
OPPONENT_FEAT_DIM: int = 13 + NUM_TOP_ENCHANTS  # 18
BOUND_SUIT_DIM: int = NUM_SUITS  # 4
SHOP_CONTEXT_DIM: int = 4

# 全流派客观补全尾维（零人工偏置，向后零损失兼容 177/181/189 旧权重）：
ONCE_USED_KEYS: Tuple[str, ...] = ("revive_buff", "tyrant", "elegy_of_7", "fate_knot")
NUM_ONCE_USED: int = len(ONCE_USED_KEYS)  # 4
REMAINING_DECK_DIM: int = NUM_RANKS + NUM_SUITS + NUM_ENCHANTS  # 21
TOP_BACK_COND_DIM: int = NUM_RANKS + NUM_SUITS  # 17
HAND_EXTRA_DIM: int = NUM_ENCHANTS + 3  # 7 (手牌附术4 + 软A按11计数 + round_score_bonus + 距20轮剩余比)
OPP_BLESSINGS_DIM: int = NUM_BLESSINGS  # 55 (存活对手祝福客观分布)

STATE_DIM: int = (
    GLOBAL_SCALAR_DIM
    + NUM_PHASES
    + NUM_PENDING_CHOICES
    + NUM_BLESSINGS
    + DECK_STATS_DIM
    + MAX_OPPONENTS * OPPONENT_FEAT_DIM
    + BOUND_SUIT_DIM
    + SHOP_CONTEXT_DIM
    + REMAINING_DECK_DIM
    + TOP_BACK_COND_DIM
    + HAND_EXTRA_DIM
    + NUM_ONCE_USED
    + OPP_BLESSINGS_DIM
    + NUM_ONCE_USED
)  # 189 + 21 + 17 + 7 + 4 + 55 + 4 = 297

SHOP_ITEM_SCALAR_DIM: int = 8
SHOP_BLOCK_DIM: int = (
    SHOP_ITEM_SCALAR_DIM
    + NUM_BLESSINGS
    + len(PACK_TYPE_LIST)
    + len(CHANGE_TYPE_LIST)
)  # 8 + 51 + 7 + 3 = 69

CARD_BLOCK_DIM: int = NUM_RANKS + NUM_SUITS + NUM_ENCHANTS  # 21
CHANGE_EFFECT_BLOCK_DIM: int = (
    len(CHANGE_EFFECT_KIND_LIST) + NUM_RANKS + NUM_SUITS + NUM_ENCHANTS
)  # 4 + 13 + 4 + 4 = 25
CHOOSE_SUIT_BLOCK_DIM: int = NUM_SUITS + 1  # 5

ACTION_DIM: int = (
    NUM_ACTION_TYPES
    + SHOP_BLOCK_DIM
    + CARD_BLOCK_DIM
    + CHANGE_EFFECT_BLOCK_DIM
    + CHOOSE_SUIT_BLOCK_DIM
)  # 16 + 69 + 21 + 25 + 5 = 136

# 模块级偏移常量（方便单测精确检查掩码位）
_STATE_OFF_GLOBAL = 0
_STATE_OFF_PHASE = _STATE_OFF_GLOBAL + GLOBAL_SCALAR_DIM
_STATE_OFF_PENDING = _STATE_OFF_PHASE + NUM_PHASES
_STATE_OFF_BLESSINGS = _STATE_OFF_PENDING + NUM_PENDING_CHOICES
_STATE_OFF_DECK_STATS = _STATE_OFF_BLESSINGS + NUM_BLESSINGS
_STATE_OFF_OPPONENTS = _STATE_OFF_DECK_STATS + DECK_STATS_DIM
_STATE_OFF_BOUND_SUITS = _STATE_OFF_OPPONENTS + MAX_OPPONENTS * OPPONENT_FEAT_DIM
_STATE_OFF_SHOP_CTX = _STATE_OFF_BOUND_SUITS + BOUND_SUIT_DIM
_STATE_OFF_REM_DECK = _STATE_OFF_SHOP_CTX + SHOP_CONTEXT_DIM
_STATE_OFF_TOP_COND = _STATE_OFF_REM_DECK + REMAINING_DECK_DIM
_STATE_OFF_HAND_EXTRA = _STATE_OFF_TOP_COND + TOP_BACK_COND_DIM
_STATE_OFF_SELF_ONCE_USED = _STATE_OFF_HAND_EXTRA + HAND_EXTRA_DIM
_STATE_OFF_OPP_BLESSINGS = _STATE_OFF_SELF_ONCE_USED + NUM_ONCE_USED
_STATE_OFF_OPP_ONCE_USED = _STATE_OFF_OPP_BLESSINGS + OPP_BLESSINGS_DIM

_OPP_OFF_DECK_KNOWN = 11
_OPP_OFF_TOP_ENCHANT_KNOWN = 12
_OPP_OFF_TOP_ENCHANT_HOT = 13

_ACT_OFF_TYPE = 0
_ACT_OFF_SHOP = _ACT_OFF_TYPE + NUM_ACTION_TYPES
_ACT_OFF_CARD = _ACT_OFF_SHOP + SHOP_BLOCK_DIM
_ACT_OFF_CHANGE_EFF = _ACT_OFF_CARD + CARD_BLOCK_DIM
_ACT_OFF_CHOOSE_SUIT = _ACT_OFF_CHANGE_EFF + CHANGE_EFFECT_BLOCK_DIM

# Shop item title -> (kind, index_or_id) lightweight cache
_SHOP_TITLE_CACHE: Dict[Tuple[str, str], Tuple[str, int]] = {}


def _fill_suit_hot(dst: np.ndarray, offset: int, suit: Suit, weight: float = 1.0) -> None:
    if suit == Suit.WILD:
        quarter = 0.25 * weight
        dst[offset : offset + NUM_SUITS] += quarter
        return
    idx = SUIT_VALUE_TO_IDX.get(suit.value)
    if idx is not None:
        dst[offset + idx] += weight


def _fill_card_one_hot(dst: np.ndarray, offset: int, card: Card) -> None:
    ridx = RANK_TO_IDX.get(card.rank)
    if ridx is not None:
        dst[offset + ridx] = 1.0
    _fill_suit_hot(dst, offset + NUM_RANKS, card.suit, weight=1.0)
    if card.enchantment:
        eidx = ENCHANT_TO_IDX.get(card.enchantment)
        if eidx is not None:
            dst[offset + NUM_RANKS + NUM_SUITS + eidx] = 1.0


def _fill_deck_hist(
    dst: np.ndarray,
    offset: int,
    cards: Sequence[Card],
    *,
    include_enchant: bool,
) -> None:
    n = len(cards)
    if n <= 0:
        return
    inv = 1.0 / float(n)
    suit_off = offset + NUM_RANKS
    ench_off = suit_off + NUM_SUITS
    for c in cards:
        ridx = RANK_TO_IDX.get(c.rank)
        if ridx is not None:
            dst[offset + ridx] += inv
        _fill_suit_hot(dst, suit_off, c.suit, weight=inv)
        if include_enchant and c.enchantment:
            eidx = ENCHANT_TO_IDX.get(c.enchantment)
            if eidx is not None:
                dst[ench_off + eidx] += inv


def _deck_suit_ratio(cards: Sequence[Card], suit_idx: int) -> float:
    n = len(cards)
    if n <= 0 or suit_idx < 0 or suit_idx >= NUM_SUITS:
        return 0.0
    target_val = SUIT_LIST[suit_idx].value
    total = 0.0
    for c in cards:
        if c.suit == Suit.WILD:
            total += 0.25
        elif c.suit.value == target_val:
            total += 1.0
    return total / float(n)


def _match_shop_kind(title: str, description: str, db: BlessingDB) -> Tuple[str, int]:
    """将商店物品标题客观归类到 (blessing/extra_blessing/pack/change/unknown, idx)。"""
    key = (title, description)
    cached = _SHOP_TITLE_CACHE.get(key)
    if cached is not None:
        if cached[0] in ("blessing", "extra_blessing"):
            bid = BLESSING_ID_LIST[cached[1]] if 0 <= cached[1] < NUM_BLESSINGS else ""
            if bid in db.by_id:
                return cached
        else:
            return cached

    # 1. 牌包（7 种）
    for i, pname in enumerate(PACK_TYPE_LIST):
        if pname == title or pname in title:
            res = ("pack", i)
            _SHOP_TITLE_CACHE[key] = res
            return res
    if "牌包" in title:
        if "方块" in title or "方片" in title:
            res = ("pack", PACK_TYPE_LIST.index("方块牌包"))
            _SHOP_TITLE_CACHE[key] = res
            return res

    # 2. 变化卡（3 种）
    for i, cname in enumerate(CHANGE_TYPE_LIST):
        if cname == title or cname in title:
            res = ("change", i)
            _SHOP_TITLE_CACHE[key] = res
            return res

    # 3. 祝福（51 条）
    b = db.match_name(title) or db.match_by_description(f"{title} {description}")
    if b is not None:
        bid = b.get("id", "")
        bidx = BLESSING_ID_TO_IDX.get(bid, -1)
        if bidx >= 0:
            occupies = bool(b.get("occupies_slot", True))
            res = ("blessing" if occupies else "extra_blessing", bidx)
            _SHOP_TITLE_CACHE[key] = res
            return res

    return ("unknown", -1)


def _count_reg_slots_used(obs: PlayerObservation, db: Optional[BlessingDB]) -> int:
    if db is None:
        return len(obs.blessing_ids)
    return sum(
        1
        for bid in obs.blessing_ids
        if db.by_id.get(bid, {}).get("occupies_slot", True)
    )


def _encode_opponent(dst: np.ndarray, offset: int, opp: PublicOpponentView) -> None:
    dst[offset + 0] = 1.0 if opp.alive else 0.0
    dst[offset + 1] = float(opp.hp_carrot) / 10.0
    dst[offset + 2] = float(opp.gold) / 20.0
    dst[offset + 3] = float(opp.point_limit) / 40.0
    dst[offset + 4] = float(opp.extra_points) / 20.0
    dst[offset + 5] = float(opp.visible_score or 0) / 40.0
    dst[offset + 6] = 1.0 if opp.decision_done else 0.0
    dst[offset + 7] = 1.0 if opp.is_busted else 0.0
    dst[offset + 8] = float(opp.deck_total) / 25.0
    dst[offset + 9] = float(opp.hand_count) / 15.0
    dst[offset + 10] = float(len(opp.blessing_ids)) / 6.0

    deck_known = bool(opp.deck_known)
    top_known = bool(opp.top_enchant_known)
    dst[offset + _OPP_OFF_DECK_KNOWN] = 1.0 if deck_known else 0.0
    dst[offset + _OPP_OFF_TOP_ENCHANT_KNOWN] = 1.0 if top_known else 0.0
    if top_known:
        te_idx = TOP_ENCHANT_TO_IDX.get(opp.next_card_enchantment, 0)
        dst[offset + _OPP_OFF_TOP_ENCHANT_HOT + te_idx] = 1.0


def encode_state(obs: PlayerObservation, db: Optional[BlessingDB] = None) -> np.ndarray:
    """将 PlayerObservation 编码为纯客观、定长 float32 状态向量（长度 STATE_DIM）。"""
    vec = np.zeros(STATE_DIM, dtype=np.float32)

    # 1. 全局与资源标量（20 维）
    reg_used = _count_reg_slots_used(obs, db)
    vec[_STATE_OFF_GLOBAL + 0] = float(obs.round_num) / 10.0
    vec[_STATE_OFF_GLOBAL + 1] = float(obs.turn_num) / 10.0
    vec[_STATE_OFF_GLOBAL + 2] = float(obs.failure_penalty) / 3.0
    vec[_STATE_OFF_GLOBAL + 3] = float(obs.hp_carrot) / 10.0
    vec[_STATE_OFF_GLOBAL + 4] = float(obs.hp_max) / 10.0
    vec[_STATE_OFF_GLOBAL + 5] = float(obs.gold) / 20.0
    vec[_STATE_OFF_GLOBAL + 6] = float(obs.base_point_limit) / 40.0
    vec[_STATE_OFF_GLOBAL + 7] = float(obs.perm_extra_points) / 20.0
    vec[_STATE_OFF_GLOBAL + 8] = float(obs.round_limit) / 40.0
    vec[_STATE_OFF_GLOBAL + 9] = float(obs.round_extra_points) / 20.0
    vec[_STATE_OFF_GLOBAL + 10] = float(obs.current_score) / 40.0
    vec[_STATE_OFF_GLOBAL + 11] = float(obs.round_limit - obs.current_score) / 20.0
    vec[_STATE_OFF_GLOBAL + 12] = 1.0 if obs.is_busted else 0.0
    vec[_STATE_OFF_GLOBAL + 13] = float(obs.shop_time_remaining) / 90.0
    vec[_STATE_OFF_GLOBAL + 14] = float(obs.shop_refresh_cost) / 3.0
    vec[_STATE_OFF_GLOBAL + 15] = 1.0 if obs.bought_regular_blessing_this_round else 0.0
    vec[_STATE_OFF_GLOBAL + 16] = float(reg_used) / 4.0
    vec[_STATE_OFF_GLOBAL + 17] = float(len(obs.hand)) / 15.0
    vec[_STATE_OFF_GLOBAL + 18] = float(len(obs.deck_cards)) / 25.0
    vec[_STATE_OFF_GLOBAL + 19] = float(len(obs.remaining_deck)) / 25.0

    # 2. 阶段与子选择 one-hot（2 + 7 = 9 维）
    pidx = PHASE_TO_IDX.get(obs.phase)
    if pidx is not None:
        vec[_STATE_OFF_PHASE + pidx] = 1.0

    pend_kind: Optional[str] = obs.pending_choice.kind if obs.pending_choice is not None else None
    pk_idx = PENDING_CHOICE_TO_IDX.get(pend_kind, 0)
    vec[_STATE_OFF_PENDING + pk_idx] = 1.0

    # 3. 己方已持祝福 multi-hot（51 维，纯客观 0/1）
    for bid in obs.blessing_ids:
        bidx = BLESSING_ID_TO_IDX.get(bid)
        if bidx is not None:
            vec[_STATE_OFF_BLESSINGS + bidx] = 1.0

    # 4. 己方牌库与手牌客观直方图（13+4+4+5+13+4 = 43 维）
    off = _STATE_OFF_DECK_STATS
    _fill_deck_hist(vec, off, obs.deck_cards, include_enchant=True)
    off += NUM_RANKS + NUM_SUITS + NUM_ENCHANTS

    top_idx = TOP_ENCHANT_TO_IDX.get(obs.next_card_enchantment, 0)
    vec[off + top_idx] = 1.0
    off += NUM_TOP_ENCHANTS

    _fill_deck_hist(vec, off, obs.hand, include_enchant=False)

    # 5. 3 名对手公开摘要（按相对座次确定性排序，显式包含可观测性掩码）
    if obs.opponents:
        ordered_opps = sorted(obs.opponents, key=lambda o: (o.seat - obs.seat) % 4)
        for i, opp in enumerate(ordered_opps[:MAX_OPPONENTS]):
            _encode_opponent(vec, _STATE_OFF_OPPONENTS + i * OPPONENT_FEAT_DIM, opp)

    # 6. 已持有选色祝福的客观绑定花色 multi-hot（4 维）
    for param_key in ("grow_strong_suit", "converge_suit", "morph_suit", "branch_suit"):
        sval = obs.blessing_params.get(param_key)
        if isinstance(sval, str):
            sidx = SUIT_VALUE_TO_IDX.get(sval.lower())
            if sidx is not None:
                vec[_STATE_OFF_BOUND_SUITS + sidx] = 1.0

    # 7. 商店货架客观摘要（4 维，非商店阶段为 0）
    if obs.phase == "SHOP" and obs.shop_items:
        non_empty = 0
        locked_cnt = 0
        aff_blessings = 0
        aff_other = 0
        reg_slots_full = reg_used >= 4
        owned_set = set(obs.blessing_ids)
        for slot_idx, it in enumerate(obs.shop_items):
            if it is None:
                continue
            non_empty += 1
            if bool(it.is_locked) or (
                slot_idx < len(obs.shop_locked) and bool(obs.shop_locked[slot_idx])
            ):
                locked_cnt += 1
            price = int(it.price) if it.price is not None else 0
            if obs.gold >= price:
                if db is not None:
                    kind, kidx = _match_shop_kind(it.title, it.description, db)
                    if kind == "blessing":
                        bid = BLESSING_ID_LIST[kidx] if 0 <= kidx < NUM_BLESSINGS else ""
                        if not reg_slots_full and bid not in owned_set:
                            aff_blessings += 1
                    elif kind == "extra_blessing":
                        bid = BLESSING_ID_LIST[kidx] if 0 <= kidx < NUM_BLESSINGS else ""
                        if bid not in owned_set:
                            aff_blessings += 1
                    elif kind in ("pack", "change"):
                        aff_other += 1
                else:
                    aff_other += 1
        vec[_STATE_OFF_SHOP_CTX + 0] = float(non_empty) / 5.0
        vec[_STATE_OFF_SHOP_CTX + 1] = float(locked_cnt) / 5.0
        vec[_STATE_OFF_SHOP_CTX + 2] = float(aff_blessings) / 5.0
        vec[_STATE_OFF_SHOP_CTX + 3] = float(aff_other) / 5.0

    # 8. 牌桌剩余未抽牌库直方图（21 维：13 点数 + 4 花色 + 4 附术）
    if obs.remaining_deck:
        _fill_deck_hist(vec, _STATE_OFF_REM_DECK, obs.remaining_deck, include_enchant=True)

    # 9. 牌堆顶卡背条件过滤后的下张客观候选分布（17 维：13 点数 + 4 花色）
    if obs.phase == "TABLE" and obs.remaining_deck:
        top_e = obs.next_card_enchantment
        if top_e in ENCHANT_TO_IDX:
            cands = [c for c in obs.remaining_deck if c.enchantment == top_e]
        else:
            cands = [c for c in obs.remaining_deck if not c.enchantment]
        if not cands:
            cands = list(obs.remaining_deck)
        _fill_deck_hist(vec, _STATE_OFF_TOP_COND, cands, include_enchant=False)

    # 10. 手牌附术分布（含多彩）+ 软 A 仍按 11 计数 + round_score_bonus + 距 20 轮剩余比例（7 维）
    if obs.hand:
        inv_h = 1.0 / float(len(obs.hand))
        for c in obs.hand:
            if c.enchantment:
                eidx = ENCHANT_TO_IDX.get(c.enchantment)
                if eidx is not None:
                    vec[_STATE_OFF_HAND_EXTRA + eidx] += inv_h
        aces_total = sum(1 for c in obs.hand if c.is_ace)
        soft_11 = aces_total
        if aces_total > 0:
            non_ace = sum(c.base_value for c in obs.hand if not c.is_ace)
            raw_max = non_ace + aces_total * 11 + obs.round_score_bonus
            while raw_max > obs.round_limit and soft_11 > 0:
                raw_max -= 10
                soft_11 -= 1
        vec[_STATE_OFF_HAND_EXTRA + NUM_ENCHANTS + 0] = float(soft_11) / 4.0
    vec[_STATE_OFF_HAND_EXTRA + NUM_ENCHANTS + 1] = float(obs.round_score_bonus) / 20.0
    vec[_STATE_OFF_HAND_EXTRA + NUM_ENCHANTS + 2] = max(0.0, float(20 - obs.round_num)) / 20.0

    # 11. 己方本轮每轮限 1 次祝福已用状态（4 维：复生/暴君/7的挽歌/命结）
    self_used = set(obs.once_per_round_used)
    if obs.revive_used_this_round:
        self_used.add("revive_buff")
    for i, key in enumerate(ONCE_USED_KEYS):
        if key in self_used:
            vec[_STATE_OFF_SELF_ONCE_USED + i] = 1.0

    # 12. 存活对手的公开祝福分布（55 维）与本轮防爆已用比例（4 维）
    if obs.opponents:
        inv_opp = 1.0 / 3.0
        for opp in obs.opponents:
            if not opp.alive:
                continue
            for bid in opp.blessing_ids:
                bidx = BLESSING_ID_TO_IDX.get(bid)
                if bidx is not None:
                    vec[_STATE_OFF_OPP_BLESSINGS + bidx] += inv_opp
            opp_used = set(opp.once_per_round_used)
            for i, key in enumerate(ONCE_USED_KEYS):
                if key in opp_used:
                    vec[_STATE_OFF_OPP_ONCE_USED + i] += inv_opp

    np.nan_to_num(vec, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def _resolve_select_card(obs: PlayerObservation, deck_idx: int) -> Optional[Card]:
    """根据 SELECT_CARD 的 deck_idx 安全解析目标卡牌，兼容 deck_cards 与 pending_choice。"""
    if 0 <= deck_idx < len(obs.deck_cards):
        return obs.deck_cards[deck_idx]
    pc = obs.pending_choice
    if pc is not None:
        raw_indices = pc.meta.get("deck_indices")
        if isinstance(raw_indices, Sequence):
            for pos, idx_val in enumerate(raw_indices):
                try:
                    if int(idx_val) == deck_idx and pos < len(pc.cards):
                        return pc.cards[pos]
                except (TypeError, ValueError):
                    continue
        if 0 <= deck_idx < len(pc.cards):
            return pc.cards[deck_idx]
    return None


def _fill_change_effect(dst: np.ndarray, offset: int, eff: Sequence[object]) -> None:
    ekind = str(eff[0]) if len(eff) > 0 else ""
    eval_ = str(eff[1]) if len(eff) > 1 else ""
    k_idx = CHANGE_EFFECT_KIND_TO_IDX.get(ekind)
    if k_idx is not None:
        dst[offset + k_idx] = 1.0
    param_off = offset + len(CHANGE_EFFECT_KIND_LIST)
    if ekind == "rank":
        ridx = RANK_TO_IDX.get(eval_.upper())
        if ridx is not None:
            dst[param_off + ridx] = 1.0
    elif ekind == "suit":
        sidx = SUIT_VALUE_TO_IDX.get(eval_.lower())
        if sidx is not None:
            dst[param_off + NUM_RANKS + sidx] = 1.0
    elif ekind == "enchant":
        nidx = ENCHANT_TO_IDX.get(eval_.lower())
        if nidx is not None:
            dst[param_off + NUM_RANKS + NUM_SUITS + nidx] = 1.0


def encode_action(
    obs: PlayerObservation,
    action: Action,
    db: BlessingDB,
) -> np.ndarray:
    """将单个合法动作编码为定长 float32 动作特征向量（长度 ACTION_DIM）。"""
    vec = np.zeros(ACTION_DIM, dtype=np.float32)

    # 1. 动作类型 one-hot（16 维）
    tidx = ACTION_TYPE_TO_IDX.get(action.kind)
    if tidx is not None:
        vec[_ACT_OFF_TYPE + tidx] = 1.0

    # 2. 商店槽位动作（BUY_SLOT / TOGGLE_LOCK）
    if action.kind in (ActionType.BUY_SLOT, ActionType.TOGGLE_LOCK) and action.arg is not None:
        slot_idx = int(action.arg)
        if 0 <= slot_idx < len(obs.shop_items):
            item = obs.shop_items[slot_idx]
            if item is not None:
                off = _ACT_OFF_SHOP
                price = int(item.price) if item.price is not None else 0
                is_locked = bool(item.is_locked) or (
                    slot_idx < len(obs.shop_locked) and bool(obs.shop_locked[slot_idx])
                )
                kind, kidx = _match_shop_kind(item.title, item.description, db)
                is_blessing = kind == "blessing"
                is_extra = kind == "extra_blessing"
                is_pack = kind == "pack"
                is_change = kind == "change"

                if item.price is None:
                    affordable_ratio = 0.0
                elif price <= 0:
                    affordable_ratio = 1.0
                else:
                    affordable_ratio = min(float(obs.gold) / float(price), 2.0)

                vec[off + 0] = float(price) / 10.0
                vec[off + 1] = float(item.discount_pct) / 100.0
                vec[off + 2] = 1.0 if is_locked else 0.0
                vec[off + 3] = 1.0 if is_blessing else 0.0
                vec[off + 4] = 1.0 if is_extra else 0.0
                vec[off + 5] = 1.0 if is_pack else 0.0
                vec[off + 6] = 1.0 if is_change else 0.0
                vec[off + 7] = affordable_ratio

                hot_off = off + SHOP_ITEM_SCALAR_DIM
                if (is_blessing or is_extra) and 0 <= kidx < NUM_BLESSINGS:
                    vec[hot_off + kidx] = 1.0
                elif is_pack and 0 <= kidx < len(PACK_TYPE_LIST):
                    vec[hot_off + NUM_BLESSINGS + kidx] = 1.0
                elif is_change and 0 <= kidx < len(CHANGE_TYPE_LIST):
                    vec[hot_off + NUM_BLESSINGS + len(PACK_TYPE_LIST) + kidx] = 1.0

    # 3. 候选卡牌动作（含变化卡一阶段目标牌 + 同屏预抽 4 效果联合编码）
    elif action.kind in (
        ActionType.PACK_PICK,
        ActionType.ENLIST_PICK,
        ActionType.SELECT_CARD,
        ActionType.SELECT_CARD_SKIP,
        ActionType.REWIND_KEEP,
        ActionType.REWIND_DISCARD,
    ):
        pc = obs.pending_choice
        if action.kind == ActionType.SELECT_CARD:
            if action.arg is not None:
                target_card = _resolve_select_card(obs, int(action.arg))
                if target_card is not None:
                    _fill_card_one_hot(vec, _ACT_OFF_CARD, target_card)
            if pc is not None:
                for eff in pc.meta.get("effects", ()):
                    _fill_change_effect(vec, _ACT_OFF_CHANGE_EFF, eff)
        elif action.kind == ActionType.SELECT_CARD_SKIP:
            if pc is not None:
                for eff in pc.meta.get("effects", ()):
                    _fill_change_effect(vec, _ACT_OFF_CHANGE_EFF, eff)
        elif pc is not None and pc.cards:
            if action.kind in (ActionType.REWIND_KEEP, ActionType.REWIND_DISCARD):
                cidx = 0
            else:
                cidx = int(action.arg) if action.arg is not None else -1
            if 0 <= cidx < len(pc.cards):
                _fill_card_one_hot(vec, _ACT_OFF_CARD, pc.cards[cidx])

    # 4. 变化效果二阶段选择（同时透传一阶段已选中的目标牌特征）
    elif action.kind in (ActionType.CHANGE_EFFECT_PICK, ActionType.CHANGE_EFFECT_SKIP):
        pc = obs.pending_choice
        if pc is not None:
            if pc.cards:
                _fill_card_one_hot(vec, _ACT_OFF_CARD, pc.cards[0])
            if action.kind == ActionType.CHANGE_EFFECT_PICK and action.arg is not None:
                effects = pc.meta.get("effects", ())
                eidx = int(action.arg)
                if 0 <= eidx < len(effects):
                    _fill_change_effect(vec, _ACT_OFF_CHANGE_EFF, effects[eidx])

    # 5. 选花色祝福动作
    elif action.kind == ActionType.CHOOSE_SUIT and action.arg is not None:
        sidx = int(action.arg)
        if 0 <= sidx < NUM_SUITS:
            off = _ACT_OFF_CHOOSE_SUIT
            vec[off + sidx] = 1.0
            vec[off + NUM_SUITS] = _deck_suit_ratio(obs.deck_cards, sidx)

    np.nan_to_num(vec, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def encode_legal_actions(
    obs: PlayerObservation,
    legal_actions: Sequence[Action],
    db: BlessingDB,
) -> np.ndarray:
    """批量编码全部合法动作，返回 [K, ACTION_DIM] float32 数组。"""
    k = len(legal_actions)
    out = np.zeros((k, ACTION_DIM), dtype=np.float32)
    for i, act in enumerate(legal_actions):
        out[i] = encode_action(obs, act, db)
    return out


def encode_action_mask(
    obs: PlayerObservation,
    legal_actions: Sequence[Action],
    db: BlessingDB,
) -> np.ndarray:
    """将合法动作列表编码为动作特征矩阵（供 RL Actor 对每个合法动作打分）。"""
    return encode_legal_actions(obs, legal_actions, db)
