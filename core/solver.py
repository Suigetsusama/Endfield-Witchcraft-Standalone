from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from math import comb
from typing import Dict, List, Optional, Tuple

from core.models import (
    NUMBER_RANKS_2_TO_10,
    VALID_RANKS,
    Card,
    GameState,
    Suit,
    calc_hand_value,
    calc_hand_value_with_blessings,
    is_hand_portrait_only,
    rank_base_value,
)

MAX_HAND_SIZE = 15
DISARMAMENT_HAND_LIMIT = 3
KINGDOM_LIMIT_BONUS = 3
GOLD_ENCHANT_EV_BONUS = 0.35
ACCUMULATE_GOLD_EV_BONUS = 0.25
ALL_SOULS_BASE_EV_BONUS = 1.0
ALL_SOULS_PER_CARD_EV_BONUS = 0.15
GIFT_OF_7_SINGLE_EV_BONUS = 0.20
GIFT_OF_7_MULTI_BASE_EV_BONUS = 0.35
GIFT_OF_7_MULTI_PER_CARD_EV_BONUS = 0.25
REVIVE_BUST_EV_BONUS = 2.0

_JQK_BIT = {"J": 1, "Q": 2, "K": 4}
_RANK_BIT = {r: (1 << idx) for idx, r in enumerate(VALID_RANKS)}
_SUIT_BIT = {
    Suit.SPADES.value: 1,
    Suit.DIAMONDS.value: 2,
    Suit.CLUBS.value: 4,
    Suit.HEARTS.value: 8,
    Suit.WILD.value: 15,
}
_ENCHANT_CN = {
    "rewind": "回溯(防爆)",
    "gold": "黄金(+经济)",
    "wild": "多彩(全花色)",
    "kingdom": f"王国(上限+{KINGDOM_LIMIT_BONUS})",
}


@dataclass
class DrawOutcomeDetail:
    card_label: str
    count: int
    prob: float
    new_score: int
    busted: bool
    new_limit: int
    settled_if_stand: int
    saved_by_revive: bool = False


@dataclass
class SolveResult:
    recommendation: str  # "DRAW" | "STAND" | "RISK_DRAW"
    recommendation_cn: str
    reason: str
    current_score: int
    current_limit: int
    stand_final_score: int
    draw_expected_score: float
    immediate_bust_prob: float
    ev_delta: float
    # Target-beat analysis (against visible opponents)
    max_opponent_visible: Optional[int] = None
    stand_beats_visible: Optional[bool] = None
    draw_beat_prob: Optional[float] = None
    # Confidence & details
    deck_exact: bool = True
    remaining_count: int = 0
    soft_aces: int = 0  # 当前手牌中仍按 11 点计算的 A-11 张数（后续抽牌可自动降为 1 防爆）
    hard_aces: int = 0  # 当前手牌中已降为 1 点计算的 A-1 张数
    hand_verified: bool = False  # True=精确手牌与实时总分一致
    # 下一张抽牌后的常规点数上限范围（含虚张-5/忌惮+2/夺城+4/王国+3/双生/花色上限等，不含爆牌触发的复生/暴君）
    next_limit_min: Optional[int] = None
    next_limit_max: Optional[int] = None
    top_enchant_matched: bool = False  # True=牌堆顶检测到附术皮肤且已在剩余牌库中精准命中候选牌
    # 复生三态概率（仅持有「复生」且本轮未触发时有值，三者之和为 1.0）
    revive_safe_prob: Optional[float] = None  # 安全不触发复生（含回溯/暴君/挽歌/命结优先免爆）
    revive_survive_prob: Optional[float] = None  # 触发复生 +2 上限后保住点不死（不算爆牌）
    revive_bust_prob: Optional[float] = None  # 触发复生但仍超过上限+2 爆牌
    active_blessing_hooks: List[str] = field(default_factory=list)
    next_draw_breakdown: List[DrawOutcomeDetail] = field(default_factory=list)


def _compute_hand_totals_and_soft(hard_sum: int, aces: int, limit: int) -> Tuple[int, int]:
    """返回 (当前最优不爆点数, 仍按11点计的软A张数)。"""
    total = hard_sum + aces * 11
    soft = aces
    while total > limit and soft > 0:
        total -= 10
        soft -= 1
    return total, soft


def _compute_hand_totals(hard_sum: int, aces: int, limit: int) -> int:
    total, _ = _compute_hand_totals_and_soft(hard_sum, aces, limit)
    return total


def _init_flush_state(hand: List[Card]) -> str:
    if not hand:
        return "NONE"
    concrete = {c.suit for c in hand if c.suit != Suit.WILD and c.enchantment != "wild"}
    if len(concrete) == 0:
        return "WILD_ONLY"
    if len(concrete) == 1:
        return next(iter(concrete)).value
    return "BROKEN"


def _advance_flush_state(cur_state: str, card_suit: str) -> str:
    if cur_state in ("BROKEN", "UNKNOWN"):
        return cur_state
    if card_suit == Suit.WILD.value:
        return "WILD_ONLY" if cur_state == "NONE" else cur_state
    if cur_state in ("NONE", "WILD_ONLY"):
        return card_suit
    return cur_state if cur_state == card_suit else "BROKEN"


def _flush_state_from_suits(suits: Tuple[str, ...]) -> str:
    if not suits:
        return "NONE"
    if any(s == "UNKNOWN" for s in suits):
        return "UNKNOWN"
    concrete = {s for s in suits if s not in (Suit.WILD.value, "ANY")}
    if not concrete:
        return "WILD_ONLY"
    if len(concrete) == 1:
        return next(iter(concrete))
    return "BROKEN"


def _init_suit_mask(hand: List[Card]) -> int:
    mask = 0
    for c in hand:
        if c.suit == Suit.WILD or c.enchantment == "wild":
            mask |= 15
        else:
            mask |= _SUIT_BIT.get(c.suit.value, 0)
    return mask


def _suit_mask_from_suits(suits: Tuple[str, ...]) -> int:
    mask = 0
    for s in suits:
        mask |= _SUIT_BIT.get(s, 0)
    return mask


def _init_jqk_mask(hand: List[Card]) -> int:
    """追踪手牌是否满足「三位魔王」(J/Q/K 各一张，无杂牌、无重复)；-1 表示已破坏。"""
    mask = 0
    for c in hand:
        bit = _JQK_BIT.get(c.rank, 0)
        if bit == 0 or (mask & bit):
            return -1
        mask |= bit
    return mask


def _advance_jqk_mask(cur_mask: int, jqk_bit: int) -> int:
    if cur_mask < 0 or jqk_bit == 0 or (cur_mask & jqk_bit):
        return -1
    return cur_mask | jqk_bit


def _calc_settlement_score(
    raw_score: int,
    limit: int,
    base_extra: int,
    flush_state: str,
    has_cluster_flush: bool,
    has_liberation_7: bool,
    has_value_inflation: bool,
    has_three_demon_kings: bool = False,
    hand_count: int = 0,
    jqk_mask: int = 0,
    has_parade_float: bool = False,
    suit_mask: int = 0,
    has_full_roster: bool = False,
    deck_total_count: int = 0,
    has_attrition: bool = False,
    has_crowd_gather: bool = False,
    has_royal_marriage: bool = False,
    portrait_count: int = 0,
    has_last_place_gold: bool = False,
) -> int:
    if raw_score > limit:
        return 0
    extra = base_extra
    if has_cluster_flush and flush_state not in ("NONE", "BROKEN", "UNKNOWN"):
        extra += 6
    if has_parade_float and suit_mask > 0:
        extra += suit_mask.bit_count()
    if has_full_roster and deck_total_count >= 5:
        extra += (deck_total_count // 5) * 2
    if has_attrition and deck_total_count >= 3:
        extra += deck_total_count // 3
    if has_crowd_gather and hand_count >= 5:
        extra += (hand_count // 5) * 2
    if has_royal_marriage and portrait_count >= 2:
        extra += 3
    if has_last_place_gold and hand_count >= MAX_HAND_SIZE:
        extra += 10
    if has_value_inflation:
        extra += 3
    if has_three_demon_kings and hand_count == 3 and jqk_mask == 7:
        return 66 + extra
    final_pts = raw_score + extra
    if has_liberation_7 and raw_score == 21:
        final_pts *= 2
    return final_pts


def _infer_dominant_suit(state: GameState) -> Optional[str]:
    cards = (state.hand if state.hand_suits_known else []) + state.remaining_deck + state.discarded
    counts = Counter(c.suit.value for c in cards if c.suit != Suit.WILD and c.enchantment != "wild")
    if not counts:
        return None
    return counts.most_common(1)[0][0]


def _order_stats_expectation_exact(outcomes: List[Tuple[float, int]], total_count: int, comb3_tbl: Tuple[int, ...]) -> float:
    """无放回 3 抽 1 取最优分支的精确期望（O(K log K) 顺序统计量）。"""
    if total_count < 3:
        return sum((cnt / total_count) * val for val, cnt in outcomes)
    denom = comb3_tbl[total_count]
    outcomes_sorted = sorted(outcomes, key=lambda x: x[0])
    cum = 0
    prev_c3 = 0
    ev = 0.0
    for val, cnt in outcomes_sorted:
        cum += cnt
        c3 = comb3_tbl[cum]
        ev += ((c3 - prev_c3) / denom) * val
        prev_c3 = c3
    return ev


def _order_stats_expectation_prob(outcomes: List[Tuple[float, float]]) -> float:
    """独立/已校准概率分布下 3 抽 1 取最优分支的期望（O(K log K)）。"""
    outcomes_sorted = sorted(outcomes, key=lambda x: x[0])
    cum_p = 0.0
    prev_p3 = 0.0
    ev = 0.0
    for val, p in outcomes_sorted:
        cum_p = min(1.0, cum_p + p)
        p3 = cum_p * cum_p * cum_p
        ev += (p3 - prev_p3) * val
        prev_p3 = p3
    return ev


def _estimate_search_nodes(depth: int, num_buckets: int, total_rem: int, use_fifo: bool) -> int:
    total_n = 0
    if use_fifo:
        for j in range(1, depth + 1):
            if j <= DISARMAMENT_HAND_LIMIT:
                perm_rem = 1
                for t in range(j):
                    perm_rem *= max(1, total_rem - t)
                total_n += min(num_buckets ** j, perm_rem)
            else:
                prefix_draws = j - DISARMAMENT_HAND_LIMIT
                tail_perm = 1
                rem_after = total_rem - prefix_draws
                for t in range(DISARMAMENT_HAND_LIMIT):
                    tail_perm *= max(1, rem_after - t)
                prefix = min(
                    comb(num_buckets + prefix_draws - 1, prefix_draws),
                    comb(total_rem, prefix_draws),
                )
                total_n += prefix * min(num_buckets ** DISARMAMENT_HAND_LIMIT, tail_perm)
    else:
        for j in range(1, depth + 1):
            total_n += min(comb(num_buckets + j - 1, j), comb(total_rem, j))
    return total_n


def solve_turn(state: GameState) -> SolveResult:
    """
    精确求解当前回合「抽牌 vs 停牌」最优解。
    支持：
      - 精确剩余牌库 Expectimax（动态签名桶折叠 + 自适应深度 + 上界剪枝）
      - A 软硬点数自动调节、15 张常规手牌上限 / 「裁军」3 张先进先出上限
      - 抽牌上限 vs 结算额外点数（不爆牌）分离
      - 咒符（附术）支持：回溯(0%爆牌保留/弃置二选一)、多彩(四花色全触发)、王国(上限+3)、黄金(经济期望加成)
      - 17 个已验证高频祝福钩子：集群、列王、夺城、7的解放、7的挽歌、暴君(爆牌超上限≥9上限+10)、三位魔王、绯色之形、黑色幽默、壮大、
        命结、裁军、入伍检查(牌库≥12三选一)、花车游行(每花色+1)、众魂(≥4张全附魔)、7的赠物、复生
      - 分层对手压力解析（全停牌稳赢硬保护）+ (hp_carrot, failure_penalty) 斩杀线与高惩罚联动
      - 未知牌库扣手牌与内置爆牌率校准
    """
    blessings = set(state.blessing_ids)
    has_cluster = "cluster_flush" in blessings
    has_kings = "kings_portrait" in blessings
    has_siege = "siege_city" in blessings
    has_lib7 = "liberation_of_7" in blessings
    has_elegy7 = "elegy_of_7" in blessings
    has_tyrant = "tyrant" in blessings
    has_fate_knot = "fate_knot" in blessings
    has_three_demon_kings = "three_demon_kings" in blessings
    has_crimson = "crimson_form" in blessings
    has_dark_humor = "dark_humor" in blessings
    has_grow_strong = "grow_strong" in blessings
    has_disarmament = "disarmament" in blessings
    has_enlist_check = "enlist_check" in blessings
    has_parade_float = "parade_float" in blessings
    has_all_souls = "all_souls" in blessings
    has_gift_of_7 = "gift_of_7" in blessings
    has_revive = "revive_buff" in blessings
    has_revive_avail = has_revive and (not bool(getattr(state, "revive_used_this_round", False)))
    # M2 / M2-E / 昭示 高频构筑祝福钩子（显著区别于官服朴素爆牌率）
    has_goliath = "goliath" in blessings
    has_bluff_high = "bluff_high" in blessings
    has_dread_limit = "dread_limit" in blessings
    has_twins = "twins" in blessings
    has_accumulate_suit = "accumulate_suit" in blessings
    has_omen_mourning = "omen_mourning" in blessings
    has_omen_unbridled = "omen_unbridled" in blessings
    has_omen_order = "omen_order" in blessings
    has_omen_sincerity = "omen_sincerity" in blessings
    has_any_omen = has_omen_mourning or has_omen_unbridled or has_omen_order or has_omen_sincerity
    has_full_roster = "full_roster" in blessings
    has_attrition = "attrition" in blessings
    has_crowd_gather = "crowd_gather" in blessings
    has_royal_marriage = "royal_marriage" in blessings
    has_last_place_gold = "last_place_gold" in blessings
    # 若 HUD 已把静态数值膨胀计入 extra_points，不重复叠加；仅在 extra_points==0 时作为提示性加成
    has_inflation = "value_inflation" in blessings and state.extra_points == 0

    dom_suit = _infer_dominant_suit(state) if has_grow_strong else None
    raw_next = (state.next_card_enchantment or "").strip().lower() or None
    next_ench = raw_next if raw_next in ("rewind", "gold", "wild", "kingdom") else None
    top_plain_known = raw_next in ("none", "plain")

    limit = state.point_limit
    base_extra = state.extra_points

    # Construct initial hand metrics — strictly verify against real-time OCR score (Goliath-aware)
    hand_verified = False
    if state.hand:
        hand_calc = calc_hand_value_with_blessings(state.hand, limit, state.blessing_ids)
        if state.current_score_ocr is None or hand_calc == state.current_score_ocr:
            hand_verified = True

    use_fifo = has_disarmament and (hand_verified or (not state.hand and (state.current_score_ocr or 0) == 0))

    if hand_verified:
        init_hand = state.hand[-DISARMAMENT_HAND_LIMIT:] if use_fifo else state.hand
        hard_sum = sum(
            0
            if c.is_ace
            else (c.base_value + (10 if (has_goliath and c.rank in NUMBER_RANKS_2_TO_10) else 0))
            for c in init_hand
        )
        aces = sum(1 for c in init_hand if c.is_ace)
        hand_count = len(init_hand)
        flush_state = _init_flush_state(init_hand) if state.hand_suits_known else "UNKNOWN"
        portrait_only = is_hand_portrait_only(init_hand)
        jqk_mask = _init_jqk_mask(init_hand) if has_three_demon_kings else 0
        init_suit_mask = _init_suit_mask(init_hand) if (has_parade_float and state.hand_suits_known) else 0
        init_sevens_cnt = sum(1 for c in init_hand if c.rank == "7") if has_gift_of_7 else 0
        init_kings_used = min(3, len(init_hand)) if (has_kings and not use_fifo and portrait_only) else 0
        init_rank_mask = 0
        if has_twins:
            for c in init_hand:
                init_rank_mask |= _RANK_BIT.get(c.rank, 0)
        init_last_suit = ""
        if has_accumulate_suit and state.hand_suits_known and init_hand:
            for c in init_hand:
                if c.suit == Suit.WILD or c.enchantment == "wild":
                    if not init_last_suit:
                        init_last_suit = Suit.WILD.value
                else:
                    init_last_suit = c.suit.value
        init_port_cnt = min(2, sum(1 for c in init_hand if c.is_portrait)) if has_royal_marriage else 0
        if use_fifo:
            keep_fifo_suit = has_cluster or has_parade_float
            init_fifo: Tuple[Tuple[str, str], ...] = tuple(
                (
                    c.rank,
                    (
                        Suit.WILD.value
                        if (c.suit == Suit.WILD or c.enchantment == "wild")
                        else (c.suit.value if state.hand_suits_known else "UNKNOWN")
                    )
                    if keep_fifo_suit
                    else "ANY",
                )
                for c in init_hand
            )
        else:
            init_fifo = ()
    else:
        hard_sum = state.current_score_ocr or 0
        aces = 0
        hand_count = 1 if hard_sum > 0 else 0
        flush_state = "UNKNOWN" if hard_sum > 0 else "NONE"
        portrait_only = False
        jqk_mask = -1 if (has_three_demon_kings and hard_sum > 0) else 0
        init_suit_mask = 0
        init_sevens_cnt = 0
        init_kings_used = 0
        init_rank_mask = 0
        init_last_suit = ""
        init_port_cnt = 0
        init_fifo = ()

    current_score, soft_aces = _compute_hand_totals_and_soft(hard_sum, aces, limit)
    hard_aces = max(0, aces - soft_aces)

    # Determine remaining deck (exact or standard-deck approximation minus known hand)
    deck_exact = len(state.remaining_deck) > 0
    if deck_exact:
        rem_cards = list(state.remaining_deck)
        if getattr(state, "_hand_from_table", False) and hand_verified and state.hand:
            # 牌桌底部识别出的手牌尚未从 TAB 完整牌库中扣除：仅在副本中扣除，不改动 state.remaining_deck
            for hc in state.hand:
                removed = False
                if state.hand_suits_known and hc.suit != Suit.WILD:
                    for idx, rc in enumerate(rem_cards):
                        if rc.rank == hc.rank and rc.suit == hc.suit:
                            rem_cards.pop(idx)
                            removed = True
                            break
                if not removed:
                    for idx, rc in enumerate(rem_cards):
                        if rc.rank == hc.rank:
                            rem_cards.pop(idx)
                            break
        elif not hand_verified:
            inferred_ranks = list(getattr(state, "_inferred_drawn_ranks", None) or [])
            if inferred_ranks and len(rem_cards) > len(inferred_ranks):
                for rk in inferred_ranks:
                    for idx, rc in enumerate(rem_cards):
                        if rc.rank == rk:
                            rem_cards.pop(idx)
                            break
    else:
        rem_cards = [
            Card(rank=r, suit=s)
            for s in (Suit.SPADES, Suit.DIAMONDS, Suit.CLUBS, Suit.HEARTS)
            for r in ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
        ]
        if hand_verified and state.hand:
            for hc in state.hand:
                if state.hand_suits_known and hc.suit != Suit.WILD:
                    if hc in rem_cards:
                        rem_cards.remove(hc)
                        continue
                for idx, rc in enumerate(rem_cards):
                    if rc.rank == hc.rank:
                        rem_cards.pop(idx)
                        break

    total_rem = len(rem_cards)
    if deck_exact:
        deck_total_count = total_rem + hand_count + len(state.discarded)
    else:
        deck_total_count = (
            int(state.deck_count_ocr)
            if (state.deck_count_ocr is not None and state.deck_count_ocr > 0)
            else (total_rem + hand_count)
        )
    effective_deck_count = (
        total_rem
        if deck_exact
        else (state.deck_count_ocr if (state.deck_count_ocr is not None and state.deck_count_ocr > 0) else total_rem)
    )
    enlist_active_now = has_enlist_check and (effective_deck_count >= 12) and (
        total_rem >= 3 if deck_exact else total_rem >= 1
    )

    active_hooks: List[str] = []
    if next_ench:
        active_hooks.append(f"下张咒符:{_ENCHANT_CN[next_ench]}")
    if has_goliath:
        active_hooks.append("歌莉娅(2-10牌+10计爆)")
    if has_bluff_high:
        active_hooks.append("虚张声势(每抽上限-5)")
    if has_dread_limit:
        active_hooks.append("忌惮(每抽上限+2)")
    if has_twins:
        active_hooks.append("双生(同点+1额/新点+1限)")
    if has_accumulate_suit:
        active_hooks.append("积累(连同花+1额+1金)")
    if has_omen_mourning:
        active_hooks.append("昭示·悲痛(♠+1额)")
    if has_omen_unbridled:
        active_hooks.append("昭示·放纵(♣+1额)")
    if has_omen_order:
        active_hooks.append("昭示·秩序(♦+1额)")
    if has_omen_sincerity:
        active_hooks.append("昭示·真挚(♥+1额)")
    if has_disarmament:
        active_hooks.append("裁军(3张顶1)" if use_fifo else "裁军(待核对手牌)")
    if has_enlist_check:
        active_hooks.append("入伍检查(三选一)" if enlist_active_now else "入伍检查(牌库<12未生效)")
    if has_siege:
        active_hooks.append("夺城(大牌上限+4)")
    if has_cluster:
        active_hooks.append("集群(同花+6)")
    if has_parade_float:
        active_hooks.append("花车游行(每花色+1)")
    if has_kings:
        active_hooks.append("列王(纯肖像上限+3)")
    if has_lib7:
        active_hooks.append("7的解放(21点翻倍)")
    if has_elegy7:
        active_hooks.append("7的挽歌(≤24锁21)")
    if has_tyrant:
        active_hooks.append("暴君(超上限≥9上限+10)")
    if has_gift_of_7:
        active_hooks.append("7的赠物(双7上黄金)")
    if has_three_demon_kings:
        active_hooks.append("三位魔王(JQK=66)")
    if has_all_souls:
        active_hooks.append("众魂(受裁军锁3)" if use_fifo else "众魂(≥4张全附魔)")
    if has_crimson:
        active_hooks.append("绯色之形(红桃/方片上限+1)")
    if has_dark_humor:
        active_hooks.append("黑色幽默(黑桃/梅花上限+1)")
    if has_grow_strong:
        active_hooks.append("壮大(主色上限+1)")
    if has_fate_knot:
        active_hooks.append("命结(防1次爆牌)")
    if has_revive:
        active_hooks.append("复生(爆牌回1血+2上限+3金)" if has_revive_avail else "复生(本轮已触发)")
    if has_full_roster:
        active_hooks.append(f"全员到齐(+{(deck_total_count // 5) * 2}额)")
    if has_attrition:
        active_hooks.append(f"消耗战(+{deck_total_count // 3}额)")
    if has_crowd_gather:
        active_hooks.append("众聚(每5张手牌+2额)")
    if has_royal_marriage:
        active_hooks.append("联姻(≥2肖像+3额)")
    if has_last_place_gold:
        active_hooks.append("末位淘金(满15张+10额)")

    # Layered opponent pressure analysis
    known_opps = [
        o for o in state.opponents.values()
        if o.is_busted or o.visible_score is not None or o.decision_done
    ]
    active_opps = [o for o in known_opps if not o.is_busted]
    decided_scores = [
        o.settled_visible_score
        for o in active_opps
        if o.decision_done and o.settled_visible_score is not None
    ]
    undecided_opps = [o for o in active_opps if not o.decision_done]
    opp_scores = [
        o.settled_visible_score
        for o in active_opps
        if o.settled_visible_score is not None
    ]
    max_opp = max(opp_scores) if opp_scores else None
    all_opps_decided_and_known = (
        bool(known_opps)
        and (not undecided_opps)
        and all((o.is_busted or o.settled_visible_score is not None) for o in known_opps)
    )

    def _settled(
        raw_s: int,
        cur_l: int,
        d_extra: int,
        fl: str,
        h_cnt: int,
        jqk: int,
        s_mask: int,
        p_cnt: int,
    ) -> int:
        return _calc_settlement_score(
            raw_s,
            cur_l,
            base_extra + d_extra,
            fl,
            has_cluster,
            has_lib7,
            has_inflation,
            has_three_demon_kings=has_three_demon_kings,
            hand_count=h_cnt,
            jqk_mask=jqk,
            has_parade_float=has_parade_float,
            suit_mask=s_mask,
            has_full_roster=has_full_roster,
            deck_total_count=deck_total_count,
            has_attrition=has_attrition,
            has_crowd_gather=has_crowd_gather,
            has_royal_marriage=has_royal_marriage,
            portrait_count=p_cnt,
            has_last_place_gold=has_last_place_gold,
        )

    stand_final = _settled(
        current_score,
        limit,
        0,
        flush_state,
        hand_count,
        jqk_mask,
        init_suit_mask,
        init_port_cnt,
    )

    guaranteed_win = (
        (current_score <= limit)
        and all_opps_decided_and_known
        and (not decided_scores or stand_final > max(decided_scores))
    )
    has_decided_ahead = any(s > stand_final for s in decided_scores)
    is_lethal = state.hp_carrot <= state.failure_penalty

    can_draw_more = (hand_count < MAX_HAND_SIZE) or use_fifo
    if current_score > limit or not can_draw_more or not rem_cards:
        return SolveResult(
            recommendation="STAND",
            recommendation_cn="停牌（已达上限或无牌可抽）",
            reason="当前已无法继续安全抽牌。",
            current_score=current_score,
            current_limit=limit,
            stand_final_score=stand_final,
            draw_expected_score=0.0,
            immediate_bust_prob=1.0 if current_score > limit else 0.0,
            ev_delta=-float(stand_final),
            max_opponent_visible=max_opp,
            stand_beats_visible=(stand_final >= max_opp) if max_opp is not None else None,
            draw_beat_prob=0.0 if max_opp is not None else None,
            deck_exact=deck_exact,
            remaining_count=total_rem,
            soft_aces=soft_aces,
            hard_aces=hard_aces,
            hand_verified=hand_verified,
            next_limit_min=limit,
            next_limit_max=limit,
            top_enchant_matched=False,
            active_blessing_hooks=active_hooks,
        )

    # Dynamic card_sig bucket folding to prevent combinatorial explosion
    need_exact_suit = (
        has_parade_float
        or has_accumulate_suit
        or has_any_omen
        or (has_cluster and (use_fifo or flush_state not in ("BROKEN", "UNKNOWN")))
    )
    need_limit_suit = has_crimson or has_dark_humor or has_grow_strong
    need_suit_display = has_cluster or has_parade_float or has_accumulate_suit or has_any_omen or need_limit_suit
    can_still_portrait = has_kings and (use_fifo or hand_count == 0 or portrait_only)
    need_portrait_flag = can_still_portrait or has_royal_marriage
    can_still_jqk = has_three_demon_kings and not use_fifo and jqk_mask >= 0

    def card_sig(c: Card) -> Tuple[int, bool, bool, bool, int, str, str, str, bool, int]:
        val = (
            11
            if c.is_ace
            else (c.base_value + (10 if (has_goliath and c.rank in NUMBER_RANKS_2_TO_10) else 0))
        )
        ench = (c.enchantment or "").strip().lower()
        if ench not in ("rewind", "gold", "wild", "kingdom"):
            ench = ""
        is_wild = (c.suit == Suit.WILD) or (ench == "wild")
        if is_wild:
            suit_key = Suit.WILD.value
        elif need_exact_suit:
            suit_key = c.suit.value
        elif need_limit_suit:
            bonus = (
                (1 if (has_crimson and c.suit in (Suit.HEARTS, Suit.DIAMONDS)) else 0)
                + (1 if (has_dark_humor and c.suit in (Suit.SPADES, Suit.CLUBS)) else 0)
                + (1 if (has_grow_strong and dom_suit is not None and c.suit.value == dom_suit) else 0)
            )
            suit_key = f"B{bonus}"
        else:
            suit_key = "ANY"

        port = c.is_portrait if need_portrait_flag else False
        is_big = (c.rank in ("8", "9", "10")) if has_siege else False
        jqk_bit = _JQK_BIT.get(c.rank, 0) if can_still_jqk else 0
        is_seven = (c.rank == "7") if has_gift_of_7 else False
        rank_bit = _RANK_BIT.get(c.rank, 0) if has_twins else 0
        if use_fifo:
            if c.is_ace:
                rank_str = "A"
            elif (
                ((has_three_demon_kings or has_kings or has_royal_marriage) and c.rank in ("J", "Q", "K"))
                or (has_gift_of_7 and c.rank == "7")
                or (has_goliath and c.rank in NUMBER_RANKS_2_TO_10)
            ):
                rank_str = c.rank
            else:
                rank_str = str(val)
        else:
            rank_str = ""
        return (val, c.is_ace, is_big, port, jqk_bit, suit_key, ench, rank_str, is_seven, rank_bit)

    sig_counter = Counter(card_sig(c) for c in rem_cards)
    sig_keys = sorted(sig_counter.keys())
    sig_to_idx = {sig: i for i, sig in enumerate(sig_keys)}
    init_counts = tuple(sig_counter[k] for k in sig_keys)
    comb3_tbl = tuple(comb(n, 3) for n in range(total_rem + 1))

    # 实机牌堆顶皮肤条件过滤：仅 deck_exact 且非入伍三选一时，根层第一抽
    # 严格限定在「普通牌」或「匹配附术牌」集合内；若无匹配牌则平滑回退旧 override 逻辑。
    root_filter_kind: Optional[str] = None
    root_indices: List[int] = list(range(len(sig_keys)))
    if deck_exact and not enlist_active_now:
        if top_plain_known:
            cand_idx = [
                i
                for i in range(len(sig_keys))
                if init_counts[i] > 0 and sig_keys[i][6] == ""
            ]
            if cand_idx:
                root_filter_kind = "plain"
                root_indices = cand_idx
        elif next_ench is not None:
            cand_idx = [
                i
                for i in range(len(sig_keys))
                if init_counts[i] > 0 and sig_keys[i][6] == next_ench
            ]
            if cand_idx:
                root_filter_kind = next_ench
                root_indices = cand_idx
    root_index_set = set(root_indices)
    root_total = sum(init_counts[i] for i in root_indices)
    if root_filter_kind == "plain":
        active_hooks.append(
            f"顶牌普通蓝背(已排除{total_rem - root_total}张附术牌,候选{root_total}张)"
        )
    elif root_filter_kind is not None:
        lock_note = "·🎯100%锁定下张牌" if root_total == 1 else ""
        active_hooks.append(
            f"顶牌{_ENCHANT_CN[next_ench]}(候选{root_total}张){lock_note}"
        )

    # Precompute card-only limit gains & omen extra gains to avoid per-node string parsing
    base_per_draw_lim = (-5 if has_bluff_high else 0) + (2 if has_dread_limit else 0)
    sig_fixed_lim: List[int] = []
    sig_fixed_extra: List[int] = []
    for sig in sig_keys:
        _val, _ia, is_big, _ip, _jb, s_key, card_ench, _rs, _i7, _rb = sig
        eff_suit = Suit.WILD.value if card_ench == "wild" else s_key
        g = base_per_draw_lim + (4 if (has_siege and is_big) else 0) + (KINGDOM_LIMIT_BONUS if card_ench == "kingdom" else 0)
        if eff_suit.startswith("B"):
            g += int(eff_suit[1:])
        else:
            if has_crimson:
                if eff_suit == Suit.WILD.value:
                    g += 2
                elif eff_suit in (Suit.HEARTS.value, Suit.DIAMONDS.value):
                    g += 1
            if has_dark_humor:
                if eff_suit == Suit.WILD.value:
                    g += 2
                elif eff_suit in (Suit.SPADES.value, Suit.CLUBS.value):
                    g += 1
            if has_grow_strong:
                if eff_suit == Suit.WILD.value or (dom_suit is not None and eff_suit == dom_suit):
                    g += 1
        sig_fixed_lim.append(g)

        ex = 0
        if has_any_omen:
            if has_omen_mourning and (eff_suit == Suit.WILD.value or eff_suit == Suit.SPADES.value):
                ex += 1
            if has_omen_unbridled and (eff_suit == Suit.WILD.value or eff_suit == Suit.CLUBS.value):
                ex += 1
            if has_omen_order and (eff_suit == Suit.WILD.value or eff_suit == Suit.DIAMONDS.value):
                ex += 1
            if has_omen_sincerity and (eff_suit == Suit.WILD.value or eff_suit == Suit.HEARTS.value):
                ex += 1
        sig_fixed_extra.append(ex)

    # 回溯弃置仍保留的抽牌瞬间上限收益：含虚张/惊惧/夺城/绯色/黑色幽默/壮大，不含列王与王国
    sig_draw_lim: List[int] = [
        sig_fixed_lim[i] - (KINGDOM_LIMIT_BONUS if sig_keys[i][6] == "kingdom" else 0)
        for i in range(len(sig_keys))
    ]

    def _calc_limit_gain(
        is_big: bool,
        new_p_only: bool,
        kings_used: int,
        eff_suit: str,
        eff_ench: str,
    ) -> Tuple[int, int, int]:
        gain = base_per_draw_lim
        new_kings_used = kings_used
        if has_kings and new_p_only and new_kings_used < 3:
            gain += 3
            new_kings_used += 1
        if has_siege and is_big:
            gain += 4
        if eff_ench == "kingdom":
            gain += KINGDOM_LIMIT_BONUS
        if eff_suit.startswith("B"):
            gain += int(eff_suit[1:])
        else:
            if has_crimson:
                if eff_suit == Suit.WILD.value:
                    gain += 2
                elif eff_suit in (Suit.HEARTS.value, Suit.DIAMONDS.value):
                    gain += 1
            if has_dark_humor:
                if eff_suit == Suit.WILD.value:
                    gain += 2
                elif eff_suit in (Suit.SPADES.value, Suit.CLUBS.value):
                    gain += 1
            if has_grow_strong:
                if eff_suit == Suit.WILD.value or (dom_suit is not None and eff_suit == dom_suit):
                    gain += 1
        ex = 0
        if has_any_omen:
            if has_omen_mourning and (eff_suit == Suit.WILD.value or eff_suit == Suit.SPADES.value):
                ex += 1
            if has_omen_unbridled and (eff_suit == Suit.WILD.value or eff_suit == Suit.CLUBS.value):
                ex += 1
            if has_omen_order and (eff_suit == Suit.WILD.value or eff_suit == Suit.DIAMONDS.value):
                ex += 1
            if has_omen_sincerity and (eff_suit == Suit.WILD.value or eff_suit == Suit.HEARTS.value):
                ex += 1
        return gain, new_kings_used, ex

    def _cross_round_ev_bonus(h_cnt: int, sevens_cnt: int) -> float:
        bonus = 0.0
        if has_all_souls and h_cnt >= 4:
            bonus += ALL_SOULS_BASE_EV_BONUS + ALL_SOULS_PER_CARD_EV_BONUS * (h_cnt - 4)
        if has_gift_of_7 and sevens_cnt > 0:
            if sevens_cnt == 1:
                bonus += GIFT_OF_7_SINGLE_EV_BONUS
            else:
                bonus += GIFT_OF_7_MULTI_BASE_EV_BONUS + GIFT_OF_7_MULTI_PER_CARD_EV_BONUS * sevens_cnt
        return bonus

    def _apply_keep_draw(
        h_sum: int,
        n_aces: int,
        h_cnt: int,
        cur_lim: int,
        dyn_extra: int,
        fl_state: str,
        p_only: bool,
        kings_used: int,
        jqk_m: int,
        suit_m: int,
        sevens_cnt: int,
        rank_m: int,
        last_suit: str,
        port_cnt: int,
        fifo: Tuple[Tuple[str, str], ...],
        sig: Tuple[int, bool, bool, bool, int, str, str, str, bool, int],
        override_ench: Optional[str] = None,
        sig_idx: int = -1,
    ) -> Tuple[
        int,
        int,
        int,
        int,
        int,
        str,
        bool,
        int,
        int,
        int,
        int,
        int,
        str,
        int,
        Tuple[Tuple[str, str], ...],
        int,
        str,
        int,
        int,
        bool,
    ]:
        """执行一次抽牌保留后的状态转移，返回新状态、最新点数、生效咒符及回溯弃置用参数。"""
        val, is_ace, is_big, is_port, jqk_bit, s_key, card_ench, rank_str, is_seven, rank_bit = sig
        eff_ench = override_ench or card_ench
        eff_suit = Suit.WILD.value if eff_ench == "wild" else s_key

        if use_fifo:
            keep_fifo_suit = has_cluster or has_parade_float
            fifo_suit = eff_suit if keep_fifo_suit else "ANY"
            new_fifo = (fifo + ((rank_str, fifo_suit),))[-DISARMAMENT_HAND_LIMIT:]
            nh = sum(
                0
                if r == "A"
                else (rank_base_value(r) + (10 if (has_goliath and r in NUMBER_RANKS_2_TO_10) else 0))
                for r, _ in new_fifo
            )
            na = sum(1 for r, _ in new_fifo if r == "A")
            new_h_cnt = len(new_fifo)
            new_p_only = all(r in ("J", "Q", "K") for r, _ in new_fifo) if has_kings else False
            new_fl = _flush_state_from_suits(tuple(s for _, s in new_fifo)) if has_cluster else fl_state
            new_suit_m = _suit_mask_from_suits(tuple(s for _, s in new_fifo)) if has_parade_float else 0
            new_sevens = sum(1 for r, _ in new_fifo if r == "7") if has_gift_of_7 else 0
            new_port_cnt = (
                min(2, sum(1 for r, _ in new_fifo if r in ("J", "Q", "K")))
                if has_royal_marriage
                else 0
            )
            if has_three_demon_kings:
                new_jqk = 7 if (new_h_cnt == 3 and {r for r, _ in new_fifo} == {"J", "Q", "K"}) else 0
            else:
                new_jqk = 0
        else:
            new_fifo = ()
            nh = h_sum + (0 if is_ace else val)
            na = n_aces + (1 if is_ace else 0)
            new_h_cnt = h_cnt + 1
            new_p_only = (p_only and is_port) if h_cnt > 0 else is_port
            new_fl = _advance_flush_state(fl_state, eff_suit) if has_cluster else fl_state
            new_suit_m = (suit_m | _SUIT_BIT.get(eff_suit, 0)) if has_parade_float else 0
            new_sevens = (sevens_cnt + (1 if is_seven else 0)) if has_gift_of_7 else 0
            new_port_cnt = min(2, port_cnt + (1 if is_port else 0)) if has_royal_marriage else 0
            new_jqk = _advance_jqk_mask(jqk_m, jqk_bit) if has_three_demon_kings else 0

        if sig_idx >= 0 and override_ench is None:
            lim_gain = sig_fixed_lim[sig_idx]
            draw_lim_gain = sig_draw_lim[sig_idx]
            extra_gain = sig_fixed_extra[sig_idx]
            new_kings_used = kings_used
            if has_kings and new_p_only and new_kings_used < 3:
                lim_gain += 3
                new_kings_used += 1
        else:
            lim_gain, new_kings_used, extra_gain = _calc_limit_gain(
                is_big, new_p_only, kings_used, eff_suit, eff_ench
            )
            draw_lim_gain = lim_gain - (KINGDOM_LIMIT_BONUS if eff_ench == "kingdom" else 0) - (
                3 if (new_kings_used > kings_used) else 0
            )

        # 双生：同点数+1额，新点数+1限
        new_rank_m = rank_m
        if has_twins and rank_bit:
            if rank_m & rank_bit:
                extra_gain += 1
            else:
                lim_gain += 1
                draw_lim_gain += 1
                new_rank_m = rank_m | rank_bit

        # 积累：连续同花色+1额+1金
        new_last_suit = last_suit
        acc_gold_hit = False
        if has_accumulate_suit:
            if last_suit and (eff_suit == Suit.WILD.value or eff_suit == last_suit):
                extra_gain += 1
                acc_gold_hit = True
            if eff_suit == Suit.WILD.value and last_suit:
                new_last_suit = last_suit
            elif eff_suit not in ("ANY", ""):
                new_last_suit = eff_suit

        new_lim = max(1, cur_lim + lim_gain)
        disc_lim = max(1, cur_lim + draw_lim_gain)
        new_dyn_extra = dyn_extra + extra_gain
        new_score = _compute_hand_totals(nh, na, new_lim)
        return (
            nh,
            na,
            new_h_cnt,
            new_lim,
            new_dyn_extra,
            new_fl,
            new_p_only,
            new_kings_used,
            new_jqk,
            new_suit_m,
            new_sevens,
            new_rank_m,
            new_last_suit,
            new_port_cnt,
            new_fifo,
            new_score,
            eff_ench,
            disc_lim,
            new_dyn_extra,
            acc_gold_hit,
        )

    # Immediate 1-step outcomes for every signature bucket (also used for calibration & breakdown)
    sig_busts: List[bool] = []
    imm_bust_count = 0
    imm_revive_survive_count = 0
    imm_revive_bust_count = 0
    for i, sig in enumerate(sig_keys):
        cnt = init_counts[i]
        (
            _nh,
            _na,
            _nc,
            n_lim,
            _ndex,
            _nfl,
            _np,
            _nku,
            _nj,
            _nsm,
            _n7,
            _nrm,
            _nls,
            _npc,
            _nf,
            n_score,
            eff_ench,
            _dlim,
            _ddex,
            _ag,
        ) = _apply_keep_draw(
            hard_sum,
            aces,
            hand_count,
            limit,
            0,
            flush_state,
            portrait_only,
            init_kings_used,
            jqk_mask,
            init_suit_mask,
            init_sevens_cnt,
            init_rank_mask,
            init_last_suit,
            init_port_cnt,
            init_fifo,
            sig,
            override_ench=next_ench,
        )
        saved_by_rewind = (n_score > n_lim) and (eff_ench == "rewind")
        saved_by_tyrant = (
            (n_score > n_lim)
            and (not saved_by_rewind)
            and has_tyrant
            and ((n_score - n_lim) >= 9)
            and (n_score <= n_lim + 10)
        )
        saved_by_elegy = (
            (n_score > n_lim)
            and (not saved_by_rewind)
            and (not saved_by_tyrant)
            and has_elegy7
            and (n_score <= 24)
        )
        saved_by_knot = (
            (n_score > n_lim)
            and (not saved_by_rewind)
            and (not saved_by_tyrant)
            and (not saved_by_elegy)
            and has_fate_knot
        )
        saved_by_revive_only = (
            (n_score > n_lim)
            and (not saved_by_rewind)
            and (not saved_by_tyrant)
            and (not saved_by_elegy)
            and (not saved_by_knot)
            and has_revive_avail
            and (
                (n_score <= n_lim + 2)
                or (has_tyrant and ((n_score - n_lim) >= 9) and (n_score <= n_lim + 12))
            )
        )
        # 官服实机逐帧确认：同时持有命结与复生时，只要抽牌超原上限（含仅超 1~2 点），两者必然同步发动
        saved_by_revive = saved_by_revive_only or (saved_by_knot and has_revive_avail)
        busted = (n_score > n_lim) and not (
            saved_by_rewind or saved_by_tyrant or saved_by_elegy or saved_by_knot or saved_by_revive
        )
        sig_busts.append(busted)
        if i in root_index_set:
            if busted:
                imm_bust_count += cnt
                if has_revive_avail:
                    imm_revive_bust_count += cnt
            elif saved_by_revive:
                imm_revive_survive_count += cnt

    raw_bust_prob = imm_bust_count / root_total
    # 官方内置爆牌率忽略歌莉娅/虚张/惊惧/夺城/双生/防爆等祝福与附魔，持有此类修正时绝不被官方朴素爆牌率覆写！
    has_bust_modifier = (
        has_goliath
        or has_bluff_high
        or has_dread_limit
        or has_siege
        or has_twins
        or has_crimson
        or has_dark_humor
        or has_grow_strong
        or has_kings
        or has_tyrant
        or has_elegy7
        or has_fate_knot
        or has_revive_avail
        or (next_ench in ("rewind", "kingdom"))
    )
    bust_cal_active = (
        (not deck_exact)
        and (not has_bust_modifier)
        and (state.builtin_bust_rate_ocr is not None)
        and (0.0 <= state.builtin_bust_rate_ocr <= 1.0)
        and (0.0 < raw_bust_prob < 1.0)
    )
    if bust_cal_active:
        target_bust = float(state.builtin_bust_rate_ocr)  # type: ignore[arg-type]
        bust_scale = target_bust / raw_bust_prob
        safe_scale = (1.0 - target_bust) / (1.0 - raw_bust_prob)
        root_probs = [0.0] * len(sig_keys)
        for i in root_indices:
            root_probs[i] = (init_counts[i] / root_total) * (
                bust_scale if sig_busts[i] else safe_scale
            )
        single_step_bust_prob = target_bust
    else:
        bust_scale = 1.0
        safe_scale = 1.0
        root_probs = [0.0] * len(sig_keys)
        for i in root_indices:
            root_probs[i] = init_counts[i] / root_total
        single_step_bust_prob = raw_bust_prob

    if enlist_active_now:
        if deck_exact and not bust_cal_active:
            immediate_bust_prob = (comb(imm_bust_count, 3) / comb(total_rem, 3)) if imm_bust_count >= 3 else 0.0
        else:
            immediate_bust_prob = single_step_bust_prob ** 3
    else:
        immediate_bust_prob = single_step_bust_prob

    # 复生三态精确概率（安全 / 复生不死 / 复生爆牌，考虑 A-11 与全部祝福）
    revive_safe_prob: Optional[float] = None
    revive_survive_prob: Optional[float] = None
    revive_bust_prob: Optional[float] = None
    if has_revive_avail and root_total > 0:
        imm_safe_count = max(0, root_total - imm_revive_survive_count - imm_revive_bust_count)
        if enlist_active_now:
            if deck_exact and not bust_cal_active and total_rem >= 3:
                non_safe_cnt = root_total - imm_safe_count
                p_no_safe = (comb(non_safe_cnt, 3) / comb(total_rem, 3)) if non_safe_cnt >= 3 else 0.0
                revive_safe_prob = max(0.0, min(1.0, 1.0 - p_no_safe))
                revive_bust_prob = max(0.0, min(1.0, immediate_bust_prob))
                revive_survive_prob = max(0.0, 1.0 - revive_safe_prob - revive_bust_prob)
            else:
                p_safe_1 = imm_safe_count / root_total
                revive_safe_prob = max(0.0, min(1.0, 1.0 - ((1.0 - p_safe_1) ** 3)))
                revive_bust_prob = max(0.0, min(1.0, immediate_bust_prob))
                revive_survive_prob = max(0.0, 1.0 - revive_safe_prob - revive_bust_prob)
        else:
            revive_safe_prob = imm_safe_count / root_total
            revive_survive_prob = imm_revive_survive_count / root_total
            revive_bust_prob = imm_revive_bust_count / root_total

    # Immediate 1-step breakdown for display
    if root_filter_kind == "plain":
        breakdown_cards = [
            c
            for c in rem_cards
            if ((c.enchantment or "").strip().lower() not in ("rewind", "gold", "wild", "kingdom"))
        ]
    elif root_filter_kind is not None:
        breakdown_cards = [
            c
            for c in rem_cards
            if ((c.enchantment or "").strip().lower() == root_filter_kind)
        ]
    else:
        breakdown_cards = rem_cards
    label_counter: Dict[str, Tuple[Card, int]] = {}
    for c in breakdown_cards:
        lbl = c.short_str() if (need_suit_display or deck_exact or c.enchantment) else c.rank
        if lbl in label_counter:
            label_counter[lbl] = (label_counter[lbl][0], label_counter[lbl][1] + 1)
        else:
            label_counter[lbl] = (c, 1)

    breakdown: List[DrawOutcomeDetail] = []
    next_limit_min: Optional[int] = None
    next_limit_max: Optional[int] = None
    for lbl, (sample_card, cnt) in sorted(label_counter.items(), key=lambda kv: (kv[1][0].base_value, kv[0])):
        sig = card_sig(sample_card)
        (
            _nh,
            _na,
            n_cnt,
            n_lim,
            n_dex,
            n_flush,
            _np,
            _nku,
            n_jqk,
            n_suit_m,
            _n7,
            _nrm,
            _nls,
            n_pcnt,
            _nfifo,
            n_score,
            eff_ench,
            d_lim,
            d_dex,
            _ag,
        ) = _apply_keep_draw(
            hard_sum,
            aces,
            hand_count,
            limit,
            0,
            flush_state,
            portrait_only,
            init_kings_used,
            jqk_mask,
            init_suit_mask,
            init_sevens_cnt,
            init_rank_mask,
            init_last_suit,
            init_port_cnt,
            init_fifo,
            sig,
            override_ench=next_ench,
        )
        if next_limit_min is None or n_lim < next_limit_min:
            next_limit_min = n_lim
        if next_limit_max is None or n_lim > next_limit_max:
            next_limit_max = n_lim
        saved_by_rewind = (n_score > n_lim) and (eff_ench == "rewind")
        saved_by_tyrant = (
            (n_score > n_lim)
            and (not saved_by_rewind)
            and has_tyrant
            and ((n_score - n_lim) >= 9)
            and (n_score <= n_lim + 10)
        )
        saved_by_elegy = (
            (n_score > n_lim)
            and (not saved_by_rewind)
            and (not saved_by_tyrant)
            and has_elegy7
            and (n_score <= 24)
        )
        saved_by_knot = (
            (n_score > n_lim)
            and (not saved_by_rewind)
            and (not saved_by_tyrant)
            and (not saved_by_elegy)
            and has_fate_knot
        )
        saved_by_revive_only = (
            (n_score > n_lim)
            and (not saved_by_rewind)
            and (not saved_by_tyrant)
            and (not saved_by_elegy)
            and (not saved_by_knot)
            and has_revive_avail
            and (
                (n_score <= n_lim + 2)
                or (has_tyrant and ((n_score - n_lim) >= 9) and (n_score <= n_lim + 12))
            )
        )
        saved_by_revive = saved_by_revive_only or (saved_by_knot and has_revive_avail)
        busted = (n_score > n_lim) and not (
            saved_by_rewind or saved_by_tyrant or saved_by_elegy or saved_by_knot or saved_by_revive
        )
        if saved_by_rewind:
            eff_lim = d_lim
        elif saved_by_tyrant:
            eff_lim = n_lim + 10
        elif saved_by_knot and has_revive_avail:
            eff_lim = n_lim + 2
        elif saved_by_revive_only:
            eff_lim = n_lim + (12 if (has_tyrant and (n_score - n_lim) >= 9) else 2)
        else:
            eff_lim = n_lim

        if busted:
            disp_score = n_score
            settled = 0
        elif saved_by_rewind:
            disp_score = current_score
            settled = _settled(current_score, eff_lim, d_dex, flush_state, hand_count, jqk_mask, init_suit_mask, init_port_cnt)
        elif saved_by_knot:
            # 官服实机逐帧确认：先复生上限+2（eff_lim），再命结按新上限算溢出 max(0, n_score - eff_lim)（如 53 vs 51 -> 0/53）
            disp_score = max(0, n_score - eff_lim)
            settled = _settled(disp_score, eff_lim, n_dex, n_flush, n_cnt, 0, n_suit_m, n_pcnt)
        elif saved_by_elegy:
            disp_score = 21
            settled = _settled(21, eff_lim, n_dex, n_flush, n_cnt, 0, n_suit_m, n_pcnt)
        else:
            disp_score = n_score
            settled = _settled(n_score, eff_lim, n_dex, n_flush, n_cnt, n_jqk, n_suit_m, n_pcnt)

        prob_lbl = (cnt / root_total) * (bust_scale if busted else safe_scale)
        breakdown.append(
            DrawOutcomeDetail(
                card_label=lbl,
                count=cnt,
                prob=prob_lbl,
                new_score=disp_score,
                busted=busted,
                new_limit=eff_lim,
                settled_if_stand=settled,
                saved_by_revive=saved_by_revive,
            )
        )

    # Adaptive smooth depth cap: keep reachable states bounded (< 15k) so solve_turn stays < 30ms-150ms
    num_buckets = max(1, len(sig_keys))
    d_cap = min(12, total_rem) if use_fifo else min(12, total_rem, MAX_HAND_SIZE - hand_count)
    d_min = min(2, d_cap)
    node_budget = 4500 if (use_fifo or has_enlist_check) else 9000
    max_depth = d_cap
    while max_depth > d_min and _estimate_search_nodes(max_depth, num_buckets, total_rem, use_fifo) > node_budget:
        max_depth -= 1

    revive_bust_ev = REVIVE_BUST_EV_BONUS if (has_revive_avail and state.hp_carrot > state.failure_penalty and not guaranteed_win) else 0.0
    stand_ev_val = float(stand_final) + _cross_round_ev_bonus(hand_count, init_sevens_cnt)

    # Precompute maximum non-kings single-draw limit/extra gain for fast upper-bound pruning in best_beat_prob
    max_other_lim_gain = max(0, max(sig_fixed_lim, default=0) + (1 if has_twins else 0))
    max_per_draw_extra = (
        max(sig_fixed_extra, default=0)
        + (1 if has_twins else 0)
        + (1 if has_accumulate_suit else 0)
    )

    @lru_cache(maxsize=65536)
    def best_ev(
        h_sum: int,
        n_aces: int,
        h_cnt: int,
        cur_lim: int,
        dyn_extra: int,
        fl_state: str,
        p_only: bool,
        kings_used: int,
        knot_avail: bool,
        elegy_avail: bool,
        tyrant_avail: bool,
        jqk_m: int,
        suit_m: int,
        sevens_cnt: int,
        rank_m: int,
        last_suit: str,
        port_cnt: int,
        fifo: Tuple[Tuple[str, str], ...],
        counts: Tuple[int, ...],
    ) -> float:
        score = _compute_hand_totals(h_sum, n_aces, cur_lim)
        if score > cur_lim:
            return revive_bust_ev
        settled_now = _settled(score, cur_lim, dyn_extra, fl_state, h_cnt, jqk_m, suit_m, port_cnt)
        stand_val = float(settled_now) + _cross_round_ev_bonus(h_cnt, sevens_cnt)
        rem_total = sum(counts)
        cards_drawn = total_rem - rem_total
        depth_left = max_depth - cards_drawn
        if rem_total == 0 or (not use_fifo and h_cnt >= MAX_HAND_SIZE) or depth_left <= 0:
            return stand_val

        eff_rem = effective_deck_count - cards_drawn
        enlist_here = has_enlist_check and (eff_rem >= 12) and (rem_total >= 3 if deck_exact else rem_total >= 1)

        branch_outcomes_exact: List[Tuple[float, int]] = []
        branch_outcomes_prob: List[Tuple[float, float]] = []
        draw_ev = 0.0

        for i, cnt in enumerate(counts):
            if cnt == 0:
                continue
            sig = sig_keys[i]
            (
                nh,
                na,
                new_h_cnt,
                new_lim,
                new_dex,
                new_fl,
                new_p_only,
                new_kings_used,
                new_jqk,
                new_suit_m,
                new_sevens,
                new_rank_m,
                new_last_suit,
                new_port_cnt,
                new_fifo,
                new_score,
                eff_ench,
                disc_lim,
                disc_dex,
                acc_gold_hit,
            ) = _apply_keep_draw(
                h_sum,
                n_aces,
                h_cnt,
                cur_lim,
                dyn_extra,
                fl_state,
                p_only,
                kings_used,
                jqk_m,
                suit_m,
                sevens_cnt,
                rank_m,
                last_suit,
                port_cnt,
                fifo,
                sig,
                sig_idx=i,
            )
            new_counts = counts[:i] + (cnt - 1,) + counts[i + 1 :]
            gold_bonus = (GOLD_ENCHANT_EV_BONUS if eff_ench == "gold" else 0.0) + (
                ACCUMULATE_GOLD_EV_BONUS if acc_gold_hit else 0.0
            )

            if new_score > new_lim:
                if eff_ench == "rewind":
                    sub_ev = best_ev(
                        h_sum,
                        n_aces,
                        h_cnt,
                        disc_lim,
                        disc_dex,
                        fl_state,
                        p_only,
                        kings_used,
                        knot_avail,
                        elegy_avail,
                        tyrant_avail,
                        jqk_m,
                        suit_m,
                        sevens_cnt,
                        rank_m,
                        new_last_suit,
                        port_cnt,
                        fifo,
                        new_counts,
                    )
                elif tyrant_avail and (new_score - new_lim) >= 9 and new_score <= new_lim + 10:
                    sub_ev = best_ev(
                        nh,
                        na,
                        new_h_cnt,
                        new_lim + 10,
                        new_dex,
                        new_fl,
                        new_p_only,
                        new_kings_used,
                        knot_avail,
                        elegy_avail,
                        False,
                        new_jqk,
                        new_suit_m,
                        new_sevens,
                        new_rank_m,
                        new_last_suit,
                        new_port_cnt,
                        new_fifo,
                        new_counts,
                    )
                elif elegy_avail and new_score <= 24:
                    if use_fifo:
                        s21 = _settled(21, new_lim, new_dex, new_fl, new_h_cnt, 0, new_suit_m, new_port_cnt)
                        sub_ev = float(s21) + _cross_round_ev_bonus(new_h_cnt, new_sevens)
                    else:
                        sub_ev = best_ev(
                            21,
                            0,
                            new_h_cnt,
                            new_lim,
                            new_dex,
                            new_fl,
                            new_p_only,
                            new_kings_used,
                            knot_avail,
                            False,
                            tyrant_avail,
                            0,
                            new_suit_m,
                            new_sevens,
                            new_rank_m,
                            new_last_suit,
                            new_port_cnt,
                            (),
                            new_counts,
                        )
                elif knot_avail and (new_score - new_lim) <= (new_lim + (2 if has_revive_avail else 0)):
                    fk_score = new_score - new_lim
                    fk_lim = new_lim + (2 if (has_revive_avail and new_score > new_lim + 2) else 0)
                    fk_rev_bonus = 1.5 if (has_revive_avail and new_score > new_lim + 2) else 0.0
                    if use_fifo:
                        sfk = _settled(fk_score, fk_lim, new_dex, new_fl, new_h_cnt, 0, new_suit_m, new_port_cnt)
                        sub_ev = float(sfk) + _cross_round_ev_bonus(new_h_cnt, new_sevens) + fk_rev_bonus
                    else:
                        sub_ev = (
                            best_ev(
                                fk_score,
                                0,
                                new_h_cnt,
                                fk_lim,
                                new_dex,
                                new_fl,
                                new_p_only,
                                new_kings_used,
                                False,
                                elegy_avail,
                                tyrant_avail,
                                0,
                                new_suit_m,
                                new_sevens,
                                new_rank_m,
                                new_last_suit,
                                new_port_cnt,
                                (),
                                new_counts,
                            )
                            + fk_rev_bonus
                        )
                elif has_revive_avail and (
                    (new_score <= new_lim + 2)
                    or (tyrant_avail and (new_score - new_lim) >= 9 and new_score <= new_lim + 12)
                ):
                    rev_lim = new_lim + (12 if (tyrant_avail and (new_score - new_lim) >= 9) else 2)
                    s_rev = _settled(
                        new_score, rev_lim, new_dex, new_fl, new_h_cnt, new_jqk, new_suit_m, new_port_cnt
                    )
                    sub_ev = float(s_rev) + _cross_round_ev_bonus(new_h_cnt, new_sevens) + 1.5
                else:
                    sub_ev = revive_bust_ev
            else:
                keep_ev = best_ev(
                    nh,
                    na,
                    new_h_cnt,
                    new_lim,
                    new_dex,
                    new_fl,
                    new_p_only,
                    new_kings_used,
                    knot_avail,
                    elegy_avail,
                    tyrant_avail,
                    new_jqk,
                    new_suit_m,
                    new_sevens,
                    new_rank_m,
                    new_last_suit,
                    new_port_cnt,
                    new_fifo,
                    new_counts,
                )
                if eff_ench == "rewind":
                    discard_ev = best_ev(
                        h_sum,
                        n_aces,
                        h_cnt,
                        disc_lim,
                        disc_dex,
                        fl_state,
                        p_only,
                        kings_used,
                        knot_avail,
                        elegy_avail,
                        tyrant_avail,
                        jqk_m,
                        suit_m,
                        sevens_cnt,
                        rank_m,
                        new_last_suit,
                        port_cnt,
                        fifo,
                        new_counts,
                    )
                    sub_ev = max(keep_ev, discard_ev)
                else:
                    sub_ev = keep_ev

            val_i = sub_ev + gold_bonus
            if enlist_here:
                if deck_exact:
                    branch_outcomes_exact.append((val_i, cnt))
                else:
                    branch_outcomes_prob.append((val_i, cnt / rem_total))
            else:
                draw_ev += (cnt / rem_total) * val_i

        if enlist_here:
            if deck_exact:
                draw_ev = _order_stats_expectation_exact(branch_outcomes_exact, rem_total, comb3_tbl)
            else:
                draw_ev = _order_stats_expectation_prob(branch_outcomes_prob)

        return max(stand_val, draw_ev)

    # Compute EV of choosing DRAW right now (applying next_card_enchantment to this immediate draw)
    root_ev_exact: List[Tuple[float, int]] = []
    root_ev_prob: List[Tuple[float, float]] = []
    draw_ev_now = 0.0

    for i in root_indices:
        cnt = init_counts[i]
        if cnt == 0:
            continue
        sig = sig_keys[i]
        (
            nh,
            na,
            new_h_cnt,
            new_lim,
            new_dex,
            new_fl,
            new_p_only,
            new_kings_used,
            new_jqk,
            new_suit_m,
            new_sevens,
            new_rank_m,
            new_last_suit,
            new_port_cnt,
            new_fifo,
            new_score,
            eff_ench,
            disc_lim,
            disc_dex,
            acc_gold_hit,
        ) = _apply_keep_draw(
            hard_sum,
            aces,
            hand_count,
            limit,
            0,
            flush_state,
            portrait_only,
            init_kings_used,
            jqk_mask,
            init_suit_mask,
            init_sevens_cnt,
            init_rank_mask,
            init_last_suit,
            init_port_cnt,
            init_fifo,
            sig,
            override_ench=next_ench,
        )
        new_counts = init_counts[:i] + (cnt - 1,) + init_counts[i + 1 :]
        gold_bonus = (GOLD_ENCHANT_EV_BONUS if eff_ench == "gold" else 0.0) + (
            ACCUMULATE_GOLD_EV_BONUS if acc_gold_hit else 0.0
        )

        if new_score > new_lim:
            if eff_ench == "rewind":
                sub = best_ev(
                    hard_sum,
                    aces,
                    hand_count,
                    disc_lim,
                    disc_dex,
                    flush_state,
                    portrait_only,
                    init_kings_used,
                    has_fate_knot,
                    has_elegy7,
                    has_tyrant,
                    jqk_mask,
                    init_suit_mask,
                    init_sevens_cnt,
                    init_rank_mask,
                    new_last_suit,
                    init_port_cnt,
                    init_fifo,
                    new_counts,
                )
            elif has_tyrant and (new_score - new_lim) >= 9 and new_score <= new_lim + 10:
                sub = best_ev(
                    nh,
                    na,
                    new_h_cnt,
                    new_lim + 10,
                    new_dex,
                    new_fl,
                    new_p_only,
                    new_kings_used,
                    has_fate_knot,
                    has_elegy7,
                    False,
                    new_jqk,
                    new_suit_m,
                    new_sevens,
                    new_rank_m,
                    new_last_suit,
                    new_port_cnt,
                    new_fifo,
                    new_counts,
                )
            elif has_elegy7 and new_score <= 24:
                if use_fifo:
                    s21 = _settled(21, new_lim, new_dex, new_fl, new_h_cnt, 0, new_suit_m, new_port_cnt)
                    sub = float(s21) + _cross_round_ev_bonus(new_h_cnt, new_sevens)
                else:
                    sub = best_ev(
                        21,
                        0,
                        new_h_cnt,
                        new_lim,
                        new_dex,
                        new_fl,
                        new_p_only,
                        new_kings_used,
                        has_fate_knot,
                        False,
                        has_tyrant,
                        0,
                        new_suit_m,
                        new_sevens,
                        new_rank_m,
                        new_last_suit,
                        new_port_cnt,
                        (),
                        new_counts,
                    )
            elif has_fate_knot and max(0, new_score - (new_lim + (2 if has_revive_avail else 0))) <= (new_lim + (2 if has_revive_avail else 0)):
                fk_lim = new_lim + (2 if has_revive_avail else 0)
                fk_score = max(0, new_score - fk_lim)
                fk_rev_bonus = 1.5 if has_revive_avail else 0.0
                if use_fifo:
                    sfk = _settled(fk_score, fk_lim, new_dex, new_fl, new_h_cnt, 0, new_suit_m, new_port_cnt)
                    sub = float(sfk) + _cross_round_ev_bonus(new_h_cnt, new_sevens) + fk_rev_bonus
                else:
                    sub = (
                        best_ev(
                            fk_score,
                            0,
                            new_h_cnt,
                            fk_lim,
                            new_dex,
                            new_fl,
                            new_p_only,
                            new_kings_used,
                            False,
                            has_elegy7,
                            has_tyrant,
                            0,
                            new_suit_m,
                            new_sevens,
                            new_rank_m,
                            new_last_suit,
                            new_port_cnt,
                            (),
                            new_counts,
                        )
                        + fk_rev_bonus
                    )
            elif has_revive_avail and (
                (new_score <= new_lim + 2)
                or (has_tyrant and (new_score - new_lim) >= 9 and new_score <= new_lim + 12)
            ):
                rev_lim = new_lim + (12 if (has_tyrant and (new_score - new_lim) >= 9) else 2)
                s_rev = _settled(
                    new_score, rev_lim, new_dex, new_fl, new_h_cnt, new_jqk, new_suit_m, new_port_cnt
                )
                sub = float(s_rev) + _cross_round_ev_bonus(new_h_cnt, new_sevens) + 1.5
            else:
                sub = revive_bust_ev
        else:
            keep_sub = best_ev(
                nh,
                na,
                new_h_cnt,
                new_lim,
                new_dex,
                new_fl,
                new_p_only,
                new_kings_used,
                has_fate_knot,
                has_elegy7,
                has_tyrant,
                new_jqk,
                new_suit_m,
                new_sevens,
                new_rank_m,
                new_last_suit,
                new_port_cnt,
                new_fifo,
                new_counts,
            )
            if eff_ench == "rewind":
                discard_sub = best_ev(
                    hard_sum,
                    aces,
                    hand_count,
                    disc_lim,
                    disc_dex,
                    flush_state,
                    portrait_only,
                    init_kings_used,
                    has_fate_knot,
                    has_elegy7,
                    has_tyrant,
                    jqk_mask,
                    init_suit_mask,
                    init_sevens_cnt,
                    init_rank_mask,
                    new_last_suit,
                    init_port_cnt,
                    init_fifo,
                    new_counts,
                )
                sub = max(keep_sub, discard_sub)
            else:
                sub = keep_sub

        val_i = sub + gold_bonus
        if enlist_active_now:
            if deck_exact and not bust_cal_active:
                root_ev_exact.append((val_i, cnt))
            else:
                root_ev_prob.append((val_i, root_probs[i]))
        else:
            draw_ev_now += root_probs[i] * val_i

    if enlist_active_now:
        if deck_exact and not bust_cal_active:
            draw_ev_now = _order_stats_expectation_exact(root_ev_exact, root_total, comb3_tbl)
        else:
            draw_ev_now = _order_stats_expectation_prob(root_ev_prob)

    # Also compute probability of reaching >= max_opp if choosing DRAW now
    draw_beat_prob: Optional[float] = None
    stand_beats_visible: Optional[bool] = None
    if max_opp is not None:
        stand_beats_visible = stand_final >= max_opp
        target = max_opp

        # If all non-busted opponents are already decided and self already beats them, skip 2nd pass
        skip_beat_search = all_opps_decided_and_known and stand_beats_visible
        if not skip_beat_search:
            @lru_cache(maxsize=65536)
            def best_beat_prob(
                h_sum: int,
                n_aces: int,
                h_cnt: int,
                cur_lim: int,
                dyn_extra: int,
                fl_state: str,
                p_only: bool,
                kings_used: int,
                knot_avail: bool,
                elegy_avail: bool,
                tyrant_avail: bool,
                jqk_m: int,
                suit_m: int,
                rank_m: int,
                last_suit: str,
                port_cnt: int,
                fifo: Tuple[Tuple[str, str], ...],
                counts: Tuple[int, ...],
            ) -> float:
                score = _compute_hand_totals(h_sum, n_aces, cur_lim)
                if score > cur_lim:
                    return 0.0
                settled = _settled(score, cur_lim, dyn_extra, fl_state, h_cnt, jqk_m, suit_m, port_cnt)
                stand_p = 1.0 if settled >= target else 0.0
                if stand_p == 1.0:
                    return 1.0
                rem_total = sum(counts)
                cards_drawn = total_rem - rem_total
                depth_left = max_depth - cards_drawn
                if rem_total == 0 or (not use_fifo and h_cnt >= MAX_HAND_SIZE) or depth_left <= 0:
                    return stand_p

                # Reachability upper-bound pruning
                kings_rem = (3 - kings_used) * 3 if (has_kings and (use_fifo or p_only or h_cnt == 0)) else 0
                tyrant_rem = 10 if tyrant_avail else 0
                max_lim_possible = cur_lim + depth_left * max_other_lim_gain + kings_rem + tyrant_rem
                max_single_card = 20 if has_goliath else 11
                if use_fifo:
                    max_raw = min(DISARMAMENT_HAND_LIMIT * max_single_card, max_lim_possible)
                else:
                    max_steps = min(depth_left, MAX_HAND_SIZE - h_cnt)
                    max_raw = min(score + max_steps * max_single_card, max_lim_possible)
                if elegy_avail and max_lim_possible >= 21:
                    max_raw = max(max_raw, 21)
                max_h_end = DISARMAMENT_HAND_LIMIT if use_fifo else min(MAX_HAND_SIZE, h_cnt + depth_left)
                max_extra = (
                    base_extra
                    + dyn_extra
                    + depth_left * max_per_draw_extra
                    + (6 if (has_cluster and (use_fifo or fl_state not in ("BROKEN", "UNKNOWN"))) else 0)
                    + (4 if has_parade_float else 0)
                    + ((deck_total_count // 5) * 2 if has_full_roster else 0)
                    + (deck_total_count // 3 if has_attrition else 0)
                    + ((max_h_end // 5) * 2 if has_crowd_gather else 0)
                    + (3 if has_royal_marriage else 0)
                    + (10 if (has_last_place_gold and max_h_end >= MAX_HAND_SIZE) else 0)
                    + (3 if has_inflation else 0)
                )
                max_possible = max_raw + max_extra
                if has_lib7 and max_raw >= 21:
                    max_possible = max(max_possible, (21 + max_extra) * 2)
                if has_three_demon_kings and (use_fifo or (jqk_m >= 0 and h_cnt < 3)) and max_lim_possible >= 30:
                    max_possible = max(max_possible, 66 + max_extra)
                if max_possible < target:
                    return 0.0

                eff_rem = effective_deck_count - cards_drawn
                enlist_here = has_enlist_check and (eff_rem >= 12) and (rem_total >= 3 if deck_exact else rem_total >= 1)

                branch_p_exact: List[Tuple[float, int]] = []
                branch_p_prob: List[Tuple[float, float]] = []
                p_draw = 0.0

                for i, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    sig = sig_keys[i]
                    (
                        nh,
                        na,
                        new_h_cnt,
                        new_lim,
                        new_dex,
                        new_fl,
                        new_p_only,
                        new_kings_used,
                        new_jqk,
                        new_suit_m,
                        _n7,
                        new_rank_m,
                        new_last_suit,
                        new_port_cnt,
                        new_fifo,
                        new_score,
                        eff_ench,
                        disc_lim,
                        disc_dex,
                        _ag,
                    ) = _apply_keep_draw(
                        h_sum,
                        n_aces,
                        h_cnt,
                        cur_lim,
                        dyn_extra,
                        fl_state,
                        p_only,
                        kings_used,
                        jqk_m,
                        suit_m,
                        0,
                        rank_m,
                        last_suit,
                        port_cnt,
                        fifo,
                        sig,
                        sig_idx=i,
                    )
                    new_counts = counts[:i] + (cnt - 1,) + counts[i + 1 :]
                    if new_score > new_lim:
                        if eff_ench == "rewind":
                            sub_p = best_beat_prob(
                                h_sum,
                                n_aces,
                                h_cnt,
                                disc_lim,
                                disc_dex,
                                fl_state,
                                p_only,
                                kings_used,
                                knot_avail,
                                elegy_avail,
                                tyrant_avail,
                                jqk_m,
                                suit_m,
                                rank_m,
                                new_last_suit,
                                port_cnt,
                                fifo,
                                new_counts,
                            )
                        elif tyrant_avail and (new_score - new_lim) >= 9 and new_score <= new_lim + 10:
                            sub_p = best_beat_prob(
                                nh,
                                na,
                                new_h_cnt,
                                new_lim + 10,
                                new_dex,
                                new_fl,
                                new_p_only,
                                new_kings_used,
                                knot_avail,
                                elegy_avail,
                                False,
                                new_jqk,
                                new_suit_m,
                                new_rank_m,
                                new_last_suit,
                                new_port_cnt,
                                new_fifo,
                                new_counts,
                            )
                        elif elegy_avail and new_score <= 24:
                            if use_fifo:
                                s21 = _settled(21, new_lim, new_dex, new_fl, new_h_cnt, 0, new_suit_m, new_port_cnt)
                                sub_p = 1.0 if s21 >= target else 0.0
                            else:
                                sub_p = best_beat_prob(
                                    21,
                                    0,
                                    new_h_cnt,
                                    new_lim,
                                    new_dex,
                                    new_fl,
                                    new_p_only,
                                    new_kings_used,
                                    knot_avail,
                                    False,
                                    tyrant_avail,
                                    0,
                                    new_suit_m,
                                    new_rank_m,
                                    new_last_suit,
                                    new_port_cnt,
                                    (),
                                    new_counts,
                                )
                        elif knot_avail and (new_score - new_lim) <= new_lim:
                            fk_score = new_score - new_lim
                            if use_fifo:
                                sfk = _settled(fk_score, new_lim, new_dex, new_fl, new_h_cnt, 0, new_suit_m, new_port_cnt)
                                sub_p = 1.0 if sfk >= target else 0.0
                            else:
                                sub_p = best_beat_prob(
                                    fk_score,
                                    0,
                                    new_h_cnt,
                                    new_lim,
                                    new_dex,
                                    new_fl,
                                    new_p_only,
                                    new_kings_used,
                                    False,
                                    elegy_avail,
                                    tyrant_avail,
                                    0,
                                    new_suit_m,
                                    new_rank_m,
                                    new_last_suit,
                                    new_port_cnt,
                                    (),
                                    new_counts,
                                )
                        elif has_revive_avail and (
                            (new_score <= new_lim + 2)
                            or (tyrant_avail and (new_score - new_lim) >= 9 and new_score <= new_lim + 12)
                        ):
                            rev_lim = new_lim + (12 if (tyrant_avail and (new_score - new_lim) >= 9) else 2)
                            s_rev = _settled(
                                new_score, rev_lim, new_dex, new_fl, new_h_cnt, new_jqk, new_suit_m, new_port_cnt
                            )
                            sub_p = 1.0 if s_rev >= target else 0.0
                        else:
                            sub_p = 0.0
                    else:
                        keep_p = best_beat_prob(
                            nh,
                            na,
                            new_h_cnt,
                            new_lim,
                            new_dex,
                            new_fl,
                            new_p_only,
                            new_kings_used,
                            knot_avail,
                            elegy_avail,
                            tyrant_avail,
                            new_jqk,
                            new_suit_m,
                            new_rank_m,
                            new_last_suit,
                            new_port_cnt,
                            new_fifo,
                            new_counts,
                        )
                        if eff_ench == "rewind":
                            disc_p = best_beat_prob(
                                h_sum,
                                n_aces,
                                h_cnt,
                                disc_lim,
                                disc_dex,
                                fl_state,
                                p_only,
                                kings_used,
                                knot_avail,
                                elegy_avail,
                                tyrant_avail,
                                jqk_m,
                                suit_m,
                                rank_m,
                                new_last_suit,
                                port_cnt,
                                fifo,
                                new_counts,
                            )
                            sub_p = max(keep_p, disc_p)
                        else:
                            sub_p = keep_p

                    if enlist_here:
                        if deck_exact:
                            branch_p_exact.append((sub_p, cnt))
                        else:
                            branch_p_prob.append((sub_p, cnt / rem_total))
                    else:
                        p_draw += (cnt / rem_total) * sub_p

                if enlist_here:
                    if deck_exact:
                        p_draw = _order_stats_expectation_exact(branch_p_exact, rem_total, comb3_tbl)
                    else:
                        p_draw = _order_stats_expectation_prob(branch_p_prob)

                return max(stand_p, p_draw)

            root_p_exact: List[Tuple[float, int]] = []
            root_p_prob: List[Tuple[float, float]] = []
            p_now = 0.0

            for i in root_indices:
                cnt = init_counts[i]
                if cnt == 0:
                    continue
                sig = sig_keys[i]
                (
                    nh,
                    na,
                    new_h_cnt,
                    new_lim,
                    new_dex,
                    new_fl,
                    new_p_only,
                    new_kings_used,
                    new_jqk,
                    new_suit_m,
                    _n7,
                    new_rank_m,
                    new_last_suit,
                    new_port_cnt,
                    new_fifo,
                    new_score,
                    eff_ench,
                    disc_lim,
                    disc_dex,
                    _ag,
                ) = _apply_keep_draw(
                    hard_sum,
                    aces,
                    hand_count,
                    limit,
                    0,
                    flush_state,
                    portrait_only,
                    init_kings_used,
                    jqk_mask,
                    init_suit_mask,
                    init_sevens_cnt,
                    init_rank_mask,
                    init_last_suit,
                    init_port_cnt,
                    init_fifo,
                    sig,
                    override_ench=next_ench,
                )
                new_counts = init_counts[:i] + (cnt - 1,) + init_counts[i + 1 :]
                if new_score > new_lim:
                    if eff_ench == "rewind":
                        sub_p = best_beat_prob(
                            hard_sum,
                            aces,
                            hand_count,
                            disc_lim,
                            disc_dex,
                            flush_state,
                            portrait_only,
                            init_kings_used,
                            has_fate_knot,
                            has_elegy7,
                            has_tyrant,
                            jqk_mask,
                            init_suit_mask,
                            init_rank_mask,
                            new_last_suit,
                            init_port_cnt,
                            init_fifo,
                            new_counts,
                        )
                    elif has_tyrant and (new_score - new_lim) >= 9 and new_score <= new_lim + 10:
                        sub_p = best_beat_prob(
                            nh,
                            na,
                            new_h_cnt,
                            new_lim + 10,
                            new_dex,
                            new_fl,
                            new_p_only,
                            new_kings_used,
                            has_fate_knot,
                            has_elegy7,
                            False,
                            new_jqk,
                            new_suit_m,
                            new_rank_m,
                            new_last_suit,
                            new_port_cnt,
                            new_fifo,
                            new_counts,
                        )
                    elif has_elegy7 and new_score <= 24:
                        if use_fifo:
                            s21 = _settled(21, new_lim, new_dex, new_fl, new_h_cnt, 0, new_suit_m, new_port_cnt)
                            sub_p = 1.0 if s21 >= target else 0.0
                        else:
                            sub_p = best_beat_prob(
                                21,
                                0,
                                new_h_cnt,
                                new_lim,
                                new_dex,
                                new_fl,
                                new_p_only,
                                new_kings_used,
                                has_fate_knot,
                                False,
                                has_tyrant,
                                0,
                                new_suit_m,
                                new_rank_m,
                                new_last_suit,
                                new_port_cnt,
                                (),
                                new_counts,
                            )
                    elif has_fate_knot and max(0, new_score - (new_lim + (2 if has_revive_avail else 0))) <= (new_lim + (2 if has_revive_avail else 0)):
                        fk_lim = new_lim + (2 if has_revive_avail else 0)
                        fk_score = max(0, new_score - fk_lim)
                        if use_fifo:
                            sfk = _settled(fk_score, fk_lim, new_dex, new_fl, new_h_cnt, 0, new_suit_m, new_port_cnt)
                            sub_p = 1.0 if sfk >= target else 0.0
                        else:
                            sub_p = best_beat_prob(
                                fk_score,
                                0,
                                new_h_cnt,
                                fk_lim,
                                new_dex,
                                new_fl,
                                new_p_only,
                                new_kings_used,
                                False,
                                has_elegy7,
                                has_tyrant,
                                0,
                                new_suit_m,
                                new_rank_m,
                                new_last_suit,
                                new_port_cnt,
                                (),
                                new_counts,
                            )
                    elif has_revive_avail and (
                        (new_score <= new_lim + 2)
                        or (has_tyrant and (new_score - new_lim) >= 9 and new_score <= new_lim + 12)
                    ):
                        rev_lim = new_lim + (12 if (has_tyrant and (new_score - new_lim) >= 9) else 2)
                        s_rev = _settled(
                            new_score, rev_lim, new_dex, new_fl, new_h_cnt, new_jqk, new_suit_m, new_port_cnt
                        )
                        sub_p = 1.0 if s_rev >= target else 0.0
                    else:
                        sub_p = 0.0
                else:
                    keep_p = best_beat_prob(
                        nh,
                        na,
                        new_h_cnt,
                        new_lim,
                        new_dex,
                        new_fl,
                        new_p_only,
                        new_kings_used,
                        has_fate_knot,
                        has_elegy7,
                        has_tyrant,
                        new_jqk,
                        new_suit_m,
                        new_rank_m,
                        new_last_suit,
                        new_port_cnt,
                        new_fifo,
                        new_counts,
                    )
                    if eff_ench == "rewind":
                        disc_p = best_beat_prob(
                            hard_sum,
                            aces,
                            hand_count,
                            disc_lim,
                            disc_dex,
                            flush_state,
                            portrait_only,
                            init_kings_used,
                            has_fate_knot,
                            has_elegy7,
                            has_tyrant,
                            jqk_mask,
                            init_suit_mask,
                            init_rank_mask,
                            new_last_suit,
                            init_port_cnt,
                            init_fifo,
                            new_counts,
                        )
                        sub_p = max(keep_p, disc_p)
                    else:
                        sub_p = keep_p

                if enlist_active_now:
                    if deck_exact and not bust_cal_active:
                        root_p_exact.append((sub_p, cnt))
                    else:
                        root_p_prob.append((sub_p, root_probs[i]))
                else:
                    p_now += root_probs[i] * sub_p

            if enlist_active_now:
                if deck_exact and not bust_cal_active:
                    draw_beat_prob = _order_stats_expectation_exact(root_p_exact, root_total, comb3_tbl)
                else:
                    draw_beat_prob = _order_stats_expectation_prob(root_p_prob)
            else:
                draw_beat_prob = p_now

    ev_delta = draw_ev_now - stand_ev_val

    # Check safe cross-round gains (used when already guaranteed win with 0% bust)
    has_gold_root = (root_filter_kind is None and next_ench == "gold") or any(
        sig_keys[i][6] == "gold" for i in root_indices if init_counts[i] > 0
    )
    has_all_souls_trigger = has_all_souls and (not use_fifo) and (hand_count == 3)
    has_gift7_gain = has_gift_of_7 and any(
        sig_keys[i][8] for i in root_indices if init_counts[i] > 0
    )
    has_grow_gold = has_grow_strong and any(
        (
            sig_keys[i][5] == Suit.WILD.value
            or (sig_keys[i][5].startswith("B") and sig_keys[i][5] != "B0")
            or sig_keys[i][5] == dom_suit
        )
        for i in root_indices
        if init_counts[i] > 0
    )
    has_kings_gold = (
        has_kings
        and (use_fifo or hand_count == 0 or portrait_only)
        and init_kings_used < 3
        and any(sig_keys[i][3] for i in root_indices if init_counts[i] > 0)
    )
    safe_cross_round_gain = (immediate_bust_prob == 0.0) and (
        has_gold_root
        or has_all_souls_trigger
        or has_gift7_gain
        or has_grow_gold
        or has_kings_gold
        or (next_ench == "rewind" and root_filter_kind in (None, "rewind"))
    )

    # Risk-aware EV and RISK_DRAW thresholds
    high_penalty_guard = (
        state.failure_penalty >= 3
        and immediate_bust_prob >= 0.20
        and (max_opp is None or stand_final >= max_opp - 2)
    )
    ev_threshold = 0.35 if high_penalty_guard else 0.05
    lethal_desperation = is_lethal and has_decided_ahead
    risk_beat_threshold = 0.05 if lethal_desperation else 0.35

    # Final decision synthesis
    if guaranteed_win and not safe_cross_round_gain:
        rec = "STAND"
        rec_cn = "稳赢停牌（对手已全部停牌/爆牌）"
        reason = (
            f"全桌对手已停牌/爆牌且己方 {stand_final} 点已锁定胜局，"
            f"直接停牌稳赢（绝不冒 {immediate_bust_prob*100:.1f}% 爆牌风险）。"
        )
    elif ev_delta > ev_threshold:
        rec = "DRAW"
        rec_cn = "强烈建议：抽牌" if immediate_bust_prob < 0.25 else "建议：抽牌（期望更高）"
        reason = (
            f"继续抽牌期望点数 {draw_ev_now:.2f} 高于停牌 {stand_final}（+{ev_delta:.2f}），"
            f"下次爆牌率 {immediate_bust_prob*100:.1f}%。"
        )
    elif (
        max_opp is not None
        and not stand_beats_visible
        and (
            ((draw_beat_prob or 0.0) > risk_beat_threshold)
            if lethal_desperation
            else ((draw_beat_prob or 0.0) >= risk_beat_threshold)
        )
    ):
        rec = "RISK_DRAW"
        rec_cn = "搏命建议：绝境抽牌" if lethal_desperation else "搏命建议：抽牌争第一"
        if lethal_desperation:
            reason = (
                f"斩杀危局（萝卜 {state.hp_carrot}≤惩罚 {state.failure_penalty}），"
                f"对手已停牌压制至 {max_opp} 点（停牌 {stand_final} 必扣血淘汰）；"
                f"抽牌仍有 {(draw_beat_prob or 0.0)*100:.1f}% 概率追平/反超，必须搏命！"
            )
        else:
            reason = (
                f"纯期望停牌更高（{stand_final} vs {draw_ev_now:.2f}），但对手明面已达 {max_opp} 点；"
                f"停牌必扣血，抽牌有 {(draw_beat_prob or 0.0)*100:.1f}% 概率追平/反超。"
            )
    else:
        rec = "STAND"
        rec_cn = "建议：停牌"
        if max_opp is not None and not stand_beats_visible:
            reason = (
                f"停牌期望 {stand_final} 高于抽牌 {draw_ev_now:.2f}（爆牌率 {immediate_bust_prob*100:.1f}%）；"
                f"虽落后对手明面 {max_opp}，但抽牌追平率仅 {(draw_beat_prob or 0)*100:.1f}%，建议稳妥保底。"
            )
        elif high_penalty_guard and ev_delta > 0.05:
            reason = (
                f"当前失败惩罚×{state.failure_penalty}且已占优势，抽牌爆牌率 {immediate_bust_prob*100:.1f}% "
                f"（期望差仅 +{ev_delta:.2f}），稳妥停牌锁定 {stand_final} 点防高罚爆牌。"
            )
        else:
            reason = (
                f"停牌锁定 {stand_final} 点优于继续抽牌期望 {draw_ev_now:.2f}，"
                f"再抽爆牌率达 {immediate_bust_prob*100:.1f}%。"
            )

    if next_ench:
        reason = f"【下张{_ENCHANT_CN[next_ench]}】" + reason
    if root_filter_kind == "plain":
        reason = (
            f"【牌堆顶:普通蓝背·已排除{total_rem - root_total}张附术牌】" + reason
        )
    elif root_filter_kind is not None and root_total == 1:
        reason = f"【🎯100%锁定下张牌:{_ENCHANT_CN[next_ench]}】" + reason
    if not deck_exact:
        if bust_cal_active:
            reason += "（已用内置爆牌率校准；点开己方「牌库」面板可切换100%精确解）"
        else:
            reason += "（当前为默认52牌估算，点开己方「牌库」面板即可自动切换为100%精确解）"

    return SolveResult(
        recommendation=rec,
        recommendation_cn=rec_cn,
        reason=reason,
        current_score=current_score,
        current_limit=limit,
        stand_final_score=stand_final,
        draw_expected_score=draw_ev_now,
        immediate_bust_prob=immediate_bust_prob,
        ev_delta=ev_delta,
        max_opponent_visible=max_opp,
        stand_beats_visible=stand_beats_visible,
        draw_beat_prob=draw_beat_prob,
        deck_exact=deck_exact,
        remaining_count=total_rem,
        soft_aces=soft_aces,
        hard_aces=hard_aces,
        hand_verified=hand_verified,
        next_limit_min=next_limit_min if next_limit_min is not None else limit,
        next_limit_max=next_limit_max if next_limit_max is not None else limit,
        top_enchant_matched=bool(root_filter_kind in ("rewind", "gold", "wild", "kingdom")),
        revive_safe_prob=revive_safe_prob,
        revive_survive_prob=revive_survive_prob,
        revive_bust_prob=revive_bust_prob,
        active_blessing_hooks=active_hooks,
        next_draw_breakdown=breakdown,
    )


_SUIT_SENSITIVE_BLESSINGS = frozenset(
    {
        "cluster_flush",
        "parade_float",
        "accumulate_suit",
        "crimson_form",
        "dark_humor",
        "grow_strong",
        "branch_suit",
        "converge_suit",
        "assimilate_suit",
        "morph_suit",
        "omen_mourning",
        "omen_unbridled",
        "omen_order",
        "omen_sincerity",
    }
)


def _strip_suit_prefix(label: str) -> str:
    """将 '♥7(gold)' / '♠K' 转为不含花色的简洁点数标签 '7(金)' / 'K'。"""
    s = label.strip()
    if s and s[0] in ("♠", "♥", "♦", "♣", "★"):
        s = s[1:]
    s = (
        s.replace("(rewind)", "(回)")
        .replace("(gold)", "(金)")
        .replace("(wild)", "(彩)")
        .replace("(kingdom)", "(王)")
    )
    return s


def _pretty_card_label(label: str, keep_suit: bool) -> str:
    if not keep_suit:
        return _strip_suit_prefix(label)
    return (
        label.strip()
        .replace("(rewind)", "(回)")
        .replace("(gold)", "(金)")
        .replace("(wild)", "(彩)")
        .replace("(kingdom)", "(王)")
    )


def format_ace_status(soft_aces: int, hard_aces: int) -> str:
    """将手牌中的 A-11（仍可降为1防爆）与 A-1（已降为1点）合并为紧凑单行文案；无 A 返回空串。"""
    parts: List[str] = []
    if soft_aces > 0:
        parts.append(f"{soft_aces} A-11")
    if hard_aces > 0:
        parts.append(f"{hard_aces} A-1")
    return " · ".join(parts)


def format_next_limit_text(res: SolveResult, opp_dread_active: bool = False) -> str:
    """格式化下一张抽牌后的点数上限（自动体现虚张-5/忌惮+2/夺城+4/王国+3/双生/花色上限等变化）。"""
    cur = int(res.current_limit)
    lo = int(res.next_limit_min) if res.next_limit_min is not None else cur
    hi = int(res.next_limit_max) if res.next_limit_max is not None else cur
    if lo == hi:
        delta = lo - cur
        if delta > 0:
            base = f"下抽上限 {lo}(+{delta})"
        elif delta < 0:
            base = f"下抽上限 {lo}({delta})"
        else:
            base = f"下抽上限 {lo}"
    else:
        base = f"下抽上限 {lo}~{hi}"
    if opp_dread_active:
        base += " (+2对手忌惮)"
    return base


def _strip_enchant_tag(label: str) -> str:
    return (
        label.replace("(回)", "")
        .replace("(金)", "")
        .replace("(彩)", "")
        .replace("(王)", "")
        .strip()
    )


def format_next_draw_probs(
    res: SolveResult,
    state: GameState,
    max_items: int = 5,
) -> Optional[str]:
    """
    格式化下一张可能抽到的牌及概率（自动适配：同花/昭示/花车等花色敏感流派带花色，其他流派按点数聚合）。
    顶背彩皮强显示规则：
      - 若牌堆顶已检出附术皮肤（黄金/多彩/回溯/国王）并在剩余牌库中匹配到对应彩皮牌，
        强制直接标出具体是什么牌及概率（绝不被全同牌>3隐藏规则误杀）；
      - 若顶背检出彩皮但牌库未匹配到该附术牌，明确提示按TAB更新牌库。
    防噪自动隐藏规则（仅普通牌背/未知牌背）：
      1) 未同步精确牌库或无明细 -> 返回 None；
      2) 已知牌库总张数且当前识别牌数严重残缺 (<55%) -> 返回 None；
      3) 牌库剩余 > 3 张且全部识别为同一种牌 -> 返回 None。
    """
    raw_next = (state.next_card_enchantment or "").strip().lower()
    prefix_map = {"rewind": "顶·回溯", "gold": "顶·黄金", "wild": "顶·多彩", "kingdom": "顶·国王"}
    has_top_ench = raw_next in prefix_map
    prefix = prefix_map.get(raw_next, "下张")

    if not res.deck_exact or not res.next_draw_breakdown:
        if has_top_ench:
            return f"{prefix}（按TAB同步牌库可看具体牌）"
        return None
    if getattr(state, "deck_read_incomplete", False):
        if has_top_ench and not res.top_enchant_matched:
            return f"{prefix}（牌库残缺，按TAB更新查具体牌）"
        if not has_top_ench:
            return None
    if not has_top_ench and state.deck_count_ocr is not None and state.deck_count_ocr >= 6:
        known_total = len(state.remaining_deck) + (
            0 if getattr(state, "_hand_from_table", False) else len(state.hand)
        )
        if known_total < max(3, int(state.deck_count_ocr * 0.55)):
            return None

    # 顶背是彩皮但剩余牌库尚未包含该附魔牌（例如商店刚变化卡附魔未按TAB刷新）
    if has_top_ench and not res.top_enchant_matched:
        return f"{prefix}（牌库未见该附魔，按TAB更新）"

    total_bd_cnt = sum(int(d.count) for d in res.next_draw_breakdown)
    if total_bd_cnt <= 0:
        return None
    # 普通牌背：若全部候选牌均为同一种牌且剩余张数 > 3，不提示（彩皮锁定绝不隐藏！）
    if (not has_top_ench) and len(res.next_draw_breakdown) == 1 and res.remaining_count > 3:
        return None

    blessings = set(state.blessing_ids)
    keep_suit = bool(
        (blessings & _SUIT_SENSITIVE_BLESSINGS)
        or (state.manual_archetype in ("flush", "multicolor_enchant"))
    )

    # 聚合到 (display_label, bucket_kind) -> prob，其中 bucket_kind: 0=安全, 1=复生不死, 2=爆牌
    agg: Dict[Tuple[str, int], float] = {}
    for d in res.next_draw_breakdown:
        lbl = _pretty_card_label(d.card_label, keep_suit=keep_suit)
        if has_top_ench:
            # 前缀已明确写「顶·黄金/顶·回溯/...」，去掉卡片尾部重复的(金)/(回)更直观
            lbl = _strip_enchant_tag(lbl)
        kind = 2 if d.busted else (1 if d.saved_by_revive else 0)
        key = (lbl, kind)
        agg[key] = agg.get(key, 0.0) + float(d.prob)

    # 普通牌背聚合后若只有 1 种标签且剩余 > 3 张，同样隐藏；顶背彩皮绝不隐藏
    if (not has_top_ench) and len(agg) == 1 and res.remaining_count > 3:
        return None

    safe_items = sorted(
        [(lbl, p) for (lbl, k), p in agg.items() if k == 0 and p > 1e-4],
        key=lambda x: (-x[1], x[0]),
    )
    rev_items = sorted(
        [(lbl, p) for (lbl, k), p in agg.items() if k == 1 and p > 1e-4],
        key=lambda x: (-x[1], x[0]),
    )
    bust_items = sorted(
        [(lbl, p) for (lbl, k), p in agg.items() if k == 2 and p > 1e-4],
        key=lambda x: (-x[1], x[0]),
    )

    def _fmt_group(items: List[Tuple[str, float]], cap: int) -> str:
        shown = items[:cap]
        parts = [f"{lbl}({p * 100:.0f}%)" for lbl, p in shown]
        if len(items) > cap:
            parts.append("…")
        return " ".join(parts)

    segments: List[str] = []
    if safe_items:
        cap_s = max_items if (not rev_items and not bust_items) else max(2, max_items - 2)
        segments.append(_fmt_group(safe_items, cap_s))
    if rev_items:
        segments.append("复生:" + _fmt_group(rev_items, 2))
    if bust_items:
        cap_b = 2 if (safe_items or rev_items) else max_items
        segments.append("爆:" + _fmt_group(bust_items, cap_b))
    if not segments:
        return None
    return f"{prefix}：{' ｜ '.join(segments)}"
