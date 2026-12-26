from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import dataclass, replace
import math
import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from core.models import (
    VALID_RANKS,
    Card,
    Suit,
    calc_hand_value,
    is_hand_flush,
    is_hand_portrait_only,
)
from core.shop_advisor import BlessingDB
from sim.agents import HeuristicBot, RandomBot, run_match
from sim.blessings_engine import STANDARD_SUITS, count_hand_suits, is_card_wild
from sim.config import SimRulesConfig
from sim.env import WitchcraftBrawlEnv
from sim.state import (
    Action,
    ActionType,
    MatchSimState,
    PlayerObservation,
    PlayerSimState,
    PublicOpponentView,
)

_SPECIAL_ENCHANTMENTS = ("gold", "kingdom", "wild", "rewind")
_NUM_RANKS = frozenset({"2", "3", "4", "5", "6", "7", "8", "9", "10"})
_STANDARD_52: Tuple[Card, ...] = tuple(
    Card(r, s) for s in STANDARD_SUITS for r in VALID_RANKS
)


@dataclass
class ISMCTSConfig:
    """4 人牌桌 SO-ISMCTS 搜索超参配置。"""

    num_simulations: int = 96
    exploration_c: float = 1.25
    time_budget_ms: Optional[float] = None
    max_rollout_steps: int = 80
    hp_weight: float = 1.0
    gold_weight: float = 0.08
    elim_bonus: float = 0.25


@dataclass
class ActionStats:
    """根节点单个合法动作的搜索统计。"""

    action: Action
    visits: int
    mean_value: float
    win_rate: float
    bust_rate: float


@dataclass
class ISMCTSResult:
    """单步 ISMCTS 搜索返回值。"""

    best_action: Action
    action_stats: Dict[Action, ActionStats]
    simulations_run: int
    elapsed_ms: float


class _ISMCTSNode:
    """SO-ISMCTS 树节点（value_sum 始终归属选择 incoming_action 的 parent.actor_seat）。"""

    __slots__ = (
        "actor_seat",
        "parent",
        "incoming_action",
        "children",
        "visits",
        "avail_visits",
        "value_sum",
        "win_sum",
        "bust_sum",
    )

    def __init__(
        self,
        actor_seat: int,
        parent: Optional[_ISMCTSNode] = None,
        incoming_action: Optional[Action] = None,
    ) -> None:
        self.actor_seat: int = actor_seat
        self.parent: Optional[_ISMCTSNode] = parent
        self.incoming_action: Optional[Action] = incoming_action
        self.children: Dict[Action, _ISMCTSNode] = {}
        self.visits: int = 0
        self.avail_visits: int = 0
        self.value_sum: float = 0.0
        self.win_sum: float = 0.0
        self.bust_sum: float = 0.0


class _NoOpShopEngine:
    """仅供 ISMCTS 内部单轮 rollout 使用：跳过进入 SHOP 时无用的货架生成与名称模糊匹配。"""

    def generate_shop(
        self,
        player: PlayerSimState,
        rng: random.Random,
        preserve_locked: bool = True,
        round_num: Optional[int] = None,
    ) -> List[None]:
        return [None, None, None]

    def sync_regular_blessing_prices(self, player: PlayerSimState) -> None:
        return None

    def refresh_cost(self, player: PlayerSimState) -> int:
        return 0


def _conditional_shuffle_deck(
    cards: Sequence[Card],
    top_enchantment: Optional[str],
    top_known: bool,
    rng: random.Random,
) -> List[Card]:
    """按顶牌卡背附术条件采样索引 0，其余余牌均匀打乱。"""
    pool = list(cards)
    if not pool:
        return pool
    if top_known:
        ench = None if top_enchantment == "none" else top_enchantment
        if ench in _SPECIAL_ENCHANTMENTS:
            matches = [i for i, c in enumerate(pool) if c.enchantment == ench]
            if matches:
                top = pool.pop(rng.choice(matches))
                rng.shuffle(pool)
                return [top] + pool
        elif ench is None:
            plain = [i for i, c in enumerate(pool) if c.enchantment is None]
            if plain:
                top = pool.pop(rng.choice(plain))
                rng.shuffle(pool)
                return [top] + pool
    rng.shuffle(pool)
    return pool


def _build_prior_pool(excluded_cards: Sequence[Card]) -> List[Card]:
    """预构建剔除己方已见牌后的 52 张标准牌先验池。"""
    excl_counter = Counter((c.rank, c.suit) for c in excluded_cards if c.suit != Suit.WILD)
    avail: List[Card] = []
    for c in _STANDARD_52:
        key = (c.rank, c.suit)
        if excl_counter[key] > 0:
            excl_counter[key] -= 1
            continue
        avail.append(c)
    return avail


def _sample_prior_deck(
    need: int,
    avail: Sequence[Card],
    top_enchantment: Optional[str],
    top_known: bool,
    rng: random.Random,
) -> List[Card]:
    """休闲模式下对手牌库未知时，从先验牌池采样余牌。"""
    if need <= 0:
        return []
    if len(avail) >= need:
        rem = rng.sample(avail, need)
    else:
        rem = list(avail)
        rng.shuffle(rem)
        extra_needed = need - len(rem)
        rem.extend(rng.choices(_STANDARD_52, k=extra_needed))

    if top_known and top_enchantment in _SPECIAL_ENCHANTMENTS and rem:
        c0 = rem[0]
        rem[0] = Card(c0.rank, c0.suit, enchantment=top_enchantment)
    return rem


def _mask_casual_obs(obs: PlayerObservation) -> PlayerObservation:
    """休闲模式掩码：隐藏对手牌库/弃牌/花色构成，保留牌桌可见公开信息。"""
    masked_opps: List[PublicOpponentView] = []
    for opp in obs.opponents:
        masked_opps.append(
            replace(
                opp,
                deck_known=False,
                remaining_deck=[],
                discarded=[],
                suit_counts={},
            )
        )
    return replace(obs, opponents=masked_opps)


def _populate_determinized_state(
    sim_env: WitchcraftBrawlEnv,
    obs: PlayerObservation,
    rng: random.Random,
    *,
    num_players: int,
    prior_pool: Sequence[Card],
    self_override: Optional[int],
    self_override_len: int,
    opp_overrides: Dict[int, Tuple[Optional[int], int]],
) -> None:
    """就地填充确定化后的 sequential 牌桌状态（供搜索循环复用单个环境实例）。"""
    sim_env._rng.seed(rng.randrange(1 << 30))

    # 1. 构造己方状态并按顶牌附术条件洗牌
    self_rem = _conditional_shuffle_deck(
        obs.remaining_deck,
        obs.next_card_enchantment,
        top_known=True,
        rng=rng,
    )
    self_hand = list(obs.hand)
    self_disc = list(obs.discarded)
    self_deck = list(self_hand) + list(self_rem) + list(self_disc)
    if not self_deck and obs.deck_cards:
        self_deck = list(obs.deck_cards)

    self_once_used = set(obs.once_per_round_used)
    if obs.revive_used_this_round:
        self_once_used.add("revive_buff")

    self_player = PlayerSimState(
        seat=obs.seat,
        name=obs.name,
        alive=obs.alive,
        hp_carrot=obs.hp_carrot,
        hp_max=obs.hp_max,
        gold=obs.gold,
        base_point_limit=obs.base_point_limit,
        perm_extra_points=obs.perm_extra_points,
        deck_cards=self_deck,
        blessing_ids=list(obs.blessing_ids),
        blessing_params=dict(obs.blessing_params),
        hand=self_hand,
        remaining_deck=self_rem,
        discarded=self_disc,
        round_limit=obs.round_limit,
        round_extra_points=obs.round_extra_points,
        round_score_bonus=obs.round_score_bonus,
        score_override=self_override,
        score_override_hand_len=self_override_len,
        decision_done=obs.decision_done or obs.is_busted,
        is_busted=obs.is_busted,
        once_per_round_used=self_once_used,
        revive_triggered_this_round=bool("revive_buff" in self_once_used),
        pending_choice=copy.deepcopy(obs.pending_choice)
        if obs.pending_choice is not None
        else None,
    )

    players_by_seat: Dict[int, PlayerSimState] = {obs.seat: self_player}

    # 2. 构造所有对手状态（兼容 deck_known=True 硬核 / deck_known=False 休闲）
    for opp in obs.opponents:
        if not opp.alive:
            players_by_seat[opp.seat] = PlayerSimState(
                seat=opp.seat,
                name=opp.name,
                alive=False,
                hp_carrot=0,
                hp_max=opp.hp_max,
                gold=opp.gold,
                base_point_limit=opp.point_limit,
                perm_extra_points=opp.extra_points,
                decision_done=True,
            )
            continue

        opp_hand = list(opp.hand)
        opp_disc = list(opp.discarded)
        if opp.deck_known:
            if opp.remaining_deck:
                opp_rem = _conditional_shuffle_deck(
                    opp.remaining_deck,
                    opp.next_card_enchantment,
                    top_known=opp.top_enchant_known,
                    rng=rng,
                )
            else:
                opp_rem = []
            opp_deck = list(opp_hand) + list(opp_rem) + list(opp_disc)
        else:
            known_hand_len = max(opp.hand_count, len(opp_hand))
            need = max(0, opp.deck_total - known_hand_len)
            opp_rem = _sample_prior_deck(
                need=need,
                avail=prior_pool,
                top_enchantment=opp.next_card_enchantment,
                top_known=opp.top_enchant_known,
                rng=rng,
            )
            opp_deck = list(opp_hand) + list(opp_rem) + list(opp_disc)

        opp_override, opp_override_len = opp_overrides.get(opp.seat, (None, 0))

        opp_once_used = set(opp.once_per_round_used)
        players_by_seat[opp.seat] = PlayerSimState(
            seat=opp.seat,
            name=opp.name,
            alive=True,
            hp_carrot=opp.hp_carrot,
            hp_max=opp.hp_max,
            gold=opp.gold,
            base_point_limit=opp.point_limit,
            perm_extra_points=opp.extra_points,
            deck_cards=opp_deck,
            blessing_ids=list(opp.blessing_ids),
            blessing_params=dict(opp.blessing_params),
            hand=opp_hand,
            remaining_deck=opp_rem,
            discarded=opp_disc,
            round_limit=opp.point_limit,
            round_extra_points=opp.extra_points,
            round_score_bonus=opp.round_score_bonus,
            score_override=opp_override,
            score_override_hand_len=opp_override_len,
            decision_done=opp.decision_done or opp.is_busted,
            is_busted=opp.is_busted,
            once_per_round_used=opp_once_used,
            revive_triggered_this_round=bool("revive_buff" in opp_once_used),
        )

    players: List[PlayerSimState] = []
    for s in range(num_players):
        if s in players_by_seat:
            players.append(players_by_seat[s])
        else:
            players.append(
                PlayerSimState(
                    seat=s,
                    name=f"P{s}",
                    alive=False,
                    hp_carrot=0,
                    decision_done=True,
                )
            )

    sim_env.state = MatchSimState(
        seed=rng.randrange(1 << 30),
        round_num=obs.round_num,
        turn_num=obs.turn_num,
        phase="TABLE",
        active_seat=obs.seat,
        start_player_seat=obs.seat,
        turn_visible_snapshot={},
        players=players,
        elimination_order=[],
        winner_seats=[],
        done=False,
        last_round_summary={},
    )


def _compute_score_overrides(
    obs: PlayerObservation,
) -> Tuple[Optional[int], int, Dict[int, Tuple[Optional[int], int]]]:
    """预计算己方与对手的 score_override / override_len。"""
    self_raw_calc = (
        calc_hand_value(obs.hand, obs.round_limit - obs.round_score_bonus)
        + obs.round_score_bonus
    )
    self_override: Optional[int] = None
    self_override_len = 0
    if obs.current_score != self_raw_calc and (obs.hand or obs.current_score > 0):
        self_override = obs.current_score - obs.round_score_bonus
        self_override_len = len(obs.hand)

    opp_overrides: Dict[int, Tuple[Optional[int], int]] = {}
    for opp in obs.opponents:
        if not opp.alive:
            continue
        if not opp.hand and opp.visible_score is not None and opp.visible_score > 0:
            opp_overrides[opp.seat] = (opp.visible_score - opp.round_score_bonus, 0)
        elif opp.hand and opp.visible_score is not None:
            raw_calc = (
                calc_hand_value(opp.hand, opp.point_limit - opp.round_score_bonus)
                + opp.round_score_bonus
            )
            if raw_calc != opp.visible_score:
                opp_overrides[opp.seat] = (
                    opp.visible_score - opp.round_score_bonus,
                    len(opp.hand),
                )
    return self_override, self_override_len, opp_overrides


def determinize_table_env(
    obs: PlayerObservation,
    config: SimRulesConfig,
    db: BlessingDB,
    rng: random.Random,
) -> WitchcraftBrawlEnv:
    """将 PlayerObservation 确定化为可推进的纯内存 sequential 牌桌子环境。"""
    num_players = max([obs.seat] + [o.seat for o in obs.opponents] + [0]) + 1
    det_cfg = replace(
        config,
        num_players=num_players,
        table_turn_mode="sequential",
    )
    sim_env = WitchcraftBrawlEnv(det_cfg, db)
    seen_by_self = list(obs.hand) + list(obs.remaining_deck) + list(obs.discarded)
    prior_pool = _build_prior_pool(seen_by_self) if any(not o.deck_known for o in obs.opponents) else []
    self_override, self_override_len, opp_overrides = _compute_score_overrides(obs)
    _populate_determinized_state(
        sim_env,
        obs,
        rng,
        num_players=num_players,
        prior_pool=prior_pool,
        self_override=self_override,
        self_override_len=self_override_len,
        opp_overrides=opp_overrides,
    )
    return sim_env


def _simulate_light_add(
    p: PlayerSimState,
    card: Card,
    cfg: SimRulesConfig,
    on_draw_already_applied: bool = False,
) -> Tuple[List[Card], int, int, int, int]:
    """轻量 O(N) 预演抽入单张牌后的 (hand, limit, score_bonus, extra_points, raw_score)。"""
    blessings = p.blessing_ids
    has_disarm = "disarmament" in blessings
    new_hand = list(p.hand)
    override_len = p.score_override_hand_len
    if has_disarm and len(new_hand) >= cfg.disarmament_hand_limit:
        new_hand.pop(0)
        if p.score_override is not None:
            override_len = max(0, override_len - 1)
    new_hand.append(card)

    new_lim = p.round_limit
    new_bonus = p.round_score_bonus
    new_extra = p.round_extra_points

    if not on_draw_already_applied:
        if card.enchantment == "kingdom":
            new_lim += cfg.kingdom_limit_bonus
        if "siege_city" in blessings and card.rank in ("8", "9", "10"):
            new_lim += 4
        if "crimson_form" in blessings:
            if is_card_wild(card):
                new_lim += 2
            elif card.suit in (Suit.HEARTS, Suit.DIAMONDS):
                new_lim += 1
        if "dark_humor" in blessings:
            if is_card_wild(card):
                new_lim += 2
            elif card.suit in (Suit.SPADES, Suit.CLUBS):
                new_lim += 1
        if "grow_strong" in blessings:
            target = p.blessing_params.get("grow_strong_suit")
            if is_card_wild(card) or (target is not None and card.suit.value == target):
                new_lim += 1
        if "bluff_high" in blessings:
            new_lim = max(1, new_lim - max(0, cfg.bluff_high_decay_per_draw))
        if "goliath" in blessings:
            include_ace = bool(cfg.goliath_rule.get("include_ace", False))
            can_bust = bool(cfg.goliath_rule.get("can_bust", True))
            if (card.rank in _NUM_RANKS) or (include_ace and card.is_ace):
                if can_bust:
                    new_bonus += 10
                else:
                    new_extra += 10

    if "kings_portrait" in blessings and is_hand_portrait_only(new_hand):
        new_lim += 3

    if p.score_override is not None:
        tail = new_hand[override_len:]
        total = p.score_override + new_bonus
        aces = 0
        for c in tail:
            if c.is_ace:
                aces += 1
                total += 11
            else:
                total += c.base_value
        while total > new_lim and aces > 0:
            total -= 10
            aces -= 1
        raw_score = total
    else:
        raw_score = calc_hand_value(new_hand, new_lim - new_bonus) + new_bonus

    return new_hand, new_lim, new_bonus, new_extra, raw_score


def _est_settled_score(
    p: PlayerSimState,
    hand: List[Card],
    raw_score: int,
    extra_points: int,
    cfg: SimRulesConfig,
) -> int:
    """轻量结算分估算（对齐 compute_settlement_score 核心加分项，含 7 的膨胀先删非 7）。"""
    blessings = p.blessing_ids
    if "expansion_of_7" in blessings and hand and not all(c.rank == "7" for c in hand):
        hand = [c for c in hand if c.rank == "7"]
        raw_score = 7 * len(hand) + p.round_score_bonus
    extra = extra_points
    deck_len = len(p.deck_cards) if p.deck_cards else (len(p.hand) + len(p.remaining_deck) + len(p.discarded))
    if "cluster_flush" in blessings and is_hand_flush(hand):
        extra += 6
    if "parade_float" in blessings:
        extra += count_hand_suits(hand)
    if "full_roster" in blessings:
        extra += (deck_len // 5) * 2
    if "attrition" in blessings:
        extra += deck_len // 3
    if "crowd_gather" in blessings:
        extra += (len(hand) // 5) * 2
    if "royal_marriage" in blessings and sum(1 for c in hand if c.is_portrait) >= 2:
        extra += 3
    if "last_place_gold" in blessings and len(hand) >= cfg.regular_hand_limit:
        extra += 10
    if (
        "three_demon_kings" in blessings
        and len(hand) == 3
        and {c.rank for c in hand} == {"J", "Q", "K"}
    ):
        return 66 + extra
    final_pts = raw_score + extra
    if "liberation_of_7" in blessings and raw_score == 21:
        final_pts *= 2
    return final_pts


def _can_survive_bust(
    p: PlayerSimState,
    raw_score: int,
    limit: int,
    card: Card,
    allow_rewind: bool = True,
) -> Tuple[bool, str]:
    """判定超过 limit 时是否被防爆附术/祝福兜底。"""
    if allow_rewind and card.enchantment == "rewind":
        return True, "rewind"
    blessings = p.blessing_ids
    used = p.once_per_round_used
    if "tyrant" in blessings and "tyrant" not in used and (raw_score - limit) >= 9 and raw_score <= limit + 10:
        return True, "tyrant"
    if "elegy_of_7" in blessings and "elegy_of_7" not in used and raw_score <= 24:
        return True, "elegy_of_7"
    if "fate_knot" in blessings and "fate_knot" not in used:
        if "revive_buff" in blessings and "revive_buff" not in used:
            eff_lim = limit + 2
            if max(0, raw_score - eff_lim) <= eff_lim:
                return True, "fate_knot+revive_buff"
        elif (raw_score - limit) <= limit:
            return True, "fate_knot"
    if "revive_buff" in blessings and "revive_buff" not in used:
        if raw_score <= limit + 2:
            return True, "revive_buff"
        if "tyrant" in blessings and "tyrant" not in used and (raw_score - limit) >= 9 and raw_score <= limit + 12:
            return True, "revive_buff"
    return False, ""


def _fast_rollout_action(
    env: WitchcraftBrawlEnv,
    seat: int,
    legal: List[Action],
    rng: random.Random,
) -> Action:
    """极速 O(N) 牌桌 rollout 策略（绝不调用重型 solve_turn）。"""
    if len(legal) == 1:
        return legal[0]

    p = env.state.players[seat]
    cfg = env.config

    if p.pending_choice is not None:
        kind = p.pending_choice.kind
        if kind == "TABLE_REWIND":
            keep_act = Action(ActionType.REWIND_KEEP)
            disc_act = Action(ActionType.REWIND_DISCARD)
            card = p.pending_choice.cards[0]
            cur_raw = p.current_raw_score()
            _nh, nlim, _nb, _ne, nraw = _simulate_light_add(
                p, card, cfg, on_draw_already_applied=True
            )
            if nraw > nlim:
                saved, reason = _can_survive_bust(p, nraw, nlim, card, allow_rewind=False)
                if saved and reason in ("tyrant", "elegy_of_7"):
                    return keep_act if keep_act in legal else legal[0]
                return disc_act if disc_act in legal else legal[0]
            if nraw > cur_raw:
                return keep_act if keep_act in legal else legal[0]
            if card.enchantment == "gold" or nlim > p.round_limit or is_card_wild(card):
                return keep_act if keep_act in legal else legal[0]
            return disc_act if disc_act in legal else legal[0]

        if kind == "TABLE_ENLIST":
            cards = p.pending_choice.cards
            cur_settled = _est_settled_score(
                p, p.hand, p.current_raw_score(), p.round_extra_points, cfg
            )
            best_act = legal[0]
            best_val = -1e9
            for act in legal:
                if act.kind != ActionType.ENLIST_PICK or act.arg is None:
                    continue
                c = cards[act.arg]
                nh, nlim, _nb, nextra, nraw = _simulate_light_add(
                    p, c, cfg, on_draw_already_applied=False
                )
                if nraw > nlim:
                    saved, reason = _can_survive_bust(p, nraw, nlim, c, allow_rewind=True)
                    if not saved:
                        val = -1000.0 - float(nraw - nlim)
                    elif reason in ("tyrant",):
                        val = float(_est_settled_score(p, nh, nraw, nextra, cfg))
                    elif reason == "elegy_of_7":
                        val = float(_est_settled_score(p, nh, 21, p.round_extra_points, cfg))
                    elif reason == "fate_knot+revive_buff":
                        overflow = max(0, nraw - (nlim + 2))
                        val = float(_est_settled_score(p, nh, overflow, nextra, cfg)) + 3.0
                    elif reason == "fate_knot":
                        overflow = nraw - nlim
                        val = float(_est_settled_score(p, nh, overflow, nextra, cfg))
                    else:
                        val = float(cur_settled)
                else:
                    val = float(_est_settled_score(p, nh, nraw, nextra, cfg))
                if c.enchantment == "gold":
                    val += 2.5
                elif c.enchantment == "rewind":
                    val += 2.0
                elif c.enchantment == "kingdom":
                    val += 1.5
                elif c.enchantment == "wild":
                    val += 1.0
                if val > best_val:
                    best_val = val
                    best_act = act
            return best_act

    draw_act = Action(ActionType.DRAW)
    stand_act = Action(ActionType.STAND)
    if draw_act not in legal or not p.remaining_deck:
        return stand_act if stand_act in legal else legal[0]

    cur_raw = p.current_raw_score()
    cur_settled = _est_settled_score(p, p.hand, cur_raw, p.round_extra_points, cfg)
    blessings = p.blessing_ids
    has_cluster = "cluster_flush" in blessings
    has_lib7 = "liberation_of_7" in blessings
    has_exp7 = "expansion_of_7" in blessings
    has_demon = "three_demon_kings" in blessings
    omen_suits: List[Suit] = []
    if "omen_mourning" in blessings:
        omen_suits.append(Suit.SPADES)
    if "omen_unbridled" in blessings:
        omen_suits.append(Suit.CLUBS)
    if "omen_order" in blessings:
        omen_suits.append(Suit.DIAMONDS)
    if "omen_sincerity" in blessings:
        omen_suits.append(Suit.HEARTS)

    def _synergy_value_bonus(hand_cards: List[Card]) -> float:
        bonus = 0.0
        # 集群同花额外 +4 金块（中期滚雪球核心），按 ~5.0 等效分计入保同花决策
        if has_cluster and len(hand_cards) >= 2 and is_hand_flush(hand_cards):
            bonus += 5.0
        # 7 的膨胀全 7 手牌永久新增 2 张附术 7
        if has_exp7 and hand_cards and all(c.rank == "7" for c in hand_cards):
            bonus += 3.5
        # 昭示凑满 3 张对应花色触发永久牌库成长
        for s_target in omen_suits:
            cnt = sum(1 for c in hand_cards if is_card_wild(c) or c.suit == s_target)
            if cnt >= 3:
                bonus += 3.5
        # 三位魔王已有 2 张不同肖像时给予成牌潜力
        if has_demon and len(hand_cards) == 2:
            ranks_set = {c.rank for c in hand_cards}
            if len(ranks_set) == 2 and ranks_set.issubset({"J", "Q", "K"}):
                bonus += 6.0
        return bonus

    cur_val = float(cur_settled) + _synergy_value_bonus(p.hand)

    opp_scores: List[int] = []
    all_opps_done = True
    for o in env.state.players:
        if o.seat == seat or not o.alive:
            continue
        if not o.decision_done:
            all_opps_done = False
        if not o.is_busted:
            o_raw = o.current_raw_score()
            if o.hand:
                o_settled = _est_settled_score(o, o.hand, o_raw, o.round_extra_points, cfg)
            else:
                o_settled = o_raw + o.round_extra_points
            opp_scores.append(o_settled)

    max_opp = max(opp_scores) if opp_scores else None
    if all_opps_done and (max_opp is None or cur_settled > max_opp):
        return stand_act

    # 已达成三位魔王 66+ 或 7 的解放精确 21 点翻倍且不落后对手：立刻停牌锁死高上限
    if (
        has_demon
        and len(p.hand) == 3
        and {c.rank for c in p.hand} == {"J", "Q", "K"}
        and (max_opp is None or cur_settled >= max_opp)
    ):
        return stand_act
    if (
        has_lib7
        and cur_raw == 21
        and (max_opp is None or cur_settled >= max_opp)
    ):
        return stand_act

    rem = p.remaining_deck
    n = len(rem)
    bust_cnt = 0
    ev_sum = 0.0
    revive_avail = ("revive_buff" in blessings) and ("revive_buff" not in p.once_per_round_used)
    revive_val = 2.0 if (revive_avail and p.hp_carrot > cfg.failure_penalty(env.state.round_num)) else 0.0

    for c in rem:
        nh, nlim, _nb, nextra, nraw = _simulate_light_add(
            p, c, cfg, on_draw_already_applied=False
        )
        gold_ev = 0.35 if c.enchantment == "gold" else 0.0
        if nraw > nlim:
            saved, reason = _can_survive_bust(p, nraw, nlim, c, allow_rewind=True)
            if saved:
                if reason == "tyrant":
                    ev_sum += float(_est_settled_score(p, nh, nraw, nextra, cfg)) + _synergy_value_bonus(nh) + gold_ev
                elif reason == "elegy_of_7":
                    ev_sum += float(_est_settled_score(p, nh, 21, p.round_extra_points, cfg)) + _synergy_value_bonus(nh) + gold_ev
                elif reason == "revive_buff":
                    ev_sum += float(_est_settled_score(p, nh, nraw, nextra, cfg)) + _synergy_value_bonus(nh) + gold_ev + 1.5
                elif reason == "fate_knot":
                    overflow = nraw - nlim
                    ev_sum += float(_est_settled_score(p, nh, overflow, nextra, cfg)) + _synergy_value_bonus(nh) + gold_ev
                else:
                    ev_sum += cur_val + gold_ev
            else:
                bust_cnt += 1
                # 新规爆牌固定只拿 3 金（损失名次金），扣减轻微经济惩罚
                ev_sum += revive_val + gold_ev - 1.5
        else:
            ev_sum += float(_est_settled_score(p, nh, nraw, nextra, cfg)) + _synergy_value_bonus(nh) + gold_ev

    bust_prob = bust_cnt / n
    draw_ev = ev_sum / n
    penalty = cfg.failure_penalty(env.state.round_num)
    is_lethal = p.hp_carrot <= penalty

    if is_lethal and max_opp is not None and cur_settled < max_opp:
        if bust_prob < 0.999:
            return draw_act

    if max_opp is not None and cur_settled < max_opp:
        if bust_prob <= 0.72 and draw_ev >= cur_val * 0.65:
            return draw_act

    if all_opps_done and max_opp is not None and cur_settled == max_opp and cfg.tie_top_damage_mode == "no_damage":
        if bust_prob <= 0.15 and draw_ev > cur_val + 0.5:
            return draw_act
        return stand_act

    if cur_raw <= 11 and bust_prob == 0.0:
        # 已有集群同花大经济且下张大概率断同花时不再盲抽
        if not (has_cluster and len(p.hand) >= 2 and is_hand_flush(p.hand) and draw_ev <= cur_val):
            return draw_act

    max_safe_bust = 0.15 if (cur_raw >= 19 and (max_opp is None or cur_settled >= max_opp)) else 0.25
    if bust_prob <= max_safe_bust and draw_ev > cur_val + 0.4:
        return draw_act

    return stand_act


def _eval_round_utilities(
    before_hp_map: Dict[int, int],
    before_alive_map: Dict[int, bool],
    after_state: MatchSimState,
    config: ISMCTSConfig,
    before_gold_map: Optional[Dict[int, int]] = None,
) -> Dict[int, float]:
    """将单轮结算结果映射到每席 [0.0, 1.0] 效用值（按净血差与真实总金币净增量核算）。"""
    summary = after_state.last_round_summary or {}
    damages = summary.get("damages", {})
    gold_gains = summary.get("gold_gains", {})
    eliminated = set(summary.get("eliminated", []))
    scores = summary.get("scores", {})
    max_score = max(scores.values()) if scores else 0
    elim_count = len(eliminated)

    utilities: Dict[int, float] = {}
    for p in after_state.players:
        was_alive = before_alive_map.get(p.seat, True)
        if not was_alive:
            utilities[p.seat] = 0.0
            continue
        if not p.alive:
            u = 0.02
            if max_score > 0 and p.seat in scores:
                u += 0.01 * max(0.0, float(scores[p.seat]) / float(max_score))
            utilities[p.seat] = min(1.0, max(0.0, u))
            continue

        before_hp = max(1, before_hp_map.get(p.seat, p.hp_carrot))
        net_hp_loss = max(0, before_hp - p.hp_carrot)
        raw_dmg = int(damages.get(p.seat, net_hp_loss))
        if before_gold_map is not None and p.seat in before_gold_map:
            gold_gain = max(0, p.gold - int(before_gold_map[p.seat]))
        else:
            gold_gain = int(gold_gains.get(p.seat, 0))

        if raw_dmg <= 0:
            hp_ratio = p.hp_carrot / max(1, p.hp_max)
            u = (
                0.78
                + config.gold_weight * min(1.5, gold_gain / 6.0)
                + 0.05 * hp_ratio
            )
        else:
            u = (
                0.38
                - 0.08 * net_hp_loss * config.hp_weight
                - 0.18 * (net_hp_loss / before_hp) * config.hp_weight
                + config.gold_weight * min(1.5, gold_gain / 6.0)
            )
        if elim_count > 0 and p.seat not in eliminated:
            u += config.elim_bonus * min(1.0, elim_count / 2.0) * 0.4

        utilities[p.seat] = min(1.0, max(0.0, u))
    return utilities


def _eval_round_utilities_with_value_fn(
    before_alive_map: Dict[int, bool],
    sim_env: WitchcraftBrawlEnv,
    value_fn: Callable[[PlayerObservation], float],
) -> Dict[int, float]:
    """AlphaZero 范式：用神经网络自学跨轮全局价值 V(s) 评估轮末叶节点（零人工公式）。"""
    state = sim_env.state
    utilities: Dict[int, float] = {}
    if state.done:
        winner_set = set(state.winner_seats)
        for p in state.players:
            if not before_alive_map.get(p.seat, True):
                utilities[p.seat] = 0.0
            elif p.seat in winner_set:
                utilities[p.seat] = 1.0
            elif p.alive:
                utilities[p.seat] = 0.65
            else:
                utilities[p.seat] = 0.05
        return utilities

    for p in state.players:
        if not before_alive_map.get(p.seat, True):
            utilities[p.seat] = 0.0
            continue
        if not p.alive:
            utilities[p.seat] = 0.02
            continue
        obs_after = sim_env.observe(p.seat, mode="public")
        v = float(value_fn(obs_after))
        u = 0.5 + 0.5 * math.tanh(0.9 * v)
        utilities[p.seat] = min(0.99, max(0.03, u))
    return utilities


class TableISMCTSSolver:
    """4 人 Max-N SO-ISMCTS 牌桌搜索引擎（支持可选神经网络 V(s) 跨轮估值）。"""

    def __init__(
        self,
        db: BlessingDB,
        rules_config: Optional[SimRulesConfig] = None,
        ismcts_config: Optional[ISMCTSConfig] = None,
        value_fn: Optional[Callable[[PlayerObservation], float]] = None,
    ) -> None:
        self.db = db
        self.rules_config = rules_config or SimRulesConfig()
        self.ismcts_config = ismcts_config or ISMCTSConfig()
        self.value_fn = value_fn

    def search(
        self,
        obs: PlayerObservation,
        legal_actions: List[Action],
        rng: random.Random,
    ) -> ISMCTSResult:
        t0 = time.perf_counter()
        if not legal_actions:
            raise ValueError("legal_actions must be non-empty.")
        if len(legal_actions) == 1:
            only = legal_actions[0]
            return ISMCTSResult(
                best_action=only,
                action_stats={
                    only: ActionStats(
                        action=only,
                        visits=0,
                        mean_value=0.0,
                        win_rate=0.0,
                        bust_rate=0.0,
                    )
                },
                simulations_run=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        cfg = self.ismcts_config
        root = _ISMCTSNode(actor_seat=obs.seat)
        before_hp_map: Dict[int, int] = {obs.seat: obs.hp_carrot}
        before_alive_map: Dict[int, bool] = {obs.seat: obs.alive}
        before_gold_map: Dict[int, int] = {obs.seat: obs.gold}
        for opp in obs.opponents:
            before_hp_map[opp.seat] = opp.hp_carrot
            before_alive_map[opp.seat] = opp.alive
            before_gold_map[opp.seat] = opp.gold

        # 预构建单局搜索复用的轻量 sequential 子环境与先验池，消除重复初始化开销
        num_players = max([obs.seat] + [o.seat for o in obs.opponents] + [0]) + 1
        det_cfg = replace(
            self.rules_config,
            num_players=num_players,
            table_turn_mode="sequential",
        )
        sim_env = WitchcraftBrawlEnv(det_cfg, self.db)
        # ISMCTS 在本轮结算进入 SHOP 时即刻停止，无需生成商店货架（可省去 >80% 耗时）
        sim_env.shop_engine = _NoOpShopEngine()  # type: ignore[assignment]
        need_prior = any(not o.deck_known for o in obs.opponents)
        prior_pool = (
            _build_prior_pool(list(obs.hand) + list(obs.remaining_deck) + list(obs.discarded))
            if need_prior
            else []
        )
        self_override, self_override_len, opp_overrides = _compute_score_overrides(obs)

        # 官服 turn_sync 结算顺序感知：若起始先手位(start_player_seat)到自己之前存在尚未停牌的「忌惮」对手，
        # 根动作在选定后先按真实席位顺序执行这些先手对手的本手操作（零信息泄露），确保其「抽牌全员上限+2」在自己翻牌前生效。
        earlier_seats: List[int] = []
        has_earlier_dread = False
        if obs.pending_choice is None and num_players > 1:
            opp_by_seat = {o.seat: o for o in obs.opponents}
            start_s = int(getattr(obs, "start_player_seat", 0)) % num_players
            for offset in range(num_players):
                s = (start_s + offset) % num_players
                if s == obs.seat:
                    break
                o = opp_by_seat.get(s)
                if o is not None and o.alive and not o.decision_done and not o.is_busted:
                    earlier_seats.append(s)
                    if "dread_limit" in o.blessing_ids:
                        has_earlier_dread = True

        def _step_root_with_earlier_dread(env: WitchcraftBrawlEnv, root_actor: int, act: Action) -> None:
            if has_earlier_dread:
                for es in earlier_seats:
                    guard = 0
                    while not env.state.done and env.state.phase == "TABLE" and guard < 4:
                        ep = env.state.players[es]
                        if not ep.alive or ep.decision_done or ep.is_busted:
                            break
                        env.state.active_seat = es
                        el = env.legal_actions(es)
                        if not el:
                            break
                        ea = _fast_rollout_action(env, es, el, rng)
                        env.step(es, ea)
                        guard += 1
                        if ep.pending_choice is None:
                            break
            if not env.state.done and env.state.phase == "TABLE":
                env.state.active_seat = root_actor
                env.step(root_actor, act)

        sims_run = 0
        for sim_idx in range(cfg.num_simulations):
            if (
                cfg.time_budget_ms is not None
                and sim_idx > 0
                and (time.perf_counter() - t0) * 1000.0 >= cfg.time_budget_ms
            ):
                break

            _populate_determinized_state(
                sim_env,
                obs,
                rng,
                num_players=num_players,
                prior_pool=prior_pool,
                self_override=self_override,
                self_override_len=self_override_len,
                opp_overrides=opp_overrides,
            )
            node = root
            path: List[_ISMCTSNode] = [root]
            root_action: Optional[Action] = None

            # 1. Selection & Expansion (SO-ISMCTS)
            while not sim_env.state.done and sim_env.state.phase == "TABLE":
                actor = sim_env.current_actor()
                if actor is None:
                    break
                if node.actor_seat != actor:
                    break
                legal = legal_actions if node is root else sim_env.legal_actions(actor)
                if not legal:
                    break

                unexpanded = [a for a in legal if a not in node.children]
                for a in legal:
                    child = node.children.get(a)
                    if child is not None:
                        child.avail_visits += 1

                if unexpanded:
                    chosen = rng.choice(unexpanded)
                    if node is root:
                        _step_root_with_earlier_dread(sim_env, actor, chosen)
                    else:
                        sim_env.step(actor, chosen)
                    nxt_actor = (
                        sim_env.current_actor()
                        if (not sim_env.state.done and sim_env.state.phase == "TABLE")
                        else None
                    )
                    child = _ISMCTSNode(
                        actor_seat=nxt_actor if nxt_actor is not None else -1,
                        parent=node,
                        incoming_action=chosen,
                    )
                    child.avail_visits = 1
                    node.children[chosen] = child
                    path.append(child)
                    if root_action is None:
                        root_action = chosen
                    break

                # 全扩展：UCB1 选择（child.value_sum 已归属当前 actor）
                c_exp = cfg.exploration_c
                best_a = legal[0]
                best_ucb = -1e18
                for a in legal:
                    child = node.children[a]
                    q = child.value_sum / child.visits
                    ucb = q + c_exp * math.sqrt(
                        math.log(max(1, child.avail_visits)) / child.visits
                    )
                    if ucb > best_ucb:
                        best_ucb = ucb
                        best_a = a
                if node is root:
                    _step_root_with_earlier_dread(sim_env, actor, best_a)
                else:
                    sim_env.step(actor, best_a)
                node = node.children[best_a]
                path.append(node)
                if root_action is None:
                    root_action = best_a

            # 2. Fast Rollout to end of round
            rollout_steps = 0
            while (
                not sim_env.state.done
                and sim_env.state.phase == "TABLE"
                and rollout_steps < cfg.max_rollout_steps
            ):
                actor = sim_env.current_actor()
                if actor is None:
                    break
                legal = sim_env.legal_actions(actor)
                if not legal:
                    break
                act = _fast_rollout_action(sim_env, actor, legal, rng)
                sim_env.step(actor, act)
                rollout_steps += 1

            # 3. Evaluate & Backpropagate (Max-N per parent actor_seat)
            if self.value_fn is not None:
                utilities = _eval_round_utilities_with_value_fn(
                    before_alive_map, sim_env, self.value_fn
                )
            else:
                utilities = _eval_round_utilities(
                    before_hp_map,
                    before_alive_map,
                    sim_env.state,
                    cfg,
                    before_gold_map=before_gold_map,
                )
            summary = sim_env.state.last_round_summary or {}
            damages = summary.get("damages", {})
            busted_map = summary.get("busted", {})
            self_alive = sim_env.state.players[obs.seat].alive
            self_busted = (
                1.0
                if bool(busted_map.get(obs.seat, sim_env.state.players[obs.seat].is_busted))
                else 0.0
            )
            if summary and (obs.seat in damages):
                self_won = 1.0 if (self_alive and int(damages[obs.seat]) == 0) else 0.0
            else:
                self_won = 0.0

            for idx, n in enumerate(path):
                n.visits += 1
                eval_seat = n.parent.actor_seat if n.parent is not None else n.actor_seat
                n.value_sum += utilities.get(eval_seat, 0.0)
                if idx == 1:
                    n.win_sum += self_won
                    n.bust_sum += self_busted

            sims_run += 1

        # 4. Aggregate root action stats
        stats_map: Dict[Action, ActionStats] = {}
        best_action = legal_actions[0]
        best_key: Tuple[int, float, int] = (-1, -1e18, 0)
        for act in legal_actions:
            child = root.children.get(act)
            if child is None or child.visits <= 0:
                st = ActionStats(
                    action=act,
                    visits=0,
                    mean_value=0.0,
                    win_rate=0.0,
                    bust_rate=0.0,
                )
            else:
                st = ActionStats(
                    action=act,
                    visits=child.visits,
                    mean_value=child.value_sum / child.visits,
                    win_rate=child.win_sum / child.visits,
                    bust_rate=child.bust_sum / child.visits,
                )
            stats_map[act] = st
            tie_stand = 1 if act.kind == ActionType.STAND else 0
            key = (st.visits, st.mean_value, tie_stand)
            if key > best_key:
                best_key = key
                best_action = act

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ISMCTSResult(
            best_action=best_action,
            action_stats=stats_map,
            simulations_run=sims_run,
            elapsed_ms=elapsed_ms,
        )


class ISMCTSBot:
    """实现 Policy 协议的 4 人牌桌 ISMCTS 智能体（商店阶段复用 HeuristicBot）。"""

    def __init__(
        self,
        db: BlessingDB,
        config: Optional[SimRulesConfig] = None,
        ismcts_config: Optional[ISMCTSConfig] = None,
        env: Optional[WitchcraftBrawlEnv] = None,
        casual_mode: bool = False,
        value_fn: Optional[Callable[[PlayerObservation], float]] = None,
    ) -> None:
        self.db = db
        self.config = config or (env.config if env is not None else SimRulesConfig())
        self.ismcts_config = ismcts_config or ISMCTSConfig()
        self.env = env
        self.casual_mode = bool(casual_mode)
        self.solver = TableISMCTSSolver(
            self.db, self.config, self.ismcts_config, value_fn=value_fn
        )
        self._shop_bot = HeuristicBot(db, env=env)
        self.last_result: Optional[ISMCTSResult] = None
        self.table_decisions: int = 0
        self.total_table_ms: float = 0.0

    def select_action(
        self,
        obs: PlayerObservation,
        legal_actions: list[Action],
        rng: random.Random,
    ) -> Action:
        if len(legal_actions) == 1:
            return legal_actions[0]
        if obs.phase == "TABLE":
            search_obs = _mask_casual_obs(obs) if self.casual_mode else obs
            res = self.solver.search(search_obs, legal_actions, rng)
            self.last_result = res
            self.table_decisions += 1
            self.total_table_ms += res.elapsed_ms
            return res.best_action
        return self._shop_bot.select_action(obs, legal_actions, rng)


def _main() -> None:
    parser = argparse.ArgumentParser(description="《巫术乱斗》4 人牌桌 ISMCTS 基准评测")
    parser.add_argument("--matches", type=int, default=20, help="对局数")
    parser.add_argument("--sims", type=int, default=64, help="单步 ISMCTS 模拟次数")
    parser.add_argument("--mode", type=str, default="full51", help="祝福池模式 (m1|m2|all|full51)")
    parser.add_argument("--seed", type=int, default=100, help="起始随机种子")
    parser.add_argument("--turn-mode", type=str, default="turn_sync", help="牌桌回合模式")
    parser.add_argument("--casual", action="store_true", help="启用休闲不看对手牌库掩码")
    parser.add_argument("--vs-random", action="store_true", help="改为对阵 3 名 RandomBot")
    args = parser.parse_args()

    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    db = BlessingDB(root / "data" / "blessings.json")
    cfg = SimRulesConfig(
        blessing_pool_mode=args.mode,
        table_turn_mode=args.turn_mode,
        shop_time_limit_enabled=True,
    )
    env = WitchcraftBrawlEnv(cfg, db)
    ismcts_cfg = ISMCTSConfig(num_simulations=args.sims)
    bot = ISMCTSBot(db, config=cfg, ismcts_config=ismcts_cfg, env=env, casual_mode=args.casual)
    opps = (
        [RandomBot() for _ in range(3)]
        if args.vs_random
        else [HeuristicBot(db, env=env) for _ in range(3)]
    )
    policies = [bot, *opps]

    wins = 0
    rank_sum = 0
    t0 = time.perf_counter()
    for i in range(args.matches):
        res = run_match(env, policies, seed=args.seed + i)
        rank = res["rankings"][0]
        rank_sum += rank
        if 0 in res["winner_seats"]:
            wins += 1
    total_s = time.perf_counter() - t0
    avg_ms = (bot.total_table_ms / bot.table_decisions) if bot.table_decisions else 0.0
    opp_label = "3x RandomBot" if args.vs_random else "3x HeuristicBot"
    mode_label = "casual(不看牌库)" if args.casual else "hardcore(看牌库)"
    print(
        f"[ISMCTS Benchmark] {mode_label} vs {opp_label} | matches={args.matches} sims={args.sims} "
        f"pool={args.mode} turn_mode={args.turn_mode}\n"
        f"  WinRate={wins}/{args.matches} ({wins / max(1, args.matches) * 100:.1f}%) | "
        f"AvgRank={rank_sum / max(1, args.matches):.2f} | "
        f"Decisions={bot.table_decisions} | AvgDecision={avg_ms:.2f}ms | Total={total_s:.2f}s"
    )


if __name__ == "__main__":
    _main()
