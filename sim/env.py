from __future__ import annotations

from collections import Counter
import copy
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

from core.models import VALID_RANKS, Card, GameState, OpponentScout, OpponentState, ShopItem, Suit
from core.shop_advisor import BlessingDB
from sim.blessings_engine import (
    CHOOSE_SUIT_ORDER,
    DEFAULT_REGISTRY,
    STANDARD_SUITS,
    SUIT_CHOICE_BLESSINGS,
    BlessingRegistry,
    add_gold,
    apply_blessing_suit_choice,
    apply_pre_score_settlement_effects,
    compute_settlement_score,
    ensure_blessing_params,
    is_temp_card,
    process_drawn_card,
    resolve_rewind_choice,
    settle_player_post_effects,
)
from sim.config import SimRulesConfig
from sim.shop_engine import ShopEngine
from sim.state import (
    Action,
    ActionType,
    MatchSimState,
    PendingChoice,
    PlayerObservation,
    PlayerSimState,
    PublicOpponentView,
)

_ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_BLESSINGS_PATH = _ROOT_DIR / "data" / "blessings.json"


_SUIT_CN: Dict[Suit, str] = {
    Suit.SPADES: "黑桃",
    Suit.DIAMONDS: "方块",
    Suit.CLUBS: "梅花",
    Suit.HEARTS: "红桃",
}


def _card_sort_key(c: Card) -> Tuple[str, str, str]:
    return (c.suit, c.rank, c.enchantment or "")


def _suit_counts_cn(cards: List[Card]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    suit_cn = _SUIT_CN
    for c in cards:
        k = suit_cn.get(c.suit)
        if k is not None:
            counts[k] = counts.get(k, 0) + 1
    return counts


class WitchcraftBrawlEnv:
    """《巫术乱斗》Headless 4 人模拟器主状态机。"""

    def __init__(
        self,
        config: Optional[SimRulesConfig] = None,
        db: Optional[BlessingDB] = None,
        registry: Optional[BlessingRegistry] = None,
    ) -> None:
        self.config = config or SimRulesConfig()
        self.db = db or BlessingDB(_DEFAULT_BLESSINGS_PATH)
        self.registry = registry or DEFAULT_REGISTRY
        self.shop_engine = ShopEngine(self.config, self.db)
        self._rng = random.Random(0)
        self.state: MatchSimState = MatchSimState(seed=0)
        self._turn_sync_stage: str = "IDLE"
        self._turn_decisions: Dict[int, ActionType] = {}
        self._turn_participants: List[int] = []
        self._turn_reveal_queue: List[int] = []
        self._turn_reveal_idx: int = 0
        self._initial_pending_queue: List[int] = []
        self._initial_pending_idx: int = 0

        self._match_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def reset(self, seed: int) -> MatchSimState:
        self._rng = random.Random(seed)
        standard_52 = [Card(r, s) for s in STANDARD_SUITS for r in VALID_RANKS]
        if (
            self.config.shared_starter_deck_52
            and self.config.num_players * self.config.init_deck_size <= len(standard_52)
        ):
            pool = list(standard_52)
            self._rng.shuffle(pool)
            size = self.config.init_deck_size
            decks = [
                pool[seat * size : (seat + 1) * size]
                for seat in range(self.config.num_players)
            ]
        else:
            decks = [
                self._rng.sample(standard_52, self.config.init_deck_size)
                for _ in range(self.config.num_players)
            ]
        players: List[PlayerSimState] = []
        for seat in range(self.config.num_players):
            deck = decks[seat]
            players.append(
                PlayerSimState(
                    seat=seat,
                    name=f"P{seat}",
                    alive=True,
                    hp_carrot=self.config.init_hp,
                    hp_max=self.config.init_hp_max,
                    gold=self.config.init_gold,
                    base_point_limit=self.config.init_point_limit,
                    perm_extra_points=0,
                    deck_cards=deck,
                )
            )

        self.state = MatchSimState(
            seed=seed,
            round_num=1,
            turn_num=1,
            phase="TABLE",
            active_seat=0,
            start_player_seat=0,
            turn_visible_snapshot={},
            players=players,
            elimination_order=[],
            winner_seats=[],
            done=False,
            last_round_summary={},
        )
        self._reset_turn_sync_runtime()
        self._start_round()
        return self.state

    def _ordered_seat_indices(self) -> List[int]:
        """返回从本轮起始玩家标识开始、仅含存活玩家的环形顺位。"""
        n = len(self.state.players)
        if n <= 0:
            return []
        start = self.state.start_player_seat % n
        ordered: List[int] = []
        for offset in range(n):
            s = (start + offset) % n
            if self.state.players[s].alive:
                ordered.append(s)
        return ordered

    def _reset_turn_sync_runtime(self) -> None:
        self._turn_sync_stage = "IDLE"
        self._turn_decisions = {}
        self._turn_participants = []
        self._turn_reveal_queue = []
        self._turn_reveal_idx = 0
        self._initial_pending_queue = []
        self._initial_pending_idx = 0

    def _capture_turn_visible_snapshot(self) -> None:
        snapshot: Dict[int, Dict[str, Any]] = {}
        for p in self.state.players:
            if not p.alive:
                continue
            snapshot[p.seat] = {
                "visible_score": p.current_raw_score(),
                "extra_points": p.round_extra_points,
                "round_limit": p.round_limit,
                "decision_done": p.decision_done,
                "is_busted": p.is_busted,
                "hand_count": len(p.hand),
                "hand": list(p.hand),
                "remaining_deck": sorted(p.remaining_deck, key=_card_sort_key),
                "discarded": list(p.discarded),
                "next_card_enchantment": p.remaining_deck[0].enchantment if p.remaining_deck else None,
                "round_score_bonus": p.round_score_bonus,
                "once_per_round_used": sorted(p.once_per_round_used),
            }
        self.state.turn_visible_snapshot = snapshot

    def _rotate_start_player_seat(self) -> None:
        n = len(self.state.players)
        if n <= 0:
            return
        cur = self.state.start_player_seat % n
        for offset in range(1, n + 1):
            s = (cur + offset) % n
            if self.state.players[s].alive:
                self.state.start_player_seat = s
                return

    def _advance_turn_sync_initial_pending(self) -> Optional[Dict[int, float]]:
        while self._initial_pending_idx < len(self._initial_pending_queue):
            s = self._initial_pending_queue[self._initial_pending_idx]
            p = self.state.players[s]
            if p.pending_choice is not None:
                self.state.phase = "TABLE"
                self.state.active_seat = s
                return None
            self._initial_pending_idx += 1
        self._turn_sync_stage = "IDLE"
        return self._begin_turn_sync_decision_phase()

    def _begin_turn_sync_decision_phase(self) -> Optional[Dict[int, float]]:
        self._turn_sync_stage = "DECIDE"
        self._turn_decisions = {}
        self._turn_participants = [
            s for s in self._ordered_seat_indices() if not self.state.players[s].decision_done
        ]
        self._turn_reveal_queue = []
        self._turn_reveal_idx = 0
        return self._advance_turn_sync_decision()

    def _advance_turn_sync_decision(self) -> Optional[Dict[int, float]]:
        for s in self._turn_participants:
            p = self.state.players[s]
            if p.decision_done:
                continue
            if s not in self._turn_decisions:
                self.state.phase = "TABLE"
                self.state.active_seat = s
                return None
        self._turn_reveal_queue = [
            s
            for s in self._turn_participants
            if self._turn_decisions.get(s) == ActionType.DRAW
            and self.state.players[s].alive
            and not self.state.players[s].is_busted
        ]
        self._turn_reveal_idx = 0
        self._turn_sync_stage = "REVEAL"
        return self._advance_turn_sync_reveal()

    def _advance_turn_sync_reveal(self) -> Optional[Dict[int, float]]:
        while self._turn_reveal_idx < len(self._turn_reveal_queue):
            s = self._turn_reveal_queue[self._turn_reveal_idx]
            p = self.state.players[s]
            if not p.alive or p.decision_done or p.is_busted:
                self._turn_reveal_idx += 1
                continue
            if p.pending_choice is not None:
                self.state.active_seat = s
                return None
            if "enlist_check" in p.blessing_ids and len(p.remaining_deck) >= 12:
                cand = p.remaining_deck[:3]
                p.remaining_deck = p.remaining_deck[3:]
                p.pending_choice = PendingChoice(kind="TABLE_ENLIST", cards=cand, meta={})
                self._turn_reveal_idx += 1
                self.state.active_seat = s
                return None
            if not p.remaining_deck:
                self._turn_reveal_idx += 1
                continue
            card = p.remaining_deck.pop(0)
            process_drawn_card(
                p,
                card,
                config=self.config,
                rng=self._rng,
                registry=self.registry,
                is_initial_deal=False,
                all_players=self.state.players,
            )
            self._turn_reveal_idx += 1
            if p.pending_choice is not None:
                self.state.active_seat = s
                return None
        return self._finish_turn_sync_turn()

    def _finish_turn_sync_turn(self) -> Optional[Dict[int, float]]:
        self._capture_turn_visible_snapshot()
        self.state.turn_num += 1
        self._turn_decisions = {}
        self._turn_reveal_queue = []
        self._turn_reveal_idx = 0
        if (
            self.config.max_table_turns_per_round > 0
            and self.state.turn_num > self.config.max_table_turns_per_round
        ):
            self._turn_sync_stage = "IDLE"
            return self._settle_round()
        next_participants = [
            s for s in self._ordered_seat_indices() if not self.state.players[s].decision_done
        ]
        if not next_participants:
            self._turn_sync_stage = "IDLE"
            return self._settle_round()
        self._turn_sync_stage = "DECIDE"
        self._turn_participants = next_participants
        return self._advance_turn_sync_decision()

    def _start_round(self) -> None:
        self._reset_turn_sync_runtime()
        alive_players = [self.state.players[s] for s in self._ordered_seat_indices()]
        for p in alive_players:
            ensure_blessing_params(p, self._rng)
            p.hand = []
            p.discarded = []
            p.round_extra_points = p.perm_extra_points
            p.round_score_bonus = 0
            p.score_override = None
            p.score_override_hand_len = 0
            p.decision_done = False
            p.is_busted = False
            p.once_per_round_used.clear()
            p.kings_triggers_this_round = 0
            p.round_settled_score = 0
            p.revive_triggered_this_round = False
            p.pending_choice = None
            p.round_limit = p.base_point_limit
            p.last_drawn_suit = None
            p.last_drawn_was_portrait = False
            p.temp_cards_this_round = []

        # 先统一派发轮初钩子（含玫瑰等跨玩家干扰），再洗牌，保证对手本轮即可抽到塞入牌。
        for p in alive_players:
            self.registry.dispatch(
                "on_round_start",
                p,
                rng=self._rng,
                config=self.config,
                all_players=self.state.players,
            )
        for p in alive_players:
            p.remaining_deck = list(p.deck_cards)
            self._rng.shuffle(p.remaining_deck)

        for p in alive_players:
            for _ in range(self.config.initial_deal_count):
                if p.remaining_deck and not p.decision_done and p.pending_choice is None:
                    card = p.remaining_deck.pop(0)
                    process_drawn_card(
                        p,
                        card,
                        config=self.config,
                        rng=self._rng,
                        registry=self.registry,
                        is_initial_deal=True,
                        all_players=self.state.players,
                    )

        if self.config.table_turn_mode == "turn_sync":
            self._capture_turn_visible_snapshot()
            pending_seats = [p.seat for p in alive_players if p.pending_choice is not None]
            if pending_seats:
                self._turn_sync_stage = "INIT_PENDING"
                self._initial_pending_queue = pending_seats
                self._initial_pending_idx = 0
                self.state.phase = "TABLE"
                self._advance_turn_sync_initial_pending()
            else:
                self._begin_turn_sync_decision_phase()
        else:
            nxt = next(
                (
                    s
                    for s in self._ordered_seat_indices()
                    if not self.state.players[s].decision_done
                ),
                None,
            )
            if nxt is None:
                self._settle_round()
            else:
                self.state.phase = "TABLE"
                self.state.active_seat = nxt

    def current_actor(self) -> Optional[int]:
        if self.state.done or self.state.phase == "DONE":
            return None
        return self.state.active_seat

    def _is_change_card(self, title: str) -> bool:
        return any(k in title for k in self.config.change_card_types)

    def _match_shop_blessing(self, item: ShopItem) -> Optional[Dict[str, Any]]:
        key = item.title
        if key in self._match_cache:
            return self._match_cache[key]
        res = self.db.match_name(item.title) or self.db.match_by_description(
            f"{item.title} {item.description}"
        )
        self._match_cache[key] = res
        return res

    def shop_action_time_cost(self, player: PlayerSimState, action: Action) -> float:
        """商店分动作动画耗时预算（秒）。子选择/结束商店为 0，避免卡死在子面板。"""
        costs = self.config.shop_action_time_costs
        if action.kind == ActionType.TOGGLE_LOCK:
            return float(costs.get("lock", 0.0))
        if action.kind == ActionType.REFRESH:
            return float(costs.get("refresh", 0.0))
        if action.kind == ActionType.BUY_SLOT:
            if action.arg is None:
                return 0.0
            idx = int(action.arg)
            if idx < 0 or idx >= len(player.shop_items):
                return 0.0
            it = player.shop_items[idx]
            if it is None:
                return 0.0
            matched = self._match_shop_blessing(it)
            if matched is not None:
                if matched.get("id") in SUIT_CHOICE_BLESSINGS:
                    return float(costs.get("buy_suit_blessing", 0.0))
                return float(costs.get("buy_blessing", 0.0))
            if self._is_change_card(it.title):
                return float(costs.get("buy_change", 0.0))
            return float(costs.get("buy_pack", 0.0))
        return 0.0

    def legal_actions(self, seat: int) -> list[Action]:
        if self.state.done or self.state.phase == "DONE":
            return []
        if seat < 0 or seat >= len(self.state.players):
            return []
        p = self.state.players[seat]
        if not p.alive:
            return []

        if self.state.phase == "TABLE":
            if p.decision_done:
                return []
            if p.pending_choice is not None:
                if p.pending_choice.kind == "TABLE_REWIND":
                    return [Action(ActionType.REWIND_KEEP), Action(ActionType.REWIND_DISCARD)]
                if p.pending_choice.kind == "TABLE_ENLIST":
                    return [
                        Action(ActionType.ENLIST_PICK, i)
                        for i in range(len(p.pending_choice.cards))
                    ]
                return []

            if self.config.table_turn_mode == "turn_sync":
                if self._turn_sync_stage != "DECIDE" or seat in self._turn_decisions:
                    return []

            has_disarmament = "disarmament" in p.blessing_ids
            hand_limit = (
                self.config.disarmament_hand_limit
                if has_disarmament
                else self.config.regular_hand_limit
            )
            can_draw = (len(p.remaining_deck) > 0) and (
                has_disarmament or len(p.hand) < hand_limit
            )
            acts: list[Action] = []
            if can_draw:
                acts.append(Action(ActionType.DRAW))
            acts.append(Action(ActionType.STAND))
            return acts

        if self.state.phase == "SHOP":
            if p.shop_done:
                return []
            if p.pending_choice is not None:
                if p.pending_choice.kind == "SHOP_PACK":
                    acts = [
                        Action(ActionType.PACK_PICK, i)
                        for i in range(len(p.pending_choice.cards))
                    ]
                    acts.append(Action(ActionType.PACK_SKIP))
                    return acts
                if p.pending_choice.kind == "SHOP_TARGET":
                    idxs = p.pending_choice.meta.get("deck_indices")
                    if idxs is None:
                        idxs = list(range(len(p.deck_cards)))
                    return [
                        Action(ActionType.SELECT_CARD, int(i)) for i in idxs
                    ] + [Action(ActionType.SELECT_CARD_SKIP)]
                if p.pending_choice.kind == "SHOP_CHANGE_EFFECT":
                    effects = p.pending_choice.meta.get("effects", [])
                    return [
                        Action(ActionType.CHANGE_EFFECT_PICK, i)
                        for i in range(len(effects))
                    ] + [Action(ActionType.CHANGE_EFFECT_SKIP)]
                if p.pending_choice.kind == "SHOP_CHOOSE_SUIT":
                    return [Action(ActionType.CHOOSE_SUIT, i) for i in range(4)]
                return []

            if p.shop_actions_taken >= self.config.max_shop_actions_per_round:
                return [Action(ActionType.FINISH_SHOP)]

            acts = []
            reg_slots = self.shop_engine.count_regular_slots(p)
            for slot_idx in range(len(p.shop_items)):
                it = p.shop_items[slot_idx]
                if it is None:
                    continue
                price = it.price if it.price is not None else 0
                matched = self._match_shop_blessing(it)
                is_reg_blessing = bool(matched is not None and matched.get("occupies_slot", True))
                already_owned = bool(matched is not None and matched["id"] in p.blessing_ids)
                can_target = (not self._is_change_card(it.title)) or (len(p.deck_cards) > 0)
                if p.gold >= price and can_target and not already_owned:
                    if (not is_reg_blessing) or (reg_slots < self.config.regular_blessing_slots):
                        acts.append(Action(ActionType.BUY_SLOT, slot_idx))
                acts.append(Action(ActionType.TOGGLE_LOCK, slot_idx))

            ref_cost = self.shop_engine.refresh_cost(p)
            if p.gold >= ref_cost:
                acts.append(Action(ActionType.REFRESH))
            acts.append(Action(ActionType.FINISH_SHOP))
            if self.config.shop_time_limit_enabled:
                rem = p.shop_time_remaining
                acts = [
                    a
                    for a in acts
                    if a.kind == ActionType.FINISH_SHOP
                    or self.shop_action_time_cost(p, a) <= rem + 1e-9
                ]
            return acts

        return []

    def _find_next_table_actor(self, cur_seat: int) -> Optional[int]:
        n = len(self.state.players)
        for offset in range(1, n + 1):
            s = (cur_seat + offset) % n
            p = self.state.players[s]
            if p.alive and not p.decision_done:
                if s <= cur_seat:
                    self.state.turn_num += 1
                    if (
                        self.config.max_table_turns_per_round > 0
                        and self.state.turn_num > self.config.max_table_turns_per_round
                    ):
                        return None
                return s
        return None

    def _settle_round(self) -> Dict[int, float]:
        rewards: Dict[int, float] = {s: 0.0 for s in range(self.config.num_players)}
        self._reset_turn_sync_runtime()
        alive_players = [self.state.players[s] for s in self._ordered_seat_indices()]
        if not alive_players:
            self._finalize_match(rewards)
            return rewards

        # 1. 先执行计分前手牌变动类结算（如「7的膨胀」删非7牌后按剩余手牌算分；爆牌亦删牌但不复活），再算有效分
        for p in alive_players:
            apply_pre_score_settlement_effects(p, self.config, self._rng, self.registry)
            settled, cluster_gold = compute_settlement_score(p, self.config)
            p.round_settled_score = settled
            if cluster_gold:
                add_gold(p, cluster_gold)
            # 三位魔王：未爆牌且手牌恰好为 J/Q/K 时，恢复 2 萝卜点（先回血再扣血，与复生一致）
            if (
                not p.is_busted
                and "three_demon_kings" in p.blessing_ids
                and len(p.hand) == 3
                and {c.rank for c in p.hand} == {"J", "Q", "K"}
            ):
                p.hp_carrot = min(p.hp_max, p.hp_carrot + 2)

        # 2. 判定本轮扣血对象
        valid_scores = [p.round_settled_score for p in alive_players if not p.is_busted]
        max_valid = max(valid_scores) if valid_scores else None
        top_scorers = (
            [p for p in alive_players if (not p.is_busted) and p.round_settled_score == max_valid]
            if max_valid is not None
            else []
        )

        damaged_seats: set[int] = set()
        mode = self.config.tie_top_damage_mode
        if mode == "strict_unique_winner":
            if len(top_scorers) == 1:
                win_seat = top_scorers[0].seat
                damaged_seats = {p.seat for p in alive_players if p.seat != win_seat}
            else:
                damaged_seats = {p.seat for p in alive_players}
        elif mode == "all_bust_no_damage":
            if max_valid is not None:
                damaged_seats = {p.seat for p in alive_players if p not in top_scorers}
        else:  # "no_damage" (默认)
            if max_valid is None:
                damaged_seats = {p.seat for p in alive_players}
            else:
                damaged_seats = {p.seat for p in alive_players if p not in top_scorers}

        # 3. 扣血（复生回血已在触发瞬间先回血） + 结算后手牌附术成长 + 发金块
        penalty = self.config.failure_penalty(self.state.round_num)
        damages_map: Dict[int, int] = {}
        for p in alive_players:
            dmg = penalty if p.seat in damaged_seats else 0
            hp_loss = min(p.hp_carrot, dmg)
            p.hp_carrot = max(0, p.hp_carrot - dmg)
            damages_map[p.seat] = hp_loss

            if self.config.step_reward_shaping:
                if hp_loss == 0:
                    rewards[p.seat] += 0.03
                else:
                    rewards[p.seat] -= 0.02 * hp_loss

            settle_player_post_effects(p, self.config, self._rng, self.registry)

        win_gold = self.config.win_gold_for_round(self.state.round_num)
        bust_gold = int(self.config.busted_gold_when_winner_exists)
        gold_gains: Dict[int, int] = {}
        if self.config.loser_gold_mode == "flat_loser":
            for p in alive_players:
                if p.is_busted and max_valid is not None:
                    g = bust_gold
                elif p.seat in damaged_seats or p.is_busted or (max_valid is not None and p.round_settled_score < max_valid):
                    g = max(3, win_gold - 2)
                else:
                    g = win_gold
                gold_gains[p.seat] = add_gold(p, g)
        else:  # "rank_gradient"
            for p in alive_players:
                if p.is_busted and max_valid is not None:
                    g = bust_gold
                else:
                    strictly_higher = sum(
                        1 for other in alive_players if other.round_settled_score > p.round_settled_score
                    )
                    g = max(3, win_gold - strictly_higher)
                gold_gains[p.seat] = add_gold(p, g)

        # 4. 牌库回笼（保留本轮所有附术与改牌变更）
        for p in alive_players:
            permanent = [
                c
                for c in (list(p.hand) + list(p.remaining_deck) + list(p.discarded))
                if not is_temp_card(c)
            ]
            p.deck_cards = permanent
            p.hand = []
            p.discarded = []
            p.remaining_deck = list(p.deck_cards)
            p.temp_cards_this_round = []

        # 5. 淘汰判定
        eliminated_now: List[int] = []
        for p in alive_players:
            if p.hp_carrot <= 0:
                p.alive = False
                p.eliminated_round = self.state.round_num
                self.state.elimination_order.append(p.seat)
                eliminated_now.append(p.seat)

        self.state.last_round_summary = {
            "round_num": self.state.round_num,
            "penalty": penalty,
            "scores": {p.seat: p.round_settled_score for p in alive_players},
            "busted": {p.seat: p.is_busted for p in alive_players},
            "damages": damages_map,
            "gold_gains": gold_gains,
            "eliminated": eliminated_now,
        }

        remaining_alive = [p for p in self.state.players if p.alive]
        if len(remaining_alive) <= 1 or self.state.round_num >= self.config.max_rounds:
            self._finalize_match(rewards)
            return rewards

        # 6. 进入商店阶段
        self._rotate_start_player_seat()
        self.state.phase = "SHOP"
        for p in remaining_alive:
            p.shop_done = False
            p.shop_refresh_count = 0
            p.shop_actions_taken = 0
            p.shop_time_remaining = float(self.config.shop_time_budget_sec)
            p.bought_regular_blessing_this_round = False
            p.pending_choice = None
            self.registry.dispatch("on_enter_shop", p, rng=self._rng, config=self.config)
            p.deck_cards.sort(key=_card_sort_key)
            p.remaining_deck = list(p.deck_cards)
            p.shop_items = self.shop_engine.generate_shop(
                p, self._rng, preserve_locked=True, round_num=self.state.round_num
            )
            self.shop_engine.sync_regular_blessing_prices(p)

        self.state.active_seat = remaining_alive[0].seat
        return rewards

    def _finalize_match(self, rewards: Dict[int, float]) -> None:
        self.state.done = True
        self.state.phase = "DONE"
        self.state.active_seat = None

        def _rank_key(p: PlayerSimState) -> Tuple[int, int, int, int, int, int]:
            return (
                1 if p.alive else 0,
                p.hp_carrot,
                p.eliminated_round if p.eliminated_round is not None else 999,
                p.round_settled_score,
                p.gold,
                -p.seat,
            )

        ranked = sorted(self.state.players, key=_rank_key, reverse=True)
        self.state.winner_seats = [ranked[0].seat] if ranked else []
        for rank_idx, p in enumerate(ranked):
            if rank_idx < len(self.config.terminal_rank_rewards):
                rewards[p.seat] += self.config.terminal_rank_rewards[rank_idx]

    def step(
        self, seat: int, action: Action
    ) -> tuple[MatchSimState, dict[int, float], bool, dict[str, Any]]:
        if self.state.done or self.state.phase == "DONE":
            raise ValueError("Match is already finished.")
        if self.state.active_seat != seat:
            raise ValueError(f"Not seat {seat}'s turn (active_seat={self.state.active_seat}).")

        legal = self.legal_actions(seat)
        if action not in legal:
            raise ValueError(f"Illegal action {action} for seat {seat}. Legal={legal}")

        p = self.state.players[seat]
        rewards: Dict[int, float] = {s: 0.0 for s in range(self.config.num_players)}
        info: Dict[str, Any] = {"phase": self.state.phase, "round_num": self.state.round_num}

        if self.state.phase == "TABLE":
            is_turn_sync = self.config.table_turn_mode == "turn_sync"
            round_rewards: Optional[Dict[int, float]] = None
            if p.pending_choice is not None:
                if p.pending_choice.kind == "TABLE_REWIND":
                    res = resolve_rewind_choice(
                        p,
                        keep=(action.kind == ActionType.REWIND_KEEP),
                        config=self.config,
                        rng=self._rng,
                        registry=self.registry,
                        all_players=self.state.players,
                    )
                    info["effect"] = res
                elif p.pending_choice.kind == "TABLE_ENLIST":
                    idx = int(action.arg)  # type: ignore[arg-type]
                    cards = p.pending_choice.cards
                    chosen = cards[idx]
                    others = [c for j, c in enumerate(cards) if j != idx]
                    p.remaining_deck.extend(others)
                    p.pending_choice = None
                    res = process_drawn_card(
                        p,
                        chosen,
                        config=self.config,
                        rng=self._rng,
                        registry=self.registry,
                        is_initial_deal=False,
                        all_players=self.state.players,
                    )
                    info["effect"] = res
                if is_turn_sync:
                    if p.pending_choice is None:
                        if self._turn_sync_stage == "INIT_PENDING":
                            self._initial_pending_idx += 1
                            round_rewards = self._advance_turn_sync_initial_pending()
                        elif self._turn_sync_stage == "REVEAL":
                            round_rewards = self._advance_turn_sync_reveal()
                        elif self._turn_sync_stage == "DECIDE":
                            round_rewards = self._advance_turn_sync_decision()
                    else:
                        self.state.active_seat = seat
            else:
                if action.kind == ActionType.STAND:
                    p.decision_done = True
                    if is_turn_sync:
                        self._turn_decisions[seat] = ActionType.STAND
                        round_rewards = self._advance_turn_sync_decision()
                elif action.kind == ActionType.DRAW:
                    if is_turn_sync:
                        self._turn_decisions[seat] = ActionType.DRAW
                        round_rewards = self._advance_turn_sync_decision()
                    else:
                        if "enlist_check" in p.blessing_ids and len(p.remaining_deck) >= 12:
                            cand = p.remaining_deck[:3]
                            p.remaining_deck = p.remaining_deck[3:]
                            p.pending_choice = PendingChoice(
                                kind="TABLE_ENLIST", cards=cand, meta={}
                            )
                            info["effect"] = {"pending": "TABLE_ENLIST"}
                        else:
                            card = p.remaining_deck.pop(0)
                            res = process_drawn_card(
                                p,
                                card,
                                config=self.config,
                                rng=self._rng,
                                registry=self.registry,
                                is_initial_deal=False,
                                all_players=self.state.players,
                            )
                            info["effect"] = res

            if is_turn_sync:
                if round_rewards is not None:
                    for k, v in round_rewards.items():
                        rewards[k] += v
                    info["round_settled"] = True
            else:
                if p.pending_choice is not None:
                    self.state.active_seat = seat
                else:
                    nxt = self._find_next_table_actor(seat)
                    if nxt is None:
                        round_rewards = self._settle_round()
                        for k, v in round_rewards.items():
                            rewards[k] += v
                        info["round_settled"] = True
                    else:
                        self.state.active_seat = nxt

        elif self.state.phase == "SHOP":
            if p.pending_choice is not None:
                if p.pending_choice.kind == "SHOP_PACK":
                    if action.kind == ActionType.PACK_PICK:
                        chosen = p.pending_choice.cards[int(action.arg)]  # type: ignore[arg-type]
                        p.deck_cards.append(chosen)
                        self.registry.dispatch(
                            "on_card_acquired",
                            p,
                            card=chosen,
                            rng=self._rng,
                            config=self.config,
                        )
                        p.deck_cards.sort(key=_card_sort_key)
                        p.remaining_deck = list(p.deck_cards)
                    p.pending_choice = None
                elif p.pending_choice.kind == "SHOP_TARGET":
                    change_title = str(p.pending_choice.meta.get("change_title", ""))
                    if action.kind == ActionType.SELECT_CARD_SKIP:
                        p.pending_choice = None
                        info["effect"] = {"skipped": "SHOP_TARGET"}
                    else:
                        deck_idx = int(action.arg)  # type: ignore[arg-type]
                        effects = list(p.pending_choice.meta.get("effects") or [])
                        if not effects:
                            effects = self.shop_engine.generate_change_effects(
                                change_title, self._rng, len(p.deck_cards)
                            )
                        p.pending_choice = PendingChoice(
                            kind="SHOP_CHANGE_EFFECT",
                            cards=[p.deck_cards[deck_idx]],
                            meta={
                                "change_title": change_title,
                                "target_index": deck_idx,
                                "effects": effects,
                            },
                        )
                        info["effect"] = {
                            "target_index": deck_idx,
                            "effects": [e[2] for e in effects],
                        }
                elif p.pending_choice.kind == "SHOP_CHANGE_EFFECT":
                    change_title = str(p.pending_choice.meta.get("change_title", ""))
                    if action.kind == ActionType.CHANGE_EFFECT_SKIP:
                        p.pending_choice = None
                        info["effect"] = {"skipped": "SHOP_CHANGE_EFFECT"}
                    else:
                        pick_idx = int(action.arg)  # type: ignore[arg-type]
                        effects = p.pending_choice.meta.get("effects", [])
                        target_idx = int(p.pending_choice.meta.get("target_index", 0))
                        effect = tuple(effects[pick_idx])
                        new_card = self.shop_engine.apply_change_effect(
                            p, target_idx, effect  # type: ignore[arg-type]
                        )
                        p.pending_choice = None
                        info["effect"] = {
                            "change_title": change_title,
                            "effect": effect,
                            "new_card": new_card,
                        }
                elif p.pending_choice.kind == "SHOP_CHOOSE_SUIT":
                    bid = str(p.pending_choice.meta.get("blessing_id", ""))
                    bname = str(p.pending_choice.meta.get("blessing_name", bid))
                    suit_idx = int(action.arg)  # type: ignore[arg-type]
                    chosen_suit = CHOOSE_SUIT_ORDER[suit_idx]
                    suit_res = apply_blessing_suit_choice(p, bid, chosen_suit, self._rng)
                    p.deck_cards.sort(key=_card_sort_key)
                    p.remaining_deck = list(p.deck_cards)
                    p.pending_choice = None
                    info["effect"] = {
                        "blessing_id": bid,
                        "blessing_name": bname,
                        "suit": chosen_suit.value,
                        "morph": suit_res.get("morph"),
                        "base_point_limit_delta": suit_res.get("base_point_limit_delta", 0),
                    }
            else:
                shop_time_cost = (
                    self.shop_action_time_cost(p, action)
                    if self.config.shop_time_limit_enabled
                    else 0.0
                )
                if action.kind == ActionType.FINISH_SHOP:
                    p.shop_done = True
                elif action.kind == ActionType.TOGGLE_LOCK:
                    p.shop_actions_taken += 1
                    idx = int(action.arg)  # type: ignore[arg-type]
                    if len(p.shop_locked) < len(p.shop_items):
                        p.shop_locked.extend(
                            [False] * (len(p.shop_items) - len(p.shop_locked))
                        )
                    p.shop_locked[idx] = not p.shop_locked[idx]
                    old = p.shop_items[idx]
                    if old is not None:
                        p.shop_items[idx] = ShopItem(
                            slot_index=old.slot_index,
                            title=old.title,
                            description=old.description,
                            price=old.price,
                            discount_pct=old.discount_pct,
                            is_locked=p.shop_locked[idx],
                        )
                elif action.kind == ActionType.REFRESH:
                    p.shop_actions_taken += 1
                    cost = self.shop_engine.refresh_cost(p)
                    p.gold -= cost
                    p.shop_refresh_count += 1
                    p.shop_items = self.shop_engine.generate_shop(
                        p,
                        self._rng,
                        preserve_locked=True,
                        round_num=self.state.round_num,
                    )
                    self.shop_engine.sync_regular_blessing_prices(p)
                elif action.kind == ActionType.BUY_SLOT:
                    p.shop_actions_taken += 1
                    idx = int(action.arg)  # type: ignore[arg-type]
                    it = p.shop_items[idx]
                    if it is None:
                        raise ValueError(f"Slot {idx} is empty.")
                    price = it.price if it.price is not None else 0
                    p.gold -= price
                    p.shop_items[idx] = None
                    if len(p.shop_locked) <= idx:
                        p.shop_locked.extend([False] * (idx + 1 - len(p.shop_locked)))
                    p.shop_locked[idx] = False

                    matched = self._match_shop_blessing(it)
                    if matched is not None:
                        bid = matched["id"]
                        p.blessing_ids.append(bid)
                        effect_info: Dict[str, Any] = {
                            "blessing_id": bid,
                            "blessing_name": matched.get("name", bid),
                            "occupies_slot": bool(matched.get("occupies_slot", True)),
                        }
                        if bid in SUIT_CHOICE_BLESSINGS:
                            # 真实玩家主动选色：不自动随机选色，进入商店内联 SHOP_CHOOSE_SUIT。
                            p.pending_choice = PendingChoice(
                                kind="SHOP_CHOOSE_SUIT",
                                cards=[],
                                meta={
                                    "blessing_id": bid,
                                    "blessing_name": matched.get("name", bid),
                                },
                            )
                            effect_info["pending"] = "SHOP_CHOOSE_SUIT"
                        else:
                            self.registry.dispatch_single(
                                bid,
                                "on_acquire",
                                p,
                                rng=self._rng,
                                config=self.config,
                            )
                        if (
                            bool(matched.get("occupies_slot", True))
                            and not p.bought_regular_blessing_this_round
                        ):
                            p.bought_regular_blessing_this_round = True
                            old_price = self.config.regular_blessing_half_price
                            new_price = self.config.regular_blessing_price
                            self.shop_engine.sync_regular_blessing_prices(p)
                            effect_info["first_buy_half_price_bumped"] = True
                            effect_info["old_regular_price"] = old_price
                            effect_info["new_regular_price"] = new_price
                        info["effect"] = effect_info
                    elif self._is_change_card(it.title):
                        deck_n = len(p.deck_cards)
                        idxs = sorted(
                            self._rng.sample(range(deck_n), min(7, deck_n))
                        )
                        effects = self.shop_engine.generate_change_effects(
                            it.title, self._rng, deck_n
                        )
                        p.pending_choice = PendingChoice(
                            kind="SHOP_TARGET",
                            cards=[p.deck_cards[i] for i in idxs],
                            meta={
                                "change_title": it.title,
                                "deck_indices": idxs,
                                "effects": effects,
                            },
                        )
                    else:
                        cands = self.shop_engine.generate_pack_candidates(it.title, self._rng)
                        p.pending_choice = PendingChoice(
                            kind="SHOP_PACK",
                            cards=cands,
                            meta={"pack_title": it.title},
                        )
                    self.registry.dispatch(
                        "on_shop_buy",
                        p,
                        rng=self._rng,
                        config=self.config,
                        item=it,
                    )

                if action.kind in (
                    ActionType.TOGGLE_LOCK,
                    ActionType.REFRESH,
                    ActionType.BUY_SLOT,
                ):
                    p.shop_time_remaining = max(
                        0.0, round(p.shop_time_remaining - shop_time_cost, 3)
                    )

            if p.pending_choice is not None or not p.shop_done:
                self.state.active_seat = seat
            else:
                nxt = next(
                    (pl.seat for pl in self.state.players if pl.alive and not pl.shop_done),
                    None,
                )
                if nxt is not None:
                    self.state.active_seat = nxt
                else:
                    self.state.round_num += 1
                    self.state.turn_num = 1
                    self.state.phase = "TABLE"
                    self._start_round()

        return self.state, rewards, self.state.done, info

    def observe(
        self,
        seat: int,
        mode: str = "public",
        opponent_deck_known: bool = True,
        opponent_top_enchant_known: bool = True,
    ) -> PlayerObservation:
        if mode not in ("public", "oracle"):
            raise ValueError(f"Unsupported observation mode: {mode}")
        p = self.state.players[seat]
        deck_known_flag = bool(opponent_deck_known)
        top_ench_known_flag = bool(opponent_top_enchant_known)
        is_table = self.state.phase == "TABLE"
        is_turn_sync = self.config.table_turn_mode == "turn_sync"
        hide_opp_score = is_table and self.config.table_turn_mode == "simultaneous"
        snapshot_map = self.state.turn_visible_snapshot if (is_table and is_turn_sync) else None
        players = self.state.players
        n_players = len(players)
        sort_key = _card_sort_key

        opps: List[PublicOpponentView] = []
        for idx in range(1, n_players):
            opp = players[(seat + idx) % n_players]
            if is_table:
                if is_turn_sync:
                    snap = snapshot_map.get(opp.seat) if snapshot_map is not None else None
                    if snap is not None:
                        vis_score = snap["visible_score"]
                        opp_limit = int(snap["round_limit"])
                        opp_extra = int(snap["extra_points"])
                        opp_done = bool(snap["decision_done"])
                        opp_busted = bool(snap["is_busted"])
                        opp_hand_cnt = int(snap["hand_count"])
                        opp_hand = list(snap["hand"])
                        opp_rem = list(snap["remaining_deck"]) if deck_known_flag else []
                        opp_disc = list(snap["discarded"]) if deck_known_flag else []
                        opp_next_ench = snap["next_card_enchantment"] if top_ench_known_flag else None
                        opp_score_bonus = int(snap["round_score_bonus"])
                        opp_once_used = list(snap.get("once_per_round_used", []))
                    else:
                        vis_score = None
                        opp_limit = opp.round_limit
                        opp_extra = opp.round_extra_points
                        opp_done = False
                        opp_busted = False
                        opp_hand_cnt = 0
                        opp_hand = []
                        opp_rem = sorted(opp.deck_cards, key=sort_key) if deck_known_flag else []
                        opp_disc = []
                        opp_next_ench = None
                        opp_score_bonus = 0
                        opp_once_used = []
                elif hide_opp_score:
                    vis_score = None
                    opp_limit = opp.round_limit
                    opp_extra = opp.round_extra_points
                    opp_done = False
                    opp_busted = False
                    opp_hand_cnt = 0
                    opp_hand = []
                    opp_rem = sorted(opp.deck_cards, key=sort_key) if deck_known_flag else []
                    opp_disc = []
                    opp_next_ench = None
                    opp_score_bonus = 0
                    opp_once_used = []
                else:
                    vis_score = opp.current_raw_score()
                    opp_limit = opp.round_limit
                    opp_extra = opp.round_extra_points
                    opp_done = opp.decision_done
                    opp_busted = opp.is_busted
                    opp_hand_cnt = len(opp.hand)
                    opp_hand = list(opp.hand)
                    opp_rem = sorted(opp.remaining_deck, key=sort_key) if deck_known_flag else []
                    opp_disc = list(opp.discarded) if deck_known_flag else []
                    opp_next_ench = (
                        opp.remaining_deck[0].enchantment
                        if (top_ench_known_flag and opp.remaining_deck)
                        else None
                    )
                    opp_score_bonus = opp.round_score_bonus
                    opp_once_used = sorted(opp.once_per_round_used)
            else:
                vis_score = opp.round_settled_score
                opp_limit = opp.base_point_limit
                opp_extra = opp.perm_extra_points
                opp_done = opp.shop_done
                opp_busted = False
                opp_hand_cnt = 0
                opp_hand = []
                opp_rem = sorted(opp.deck_cards, key=sort_key) if deck_known_flag else []
                opp_disc = []
                opp_next_ench = None
                opp_score_bonus = 0
                opp_once_used = []

            opp_suit_counts = _suit_counts_cn(opp.deck_cards) if deck_known_flag else {}

            opps.append(
                PublicOpponentView(
                    seat=opp.seat,
                    name=opp.name,
                    alive=opp.alive,
                    hp_carrot=opp.hp_carrot,
                    hp_max=opp.hp_max,
                    gold=opp.gold,
                    point_limit=opp_limit,
                    extra_points=opp_extra,
                    visible_score=vis_score,
                    decision_done=opp_done,
                    is_busted=opp_busted,
                    blessing_ids=list(opp.blessing_ids),
                    deck_total=len(opp.deck_cards),
                    suit_counts=opp_suit_counts,
                    hand_count=opp_hand_cnt,
                    deck_known=deck_known_flag,
                    top_enchant_known=top_ench_known_flag,
                    hand=opp_hand,
                    remaining_deck=opp_rem,
                    discarded=opp_disc,
                    next_card_enchantment=opp_next_ench,
                    blessing_params=dict(opp.blessing_params),
                    round_score_bonus=opp_score_bonus,
                    once_per_round_used=opp_once_used,
                )
            )

        next_ench = p.remaining_deck[0].enchantment if (self.state.phase == "TABLE" and p.remaining_deck) else None
        pending_copy = copy.deepcopy(p.pending_choice) if p.pending_choice is not None else None
        shop_copy = [
            ShopItem(it.slot_index, it.title, it.description, it.price, it.discount_pct, it.is_locked)
            if it is not None
            else None
            for it in p.shop_items
        ]
        shop_locked_copy = list(p.shop_locked)
        if len(shop_locked_copy) < len(p.shop_items):
            shop_locked_copy.extend([False] * (len(p.shop_items) - len(shop_locked_copy)))

        return PlayerObservation(
            seat=p.seat,
            name=p.name,
            round_num=self.state.round_num,
            turn_num=self.state.turn_num,
            phase=self.state.phase,
            failure_penalty=self.config.failure_penalty(self.state.round_num),
            alive=p.alive,
            hp_carrot=p.hp_carrot,
            hp_max=p.hp_max,
            gold=p.gold,
            base_point_limit=p.base_point_limit,
            perm_extra_points=p.perm_extra_points,
            round_limit=p.round_limit if self.state.phase == "TABLE" else p.base_point_limit,
            round_extra_points=p.round_extra_points if self.state.phase == "TABLE" else p.perm_extra_points,
            current_score=p.current_raw_score() if self.state.phase == "TABLE" else 0,
            is_busted=p.is_busted,
            decision_done=p.decision_done,
            hand=list(p.hand),
            deck_cards=sorted(p.deck_cards, key=_card_sort_key),
            remaining_deck=sorted(p.remaining_deck, key=_card_sort_key),
            discarded=list(p.discarded),
            next_card_enchantment=next_ench,
            blessing_ids=list(p.blessing_ids),
            blessing_params=dict(p.blessing_params),
            shop_items=shop_copy,
            shop_locked=shop_locked_copy,
            shop_refresh_count=p.shop_refresh_count,
            shop_refresh_cost=self.shop_engine.refresh_cost(p),
            shop_done=p.shop_done,
            bought_regular_blessing_this_round=p.bought_regular_blessing_this_round,
            pending_choice=pending_copy,
            opponents=opps,
            obs_mode=mode,
            oracle_state=copy.deepcopy(self.state) if mode == "oracle" else None,
            round_score_bonus=p.round_score_bonus if self.state.phase == "TABLE" else 0,
            shop_time_remaining=float(p.shop_time_remaining),
            revive_used_this_round=bool(
                p.revive_triggered_this_round or ("revive_buff" in p.once_per_round_used)
            ),
            once_per_round_used=sorted(p.once_per_round_used) if self.state.phase == "TABLE" else [],
            start_player_seat=int(self.state.start_player_seat),
        )

    def to_game_state(self, seat: int) -> GameState:
        obs = self.observe(seat, mode="public")
        return observation_to_game_state(obs, self.db, self.config.regular_blessing_slots)


def observation_to_game_state(
    obs: PlayerObservation,
    db: BlessingDB,
    regular_blessing_slots: int = 4,
) -> GameState:
    """将 PlayerObservation 零摩擦桥接为 core.models.GameState，供 solve_turn / evaluate_shop_plan 直接使用。"""
    blessing_names = [db.by_id[bid]["name"] for bid in obs.blessing_ids if bid in db.by_id]
    reg_slots = sum(
        1 for bid in obs.blessing_ids if db.by_id.get(bid, {}).get("occupies_slot", True)
    )

    seat_labels = ("top", "left", "right")
    opp_states: Dict[str, OpponentState] = {}
    scouted: Dict[str, OpponentScout] = {}

    for idx, ov in enumerate(obs.opponents):
        if not ov.alive:
            continue
        label = seat_labels[idx] if idx < len(seat_labels) else f"opp_{ov.seat}"
        opp_states[label] = OpponentState(
            seat=label,
            name=ov.name,
            visible_score=ov.visible_score,
            extra_points=ov.extra_points,
            point_limit=ov.point_limit,
            decision_done=ov.decision_done,
            is_busted=ov.is_busted,
        )
        scouted[ov.name] = OpponentScout(
            name=ov.name,
            hp_carrot=ov.hp_carrot,
            hp_max=ov.hp_max,
            gold=ov.gold,
            point_limit=ov.point_limit,
            extra_points=ov.extra_points,
            blessing_ids=list(ov.blessing_ids),
            blessing_names=[db.by_id[bid]["name"] for bid in ov.blessing_ids if bid in db.by_id],
            deck_total=ov.deck_total,
            suit_counts=dict(ov.suit_counts),
            deck_cards=[],
            last_tab="blessings",
        )

    if obs.phase == "TABLE":
        next_skin: Optional[str]
        if obs.remaining_deck:
            next_skin = (
                obs.next_card_enchantment
                if obs.next_card_enchantment is not None
                else "none"
            )
        else:
            next_skin = None
        return GameState(
            round_num=obs.round_num,
            turn_num=obs.turn_num,
            failure_penalty=obs.failure_penalty,
            hp_carrot=obs.hp_carrot,
            hp_max=obs.hp_max,
            gold=obs.gold,
            point_limit=obs.round_limit,
            extra_points=obs.round_extra_points,
            current_score_ocr=obs.current_score,
            hand=list(obs.hand),
            hand_suits_known=True,
            remaining_deck=list(obs.remaining_deck),
            discarded=list(obs.discarded),
            deck_count_ocr=len(obs.remaining_deck),
            next_card_enchantment=next_skin,
            blessing_ids=list(obs.blessing_ids),
            blessing_names=blessing_names,
            blessing_count_ocr=reg_slots,
            blessing_count_max=regular_blessing_slots,
            opponents=opp_states,
            scouted_opponents=scouted,
            revive_used_this_round=obs.revive_used_this_round,
        )

    return GameState(
        round_num=obs.round_num,
        turn_num=obs.turn_num,
        failure_penalty=obs.failure_penalty,
        hp_carrot=obs.hp_carrot,
        hp_max=obs.hp_max,
        gold=obs.gold,
        point_limit=obs.base_point_limit,
        extra_points=obs.perm_extra_points,
        hand=[],
        hand_suits_known=True,
        remaining_deck=list(obs.deck_cards),
        discarded=[],
        deck_count_ocr=len(obs.deck_cards),
        next_card_enchantment=None,
        blessing_ids=list(obs.blessing_ids),
        blessing_names=blessing_names,
        blessing_count_ocr=reg_slots,
        blessing_count_max=regular_blessing_slots,
        opponents={},
        scouted_opponents=scouted,
        shop_items=[it for it in obs.shop_items if it is not None],
        shop_refresh_cost=obs.shop_refresh_cost,
    )
