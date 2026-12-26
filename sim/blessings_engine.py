from __future__ import annotations

from collections import Counter
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.models import Card, Suit, is_hand_flush, is_hand_portrait_only
from sim.config import SimRulesConfig
from sim.state import PendingChoice, PlayerSimState

M1_IMPLEMENTED_BLESSINGS: frozenset[str] = frozenset(
    {
        "cluster_flush",
        "kings_portrait",
        "siege_city",
        "liberation_of_7",
        "elegy_of_7",
        "tyrant",
        "three_demon_kings",
        "crimson_form",
        "dark_humor",
        "grow_strong",
        "fate_knot",
        "disarmament",
        "enlist_check",
        "parade_float",
        "all_souls",
        "gift_of_7",
        "revive_buff",
    }
)

M2_NEW_BLESSINGS: frozenset[str] = frozenset(
    {
        "scavenger",
        "perpetual_check",
        "converge_suit",
        "morph_suit",
        "full_roster",
        "attrition",
        "award_medal",
        "gravity_of_7",
        "limit_expand",
        "elitism",
        "goliath",
        "bluff_high",
    }
)

M2_IMPLEMENTED_BLESSINGS: frozenset[str] = M1_IMPLEMENTED_BLESSINGS | M2_NEW_BLESSINGS
IMPLEMENTED_BLESSINGS: frozenset[str] = M2_IMPLEMENTED_BLESSINGS

M2E_NEW_BLESSINGS: frozenset[str] = frozenset(
    {
        "consumerism",
        "all_in",
        "accumulate_suit",
        "branch_suit",
        "assimilate_suit",
        "expand_army",
        "recruit_training",
        "one_is_three",
        "dread_limit",
        "ill_gotten_gold",
        "twins",
        "crowd_gather",
        "royal_marriage",
        "inheritance",
        "kings_gift",
        "rose_interfere",
        "value_inflation",
        "gold_proliferation",
        "last_place_gold",
        "obsession_of_7",
        "blood_exchange",
        "expansion_of_7",
    }
)

# 4 张官服「昭示」花色祝福（2026-12-23 实机 4K 全套采齐）
OMEN_NEW_BLESSINGS: frozenset[str] = frozenset(
    {
        "omen_mourning",
        "omen_unbridled",
        "omen_order",
        "omen_sincerity",
    }
)

# 历史 51 条图鉴祝福集合（用于旧版 RL 权重 51->55 无损投影）
LEGACY_51_BLESSINGS: frozenset[str] = M2_IMPLEMENTED_BLESSINGS | M2E_NEW_BLESSINGS

# 全 55 条完整官方图鉴祝福（29 条 M2 + 22 条 M2-E + 4 条昭示）
FULL_IMPLEMENTED_BLESSINGS: frozenset[str] = LEGACY_51_BLESSINGS | OMEN_NEW_BLESSINGS

ALL_ENCHANTMENTS: Tuple[str, ...] = ("gold", "kingdom", "wild", "rewind")
STANDARD_SUITS: Tuple[Suit, ...] = (Suit.SPADES, Suit.DIAMONDS, Suit.CLUBS, Suit.HEARTS)
# 实机选花色祝福：变形 / 汇聚 / 壮大（均由玩家主动从 4 种花色中指定，而非随机决定）。
SUIT_CHOICE_BLESSINGS: Dict[str, str] = {
    "morph_suit": "morph_suit",
    "converge_suit": "converge_suit",
    "grow_strong": "grow_strong_suit",
    "branch_suit": "branch_suit",
}
CHOOSE_SUIT_ORDER: Tuple[Suit, ...] = (
    Suit.SPADES,
    Suit.HEARTS,
    Suit.DIAMONDS,
    Suit.CLUBS,
)
_NUMBER_RANKS_2_TO_10: frozenset[str] = frozenset({"2", "3", "4", "5", "6", "7", "8", "9", "10"})
_GRAVITY_7_MAP: Dict[str, str] = {
    "2": "3",
    "3": "4",
    "4": "5",
    "5": "6",
    "6": "7",
    "8": "7",
    "9": "8",
    "10": "9",
}
_SMALL_GOLD_RANKS: frozenset[str] = frozenset({"2", "3", "4"})
_BIG_REDUCE_RANKS: frozenset[str] = frozenset({"5", "6", "7", "8", "9", "10"})
_TEMP_CARD_ATTR = "_sim_temp_card"


def add_gold(player: PlayerSimState, amount: int) -> int:
    """统一加/扣金守卫：all_in / cannot_gain_gold 拦截一切正收益；负金最低扣到 0。"""
    if amount > 0:
        if player.cannot_gain_gold or "all_in" in player.blessing_ids:
            return 0
        player.gold += int(amount)
        return int(amount)
    if amount < 0:
        before = int(player.gold)
        player.gold = max(0, int(player.gold) + int(amount))
        return int(player.gold) - before
    return 0


# 兼容词条描述中的称法
grant_gold = add_gold


def is_temp_card(card: Card) -> bool:
    return bool(getattr(card, _TEMP_CARD_ATTR, False))


def _mark_temp_card(player: PlayerSimState, card: Card) -> Card:
    try:
        object.__setattr__(card, _TEMP_CARD_ATTR, True)
    except Exception:
        pass
    player.temp_cards_this_round.append(card)
    return card


def _carry_temp_marker(old: Card, new: Card) -> Card:
    if old is not new and is_temp_card(old):
        try:
            object.__setattr__(new, _TEMP_CARD_ATTR, True)
        except Exception:
            pass
    return new


def _replace_card_refs_in_list(cards: List[Card], old: Card, new: Card) -> bool:
    replaced = False
    for i, c in enumerate(cards):
        if c is old:
            cards[i] = new
            replaced = True
    if replaced:
        return True
    for i, c in enumerate(cards):
        if c == old:
            cards[i] = new
            return True
    return False


def _mirror_replace_card(player: PlayerSimState, old: Card, new: Card) -> bool:
    """将牌库/手牌/剩余牌堆/弃牌堆中同一张牌的镜像替换为新对象（保护牌库守恒）。"""
    replaced = False
    for cards in (
        player.deck_cards,
        player.hand,
        player.remaining_deck,
        player.discarded,
    ):
        if _replace_card_refs_in_list(cards, old, new):
            replaced = True
    return replaced


def _replace_deck_card_and_sync(player: PlayerSimState, idx: int, new_card: Card) -> None:
    """替换 deck_cards[idx] 并同步所有槽位中同一张牌，避免轮末回笼覆盖变化。"""
    old = player.deck_cards[idx]
    player.deck_cards[idx] = new_card
    synced_live = False
    for cards in (player.hand, player.remaining_deck, player.discarded):
        for i, c in enumerate(cards):
            if c is old:
                cards[i] = new_card
                synced_live = True
    if not synced_live:
        for cards in (player.hand, player.remaining_deck, player.discarded):
            for i, c in enumerate(cards):
                if c == old:
                    cards[i] = new_card
                    synced_live = True
                    break
            if synced_live:
                break


def _extract_drawn_card(dispatch_results: List[Any], card: Card) -> Card:
    new_card = card
    for res in dispatch_results:
        if isinstance(res, dict) and isinstance(res.get("replace_card"), Card):
            new_card = res["replace_card"]
    return new_card


def is_card_wild(card: Card) -> bool:
    return card.suit == Suit.WILD or card.enchantment == "wild"


def infer_dominant_concrete_suit(player: PlayerSimState, rng: random.Random) -> str:
    counts = Counter(
        c.suit.value for c in player.deck_cards if c.suit != Suit.WILD and c.enchantment != "wild"
    )
    if counts:
        top_count = counts.most_common(1)[0][1]
        tied = sorted(s for s, n in counts.items() if n == top_count)
        return rng.choice(tied)
    return rng.choice(STANDARD_SUITS).value


infer_grow_strong_suit = infer_dominant_concrete_suit


def ensure_blessing_params(player: PlayerSimState, rng: random.Random) -> None:
    if "grow_strong" in player.blessing_ids and "grow_strong_suit" not in player.blessing_params:
        player.blessing_params["grow_strong_suit"] = infer_dominant_concrete_suit(player, rng)
    if "converge_suit" in player.blessing_ids and "converge_suit" not in player.blessing_params:
        player.blessing_params["converge_suit"] = infer_dominant_concrete_suit(player, rng)
    if "morph_suit" in player.blessing_ids and "morph_suit" not in player.blessing_params:
        player.blessing_params["morph_suit"] = infer_dominant_concrete_suit(player, rng)
    if "branch_suit" in player.blessing_ids and "branch_suit" not in player.blessing_params:
        player.blessing_params["branch_suit"] = infer_dominant_concrete_suit(player, rng)


def _enchant_random_deck_card(player: PlayerSimState, enchantment: str, rng: random.Random) -> None:
    if not player.deck_cards:
        return
    plain_indices = [i for i, c in enumerate(player.deck_cards) if c.enchantment is None]
    if plain_indices:
        idx = rng.choice(plain_indices)
    else:
        non_target = [i for i, c in enumerate(player.deck_cards) if c.enchantment != enchantment]
        if not non_target:
            return
        idx = rng.choice(non_target)
    old = player.deck_cards[idx]
    player.deck_cards[idx] = Card(rank=old.rank, suit=old.suit, enchantment=enchantment)
    player.remaining_deck = list(player.deck_cards)


def _sort_deck_cards(player: PlayerSimState) -> None:
    player.deck_cards.sort(key=lambda c: (c.suit.value, c.rank, c.enchantment or ""))
    player.remaining_deck = list(player.deck_cards)


def _apply_morph_suit(player: PlayerSimState, rng: random.Random) -> Dict[str, Any]:
    ensure_blessing_params(player, rng)
    target_val = str(player.blessing_params.get("morph_suit") or infer_dominant_concrete_suit(player, rng))
    player.blessing_params["morph_suit"] = target_val
    target_suit = Suit(target_val)
    candidates = [
        i
        for i, c in enumerate(player.deck_cards)
        if (not is_card_wild(c)) and c.suit != target_suit
    ]
    changed: Optional[Dict[str, Any]] = None
    if candidates:
        idx = rng.choice(candidates)
        old = player.deck_cards[idx]
        new_card = Card(rank=old.rank, suit=target_suit, enchantment=old.enchantment)
        player.deck_cards[idx] = new_card
        player.remaining_deck = list(player.deck_cards)
        changed = {"index": idx, "old": old, "new": new_card}
    player.base_point_limit += 1
    return {"target_suit": target_suit.value, "changed": changed, "base_point_limit": player.base_point_limit}


def apply_blessing_suit_choice(
    player: PlayerSimState,
    blessing_id: str,
    suit: Suit,
    rng: random.Random,
) -> Dict[str, Any]:
    """真实玩家选花色交互：写入绑定主花色；变形立即执行一次变形并 +1 基础上限。"""
    if blessing_id not in SUIT_CHOICE_BLESSINGS:
        raise ValueError(f"{blessing_id!r} is not a suit-choice blessing.")
    target_suit = suit if isinstance(suit, Suit) else Suit(str(suit))
    param_key = SUIT_CHOICE_BLESSINGS[blessing_id]
    player.blessing_params[param_key] = target_suit.value
    result: Dict[str, Any] = {
        "blessing_id": blessing_id,
        "param_key": param_key,
        "suit": target_suit.value,
        "morph": None,
        "base_point_limit_delta": 0,
    }
    if blessing_id == "morph_suit":
        base_before = player.base_point_limit
        morph_res = _apply_morph_suit(player, rng)
        result["morph"] = morph_res.get("changed")
        result["base_point_limit_delta"] = player.base_point_limit - base_before
        _sort_deck_cards(player)
    return result


def _apply_gravity_of_7(player: PlayerSimState) -> None:
    for i, c in enumerate(player.deck_cards):
        new_rank = _GRAVITY_7_MAP.get(c.rank)
        if new_rank is not None:
            player.deck_cards[i] = Card(rank=new_rank, suit=c.suit, enchantment=c.enchantment)
    player.remaining_deck = list(player.deck_cards)


HookFn = Callable[..., Any]


class BlessingRegistry:
    """事件驱动祝福钩子注册表（M2 覆盖 29 条明确词条核心祝福 + 4 种附术）。"""

    def __init__(self) -> None:
        self._hooks: Dict[str, Dict[str, HookFn]] = {}
        self._register_default_hooks()

    def register_hook(self, blessing_id: str, event: str, fn: HookFn) -> None:
        self._hooks.setdefault(event, {})[blessing_id] = fn

    def has_hook(self, blessing_id: str, event: str) -> bool:
        return blessing_id in self._hooks.get(event, {})

    def dispatch_single(self, blessing_id: str, event: str, player: PlayerSimState, **kwargs: Any) -> Any:
        fn = self._hooks.get(event, {}).get(blessing_id)
        if fn is not None:
            return fn(player, **kwargs)
        return None

    def dispatch(self, event: str, player: PlayerSimState, **kwargs: Any) -> List[Any]:
        results: List[Any] = []
        event_hooks = self._hooks.get(event, {})
        for bid in list(player.blessing_ids):
            fn = event_hooks.get(bid)
            if fn is not None:
                results.append(fn(player, **kwargs))
        return results

    def _register_default_hooks(self) -> None:
        # --- on_acquire ---
        def _acq_grow_strong(player: PlayerSimState, rng: random.Random, **_: Any) -> None:
            player.blessing_params["grow_strong_suit"] = infer_dominant_concrete_suit(player, rng)

        def _acq_limit_expand(player: PlayerSimState, **_: Any) -> None:
            player.base_point_limit += 4

        def _acq_goliath(player: PlayerSimState, **_: Any) -> None:
            # 实机：点数上限+5（并同步当前本轮上限，避免进店获取后当轮不一致）
            player.base_point_limit += 5
            player.round_limit += 5

        def _acq_bluff_high(player: PlayerSimState, **_: Any) -> None:
            player.base_point_limit += 25

        def _acq_all_in(player: PlayerSimState, **_: Any) -> None:
            player.base_point_limit += 6
            player.perm_extra_points += 6
            player.cannot_gain_gold = True

        def _acq_crowd_gather(player: PlayerSimState, **_: Any) -> None:
            player.perm_extra_points += 2

        def _acq_value_inflation(player: PlayerSimState, **_: Any) -> None:
            player.perm_extra_points += 3

        def _acq_recruit_training(player: PlayerSimState, **_: Any) -> None:
            player.base_point_limit = max(1, player.base_point_limit - 4)

        def _acq_dread_limit(player: PlayerSimState, **_: Any) -> None:
            player.base_point_limit = max(1, player.base_point_limit - 5)

        def _acq_rose_interfere(player: PlayerSimState, **_: Any) -> None:
            player.base_point_limit += 3

        def _acq_expand_army(
            player: PlayerSimState,
            rng: random.Random,
            config: Optional[SimRulesConfig] = None,
            **_: Any,
        ) -> None:
            # 立刻获得 1 张随机花色带附术·回溯的 A；以 is_copy=True 派发避免自身再复制。
            if len(player.deck_cards) >= 60:
                return
            ace = Card(
                rank="A",
                suit=rng.choice(STANDARD_SUITS),
                enchantment="rewind",
            )
            player.deck_cards.append(ace)
            player.remaining_deck = list(player.deck_cards)
            self.dispatch(
                "on_card_acquired",
                player,
                card=ace,
                rng=rng,
                config=config,
                is_copy=True,
            )

        def _acq_kings_gift(
            player: PlayerSimState,
            rng: random.Random,
            config: Optional[SimRulesConfig] = None,
            **_: Any,
        ) -> None:
            added: List[Card] = []
            for _ in range(2):
                c = Card(
                    rank=rng.choice(("J", "Q", "K")),
                    suit=rng.choice(STANDARD_SUITS),
                    enchantment=rng.choice(ALL_ENCHANTMENTS),
                )
                player.deck_cards.append(c)
                added.append(c)
            player.remaining_deck = list(player.deck_cards)
            for c in added:
                self.dispatch(
                    "on_card_acquired",
                    player,
                    card=c,
                    rng=rng,
                    config=config,
                    is_copy=False,
                )

        def _acq_perpetual_check(player: PlayerSimState, rng: random.Random, **_: Any) -> None:
            _enchant_random_deck_card(player, "gold", rng)

        def _acq_converge_suit(player: PlayerSimState, rng: random.Random, **_: Any) -> None:
            player.blessing_params["converge_suit"] = infer_dominant_concrete_suit(player, rng)

        def _acq_morph_suit(player: PlayerSimState, rng: random.Random, **_: Any) -> None:
            player.blessing_params["morph_suit"] = infer_dominant_concrete_suit(player, rng)
            _apply_morph_suit(player, rng)

        def _acq_award_medal(player: PlayerSimState, rng: random.Random, **_: Any) -> None:
            removed = 0
            while removed < 2 and len(player.deck_cards) > 1:
                non_portraits = [i for i, c in enumerate(player.deck_cards) if not c.is_portrait]
                if not non_portraits:
                    break
                idx = rng.choice(non_portraits)
                player.deck_cards.pop(idx)
                removed += 1
            player.remaining_deck = list(player.deck_cards)

        def _acq_gravity_of_7(player: PlayerSimState, **_: Any) -> None:
            _apply_gravity_of_7(player)

        def _acq_elitism(player: PlayerSimState, rng: random.Random, config: Optional[SimRulesConfig] = None, **_: Any) -> None:
            if len(player.deck_cards) < 12:
                return
            for _ in range(3):
                if not player.deck_cards:
                    break
                tier1 = [i for i, c in enumerate(player.deck_cards) if c.enchantment is None and not c.is_ace]
                tier2 = [i for i, c in enumerate(player.deck_cards) if c.enchantment is not None and not c.is_ace]
                tier3 = [i for i, c in enumerate(player.deck_cards) if c.enchantment is None and c.is_ace]
                pool = tier1 or tier2 or tier3 or list(range(len(player.deck_cards)))
                player.deck_cards.pop(rng.choice(pool))
            for _ in range(3):
                new_ace = Card(
                    rank="A",
                    suit=rng.choice(STANDARD_SUITS),
                    enchantment=rng.choice(ALL_ENCHANTMENTS),
                )
                player.deck_cards.append(new_ace)
                self.dispatch("on_card_acquired", player, card=new_ace, rng=rng, config=config)
            player.remaining_deck = list(player.deck_cards)

        self.register_hook("grow_strong", "on_acquire", _acq_grow_strong)
        self.register_hook("limit_expand", "on_acquire", _acq_limit_expand)
        self.register_hook("goliath", "on_acquire", _acq_goliath)
        self.register_hook("bluff_high", "on_acquire", _acq_bluff_high)
        self.register_hook("all_in", "on_acquire", _acq_all_in)
        self.register_hook("crowd_gather", "on_acquire", _acq_crowd_gather)
        self.register_hook("value_inflation", "on_acquire", _acq_value_inflation)
        self.register_hook("recruit_training", "on_acquire", _acq_recruit_training)
        self.register_hook("dread_limit", "on_acquire", _acq_dread_limit)
        self.register_hook("rose_interfere", "on_acquire", _acq_rose_interfere)
        self.register_hook("expand_army", "on_acquire", _acq_expand_army)
        self.register_hook("kings_gift", "on_acquire", _acq_kings_gift)
        self.register_hook("perpetual_check", "on_acquire", _acq_perpetual_check)
        self.register_hook("converge_suit", "on_acquire", _acq_converge_suit)
        self.register_hook("morph_suit", "on_acquire", _acq_morph_suit)
        self.register_hook("award_medal", "on_acquire", _acq_award_medal)
        self.register_hook("gravity_of_7", "on_acquire", _acq_gravity_of_7)
        self.register_hook("elitism", "on_acquire", _acq_elitism)

        # --- on_round_start ---
        def _rs_scavenger(player: PlayerSimState, rng: random.Random, config: Optional[SimRulesConfig] = None, **_: Any) -> None:
            player.base_point_limit += 2
            player.round_limit += 2
            new_card = Card(
                rank="10",
                suit=rng.choice(STANDARD_SUITS),
                enchantment=rng.choice(ALL_ENCHANTMENTS),
            )
            player.deck_cards.append(new_card)
            player.remaining_deck = list(player.deck_cards)
            self.dispatch("on_card_acquired", player, card=new_card, rng=rng, config=config)

        def _rs_award_medal(player: PlayerSimState, **_: Any) -> None:
            if player.deck_cards and all(c.is_portrait for c in player.deck_cards):
                player.round_extra_points += len(player.deck_cards)

        def _rs_branch_suit(player: PlayerSimState, rng: random.Random, **_: Any) -> None:
            ensure_blessing_params(player, rng)
            target = player.blessing_params.get("branch_suit")
            if not target:
                return
            n = sum(
                1
                for c in player.deck_cards
                if is_card_wild(c) or c.suit.value == str(target)
            )
            bonus = n // 2
            if bonus:
                player.round_limit += bonus
                player.round_extra_points += bonus

        def _rs_assimilate_suit(player: PlayerSimState, **_: Any) -> None:
            if not player.deck_cards:
                return
            suits = {
                c.suit
                for c in player.deck_cards
                if (not is_card_wild(c)) and c.suit != Suit.WILD
            }
            if len(suits) <= 1:
                player.round_extra_points += 8

        def _rs_ill_gotten_gold(player: PlayerSimState, **_: Any) -> None:
            add_gold(player, 9)

        def _rs_rose_interfere(
            player: PlayerSimState,
            rng: random.Random,
            config: Optional[SimRulesConfig] = None,
            all_players: Optional[List[PlayerSimState]] = None,
            **_: Any,
        ) -> Optional[Dict[str, Any]]:
            numeric = [c for c in player.deck_cards if c.rank in _NUMBER_RANKS_2_TO_10]
            if not numeric:
                return None
            best_val = max(c.base_value for c in numeric)
            best = rng.choice([c for c in numeric if c.base_value == best_val])
            copied: List[int] = []
            if all_players is not None:
                for op in all_players:
                    if op is player:
                        continue
                    if not getattr(op, "alive", True):
                        continue
                    if len(op.deck_cards) >= 60:
                        continue
                    cp = Card(rank=best.rank, suit=best.suit, enchantment=best.enchantment)
                    op.deck_cards.append(cp)
                    op.remaining_deck = list(op.deck_cards)
                    self.dispatch(
                        "on_card_acquired",
                        op,
                        card=cp,
                        rng=rng,
                        config=config,
                        is_copy=True,
                    )
                    copied.append(op.seat)
            return {"copied_rank": best.rank, "target_seats": copied}

        self.register_hook("scavenger", "on_round_start", _rs_scavenger)
        self.register_hook("award_medal", "on_round_start", _rs_award_medal)
        self.register_hook("branch_suit", "on_round_start", _rs_branch_suit)
        self.register_hook("assimilate_suit", "on_round_start", _rs_assimilate_suit)
        self.register_hook("ill_gotten_gold", "on_round_start", _rs_ill_gotten_gold)
        self.register_hook("rose_interfere", "on_round_start", _rs_rose_interfere)

        # --- on_card_acquired ---
        def _card_acq_converge_suit(player: PlayerSimState, card: Card, rng: random.Random, **_: Any) -> None:
            ensure_blessing_params(player, rng)
            bound_suit = player.blessing_params.get("converge_suit")
            if is_card_wild(card) or (bound_suit is not None and card.suit.value == bound_suit):
                player.base_point_limit += 1
                add_gold(player, 1)

        def _card_acq_expand_army(
            player: PlayerSimState,
            card: Card,
            rng: random.Random,
            config: Optional[SimRulesConfig] = None,
            is_copy: bool = False,
            **_: Any,
        ) -> None:
            if is_copy:
                return
            if len(player.deck_cards) >= 60:
                return
            cp = Card(rank=card.rank, suit=card.suit, enchantment=card.enchantment)
            _carry_temp_marker(card, cp)
            player.deck_cards.append(cp)
            player.remaining_deck = list(player.deck_cards)
            # 复制品以 is_copy=True 派发：触发新兵训练等其它获牌钩子，但绝不递归复制。
            self.dispatch(
                "on_card_acquired",
                player,
                card=cp,
                rng=rng,
                config=config,
                is_copy=True,
            )

        def _card_acq_recruit_training(
            player: PlayerSimState,
            rng: random.Random,
            **_: Any,
        ) -> None:
            if rng.random() < 0.5:
                player.base_point_limit += 1

        self.register_hook("converge_suit", "on_card_acquired", _card_acq_converge_suit)
        self.register_hook("expand_army", "on_card_acquired", _card_acq_expand_army)
        self.register_hook("recruit_training", "on_card_acquired", _card_acq_recruit_training)

        # --- on_card_drawn (抽牌瞬间即触发；回溯弃置也保留) ---
        def _drawn_siege_city(player: PlayerSimState, card: Card, **_: Any) -> None:
            if card.rank in ("8", "9", "10"):
                player.round_limit += 4

        def _drawn_crimson_form(player: PlayerSimState, card: Card, **_: Any) -> None:
            if is_card_wild(card):
                player.round_limit += 2
            elif card.suit in (Suit.HEARTS, Suit.DIAMONDS):
                player.round_limit += 1

        def _drawn_dark_humor(player: PlayerSimState, card: Card, **_: Any) -> None:
            if is_card_wild(card):
                player.round_limit += 2
            elif card.suit in (Suit.SPADES, Suit.CLUBS):
                player.round_limit += 1

        def _drawn_grow_strong(player: PlayerSimState, card: Card, rng: random.Random, **_: Any) -> None:
            ensure_blessing_params(player, rng)
            target_suit = player.blessing_params.get("grow_strong_suit")
            if is_card_wild(card) or (target_suit is not None and card.suit.value == target_suit):
                player.round_limit += 1
                add_gold(player, 1)

        def _drawn_accumulate_suit(
            player: PlayerSimState,
            card: Card,
            **_: Any,
        ) -> None:
            prev = player.last_drawn_suit
            wild = is_card_wild(card)
            if prev is not None and (wild or card.suit == prev):
                player.round_extra_points += 1
                add_gold(player, 1)
            if wild and prev is not None:
                # 多彩牌延续当前已记录花色
                pass
            else:
                player.last_drawn_suit = card.suit

        def _drawn_one_is_three(
            player: PlayerSimState,
            rng: random.Random,
            **_: Any,
        ) -> None:
            if len(player.temp_cards_this_round) >= 20:
                return
            temp = Card(
                rank="3",
                suit=rng.choice(STANDARD_SUITS),
                enchantment=rng.choice(ALL_ENCHANTMENTS),
            )
            _mark_temp_card(player, temp)
            pos = rng.choice(range(len(player.remaining_deck) + 1))
            player.remaining_deck.insert(int(pos), temp)

        def _drawn_dread_limit(
            player: PlayerSimState,
            all_players: Optional[List[PlayerSimState]] = None,
            **_: Any,
        ) -> None:
            if all_players:
                touched_self = False
                for op in all_players:
                    if not getattr(op, "alive", True):
                        continue
                    op.round_limit += 2
                    if op is player:
                        touched_self = True
                if not touched_self:
                    player.round_limit += 2
            else:
                player.round_limit += 2

        def _drawn_ill_gotten_gold(player: PlayerSimState, **_: Any) -> None:
            add_gold(player, -2)

        def _drawn_twins(player: PlayerSimState, card: Card, **_: Any) -> None:
            # 注意：此时新牌尚未加入 hand（add_card_to_hand 已提前派发 on_card_drawn）。
            if any(c.rank == card.rank for c in player.hand):
                player.round_extra_points += 1
            else:
                player.round_limit += 1

        def _drawn_inheritance(
            player: PlayerSimState,
            card: Card,
            **_: Any,
        ) -> Optional[Dict[str, Any]]:
            is_portrait = card.is_portrait
            result: Optional[Dict[str, Any]] = None
            if is_portrait and player.last_drawn_was_portrait:
                player.round_extra_points += 3
                if card.enchantment is None:
                    upgraded = Card(rank=card.rank, suit=card.suit, enchantment="gold")
                    _carry_temp_marker(card, upgraded)
                    _mirror_replace_card(player, card, upgraded)
                    result = {"replace_card": upgraded}
            player.last_drawn_was_portrait = is_portrait
            return result

        def _drawn_blood_exchange(
            player: PlayerSimState,
            card: Card,
            **_: Any,
        ) -> Optional[Dict[str, Any]]:
            if card.rank in _SMALL_GOLD_RANKS:
                add_gold(player, 1)
                return None
            if card.rank in _BIG_REDUCE_RANKS:
                new_card = Card(
                    rank=str(int(card.rank) - 1),
                    suit=card.suit,
                    enchantment=card.enchantment,
                )
                _carry_temp_marker(card, new_card)
                _mirror_replace_card(player, card, new_card)
                return {"replace_card": new_card}
            return None

        def _drawn_bluff_high(
            player: PlayerSimState,
            config: SimRulesConfig,
            is_initial_deal: bool = False,
            **_: Any,
        ) -> None:
            if not is_initial_deal:
                player.round_limit = max(
                    1, player.round_limit - max(0, int(config.bluff_high_decay_per_draw))
                )

        def _drawn_omen_mourning(player: PlayerSimState, card: Card, **_: Any) -> None:
            if is_card_wild(card) or card.suit == Suit.SPADES:
                player.round_extra_points += 1

        def _drawn_omen_unbridled(player: PlayerSimState, card: Card, **_: Any) -> None:
            if is_card_wild(card) or card.suit == Suit.CLUBS:
                player.round_extra_points += 1

        def _drawn_omen_order(player: PlayerSimState, card: Card, **_: Any) -> None:
            if is_card_wild(card) or card.suit == Suit.DIAMONDS:
                player.round_extra_points += 1

        def _drawn_omen_sincerity(player: PlayerSimState, card: Card, **_: Any) -> None:
            if is_card_wild(card) or card.suit == Suit.HEARTS:
                player.round_extra_points += 1

        self.register_hook("siege_city", "on_card_drawn", _drawn_siege_city)
        self.register_hook("crimson_form", "on_card_drawn", _drawn_crimson_form)
        self.register_hook("dark_humor", "on_card_drawn", _drawn_dark_humor)
        self.register_hook("grow_strong", "on_card_drawn", _drawn_grow_strong)
        self.register_hook("bluff_high", "on_card_drawn", _drawn_bluff_high)
        self.register_hook("accumulate_suit", "on_card_drawn", _drawn_accumulate_suit)
        self.register_hook("one_is_three", "on_card_drawn", _drawn_one_is_three)
        self.register_hook("dread_limit", "on_card_drawn", _drawn_dread_limit)
        self.register_hook("ill_gotten_gold", "on_card_drawn", _drawn_ill_gotten_gold)
        self.register_hook("twins", "on_card_drawn", _drawn_twins)
        self.register_hook("inheritance", "on_card_drawn", _drawn_inheritance)
        self.register_hook("blood_exchange", "on_card_drawn", _drawn_blood_exchange)
        self.register_hook("omen_mourning", "on_card_drawn", _drawn_omen_mourning)
        self.register_hook("omen_unbridled", "on_card_drawn", _drawn_omen_unbridled)
        self.register_hook("omen_order", "on_card_drawn", _drawn_omen_order)
        self.register_hook("omen_sincerity", "on_card_drawn", _drawn_omen_sincerity)

        # --- on_card_kept (仅留入手牌时触发) ---
        def _kept_kings_portrait(player: PlayerSimState, **_: Any) -> None:
            if is_hand_portrait_only(player.hand) and player.kings_triggers_this_round < 3:
                player.round_limit += 3
                add_gold(player, 1)
                player.kings_triggers_this_round += 1

        def _kept_goliath(player: PlayerSimState, card: Card, config: SimRulesConfig, **_: Any) -> None:
            include_ace = bool(config.goliath_rule.get("include_ace", False))
            can_bust = bool(config.goliath_rule.get("can_bust", True))
            if (card.rank in _NUMBER_RANKS_2_TO_10) or (include_ace and card.is_ace):
                if can_bust:
                    player.round_score_bonus += 10
                else:
                    player.round_extra_points += 10

        self.register_hook("kings_portrait", "on_card_kept", _kept_kings_portrait)
        self.register_hook("goliath", "on_card_kept", _kept_goliath)

        # --- on_enter_shop ---
        def _shop_parade_float(player: PlayerSimState, rng: random.Random, **_: Any) -> None:
            _enchant_random_deck_card(player, "wild", rng)

        def _shop_perpetual_check(player: PlayerSimState, rng: random.Random, **_: Any) -> None:
            _enchant_random_deck_card(player, "gold", rng)

        def _shop_morph_suit(player: PlayerSimState, rng: random.Random, **_: Any) -> None:
            _apply_morph_suit(player, rng)

        def _shop_gravity_of_7(player: PlayerSimState, **_: Any) -> None:
            _apply_gravity_of_7(player)

        def _shop_obsession_of_7(
            player: PlayerSimState,
            rng: random.Random,
            **_: Any,
        ) -> None:
            cands = [i for i, c in enumerate(player.deck_cards) if c.rank != "7"]
            if not cands:
                return
            idx = int(rng.choice(cands))
            old = player.deck_cards[idx]
            new_card = Card(rank="7", suit=old.suit, enchantment=old.enchantment)
            _replace_deck_card_and_sync(player, idx, new_card)
            player.remaining_deck = list(player.deck_cards)

        self.register_hook("parade_float", "on_enter_shop", _shop_parade_float)
        self.register_hook("perpetual_check", "on_enter_shop", _shop_perpetual_check)
        self.register_hook("morph_suit", "on_enter_shop", _shop_morph_suit)
        self.register_hook("gravity_of_7", "on_enter_shop", _shop_gravity_of_7)
        self.register_hook("obsession_of_7", "on_enter_shop", _shop_obsession_of_7)

        # --- on_shop_buy（每次 BUY_SLOT 扣费成功后触发） ---
        def _shop_buy_consumerism(
            player: PlayerSimState,
            rng: random.Random,
            **_: Any,
        ) -> None:
            if rng.random() < 0.5:
                player.perm_extra_points += 1

        self.register_hook("consumerism", "on_shop_buy", _shop_buy_consumerism)

        # --- on_settlement_post (for non-busted players, after score computed) ---
        def _post_all_souls(player: PlayerSimState, rng: random.Random, **_: Any) -> None:
            if len(player.hand) < 4:
                return
            for i, c in enumerate(player.hand):
                # 众魂只给无附术牌贴附术；已有 wild/rewind（以及尚未消耗的附术）绝不覆盖。
                if c.enchantment is None:
                    ench = rng.choice(ALL_ENCHANTMENTS)
                    new_card = Card(rank=c.rank, suit=c.suit, enchantment=ench)
                    _carry_temp_marker(c, new_card)
                    player.hand[i] = new_card
                    _mirror_replace_card(player, c, new_card)

        def _post_gift_of_7(player: PlayerSimState, **_: Any) -> None:
            seven_indices = [i for i, c in enumerate(player.hand) if c.rank == "7"]
            if len(seven_indices) >= 1:
                add_gold(player, 2)
            if len(seven_indices) >= 2:
                for i in seven_indices:
                    c = player.hand[i]
                    new_card = Card(rank=c.rank, suit=c.suit, enchantment="gold")
                    _carry_temp_marker(c, new_card)
                    player.hand[i] = new_card
                    _mirror_replace_card(player, c, new_card)

        def _post_crowd_gather(player: PlayerSimState, **_: Any) -> None:
            groups = len(player.hand) // 5
            if groups:
                add_gold(player, groups * 2)

        def _post_royal_marriage(
            player: PlayerSimState,
            rng: random.Random,
            **_: Any,
        ) -> None:
            portrait_cnt = sum(1 for c in player.hand if c.is_portrait)
            if portrait_cnt >= 2:
                add_gold(player, 3)
                return
            cands = [i for i, c in enumerate(player.deck_cards) if not c.is_portrait]
            if not cands:
                return
            idx = int(rng.choice(cands))
            old = player.deck_cards[idx]
            new_card = Card(
                rank=rng.choice(("J", "Q", "K")),
                suit=old.suit,
                enchantment=old.enchantment,
            )
            _replace_deck_card_and_sync(player, idx, new_card)

        def _post_kings_gift(player: PlayerSimState, **_: Any) -> None:
            portrait_cnt = sum(1 for c in player.hand if c.is_portrait)
            if portrait_cnt:
                add_gold(player, portrait_cnt * 2)

        def _post_obsession_of_7(
            player: PlayerSimState,
            rng: random.Random,
            **_: Any,
        ) -> None:
            if not any(c.rank == "7" for c in player.hand):
                return
            cands = [i for i, c in enumerate(player.deck_cards) if c.enchantment is None]
            if not cands:
                return
            idx = int(rng.choice(cands))
            old = player.deck_cards[idx]
            new_card = Card(rank=old.rank, suit=old.suit, enchantment="rewind")
            _replace_deck_card_and_sync(player, idx, new_card)

        def _post_expansion_of_7(
            player: PlayerSimState,
            rng: random.Random,
            config: Optional[SimRulesConfig] = None,
            **_: Any,
        ) -> None:
            apply_expansion_of_7_settlement(
                player,
                config=config,
                rng=rng,
                registry=self,
            )

        def _post_omen_mourning(
            player: PlayerSimState,
            rng: random.Random,
            **_: Any,
        ) -> None:
            spade_cnt = sum(1 for c in player.hand if is_card_wild(c) or c.suit == Suit.SPADES)
            if spade_cnt < 3:
                return
            cands = [
                i
                for i, c in enumerate(player.deck_cards)
                if c.rank in _NUMBER_RANKS_2_TO_10 and int(c.rank) > 2
            ]
            if not cands:
                return
            picks = rng.sample(cands, min(2, len(cands)))
            for idx in picks:
                old = player.deck_cards[idx]
                new_card = Card(
                    rank=str(int(old.rank) - 1),
                    suit=old.suit,
                    enchantment=old.enchantment,
                )
                _replace_deck_card_and_sync(player, idx, new_card)

        def _post_omen_unbridled(
            player: PlayerSimState,
            rng: random.Random,
            config: Optional[SimRulesConfig] = None,
            **_: Any,
        ) -> None:
            club_cnt = sum(1 for c in player.hand if is_card_wild(c) or c.suit == Suit.CLUBS)
            if club_cnt < 3:
                return
            new_card = Card(rank="A", suit=rng.choice(STANDARD_SUITS), enchantment="wild")
            player.deck_cards.append(new_card)
            player.remaining_deck.append(new_card)
            self.dispatch(
                "on_card_acquired",
                player,
                card=new_card,
                rng=rng,
                config=config,
                is_copy=False,
            )

        def _post_omen_order(player: PlayerSimState, **_: Any) -> None:
            diamond_cnt = sum(1 for c in player.hand if is_card_wild(c) or c.suit == Suit.DIAMONDS)
            if diamond_cnt >= 3:
                player.base_point_limit += 1

        def _post_omen_sincerity(
            player: PlayerSimState,
            rng: random.Random,
            **_: Any,
        ) -> None:
            heart_cnt = sum(1 for c in player.hand if is_card_wild(c) or c.suit == Suit.HEARTS)
            if heart_cnt >= 3:
                _enchant_random_deck_card(player, "wild", rng)

        self.register_hook("all_souls", "on_settlement_post", _post_all_souls)
        self.register_hook("gift_of_7", "on_settlement_post", _post_gift_of_7)
        self.register_hook("crowd_gather", "on_settlement_post", _post_crowd_gather)
        self.register_hook("royal_marriage", "on_settlement_post", _post_royal_marriage)
        self.register_hook("kings_gift", "on_settlement_post", _post_kings_gift)
        self.register_hook("obsession_of_7", "on_settlement_post", _post_obsession_of_7)
        self.register_hook("expansion_of_7", "on_settlement_post", _post_expansion_of_7)
        self.register_hook("omen_mourning", "on_settlement_post", _post_omen_mourning)
        self.register_hook("omen_unbridled", "on_settlement_post", _post_omen_unbridled)
        self.register_hook("omen_order", "on_settlement_post", _post_omen_order)
        self.register_hook("omen_sincerity", "on_settlement_post", _post_omen_sincerity)


DEFAULT_REGISTRY = BlessingRegistry()


def count_hand_suits(hand: List[Card]) -> int:
    if not hand:
        return 0
    if any(is_card_wild(c) for c in hand):
        return 4
    return len({c.suit for c in hand if c.suit != Suit.WILD})


def apply_expansion_of_7_settlement(
    player: PlayerSimState,
    config: Optional[SimRulesConfig],
    rng: random.Random,
    registry: BlessingRegistry = DEFAULT_REGISTRY,
) -> None:
    """官服实机确认的「7的膨胀」结算逻辑（每轮幂等、爆牌亦照常触发且绝不复活）：
    - 若手牌全为 7：牌库新增 2 张带随机附术的 7（追加至 deck_cards 与 remaining_deck）；
    - 否则：删除手牌中所有非 7 牌（同步从 deck_cards/hand 移出；未爆牌者随后按剩余手牌计分，可能直接归零变倒数）。
    """
    if "expansion_of_7" not in player.blessing_ids:
        return
    if "expansion_of_7_settled" in player.once_per_round_used:
        return
    player.once_per_round_used.add("expansion_of_7_settled")

    if player.hand and all(c.rank == "7" for c in player.hand):
        added: List[Card] = []
        for _ in range(2):
            c = Card(
                rank="7",
                suit=rng.choice(STANDARD_SUITS),
                enchantment=rng.choice(ALL_ENCHANTMENTS),
            )
            player.deck_cards.append(c)
            player.remaining_deck.append(c)
            added.append(c)
        for c in added:
            registry.dispatch(
                "on_card_acquired",
                player,
                card=c,
                rng=rng,
                config=config,
                is_copy=False,
            )
        return

    non7_hand = [c for c in player.hand if c.rank != "7"]
    if not non7_hand:
        return

    deck = player.deck_cards
    pairs: List[Tuple[Card, int]] = []
    used = set()
    for hc in non7_hand:
        found = -1
        for i, dc in enumerate(deck):
            if i not in used and dc is hc:
                found = i
                break
        if found < 0:
            for i, dc in enumerate(deck):
                if i not in used and dc == hc:
                    found = i
                    break
        if found >= 0:
            used.add(found)
            pairs.append((hc, found))

    remove_idxs = [idx for _, idx in pairs]
    # 牌库底线保护：避免整个牌库被删至 0 张无法继续下轮；但本轮手牌仍按实机规则移除所有非 7 牌以正确计分
    fallback_card: Optional[Card] = None
    if remove_idxs and len(remove_idxs) >= len(deck):
        fallback_card, _keep_idx = pairs[-1]
        remove_idxs = [idx for _, idx in pairs[:-1]]
    for idx in sorted(remove_idxs, reverse=True):
        deck.pop(idx)
    if not deck:
        if fallback_card is not None:
            deck.append(fallback_card)
        elif non7_hand:
            deck.append(non7_hand[0])
        else:
            deck.append(Card(rank="7", suit=rng.choice(STANDARD_SUITS)))

    player.hand = [c for c in player.hand if c.rank == "7"]
    # 若保底卡留在 deck_cards 但已从 hand 移除且不在 remaining_deck/discarded 中，补回 remaining_deck 防回笼丢失
    if fallback_card is not None and not player.hand and not player.remaining_deck and not player.discarded:
        player.remaining_deck.append(fallback_card)
    # 若删牌后手牌已变少，清除不再匹配的旧 score_override，确保未爆牌结算按删后剩余手牌计分
    if player.score_override is not None and len(player.hand) < player.score_override_hand_len:
        player.score_override = None
        player.score_override_hand_len = 0


def apply_pre_score_settlement_effects(
    player: PlayerSimState,
    config: SimRulesConfig,
    rng: random.Random,
    registry: BlessingRegistry = DEFAULT_REGISTRY,
) -> None:
    """轮次比拼计分前触发的手牌变更类结算效果（如「7的膨胀」删非7后按剩牌算分）。"""
    if "expansion_of_7" in player.blessing_ids:
        apply_expansion_of_7_settlement(player, config=config, rng=rng, registry=registry)


def compute_settlement_score(
    player: PlayerSimState,
    config: SimRulesConfig,
) -> Tuple[int, int]:
    """计算单名玩家本轮最终结算分，返回 (final_score, cluster_gold_delta)。"""
    gold_delta = 0
    is_flush = "cluster_flush" in player.blessing_ids and is_hand_flush(player.hand)
    if is_flush:
        gold_delta += 4

    if player.is_busted:
        return 0, gold_delta

    raw = player.current_raw_score()
    extra = player.round_extra_points

    if is_flush:
        extra += 6

    if "parade_float" in player.blessing_ids:
        extra += count_hand_suits(player.hand)

    if "full_roster" in player.blessing_ids:
        extra += (len(player.deck_cards) // 5) * 2

    if "attrition" in player.blessing_ids:
        extra += len(player.deck_cards) // 3

    if "crowd_gather" in player.blessing_ids:
        extra += (len(player.hand) // 5) * 2

    if (
        "royal_marriage" in player.blessing_ids
        and sum(1 for c in player.hand if c.is_portrait) >= 2
    ):
        extra += 3

    if (
        "last_place_gold" in player.blessing_ids
        and len(player.hand) >= config.regular_hand_limit
    ):
        extra += 10

    if (
        "three_demon_kings" in player.blessing_ids
        and len(player.hand) == 3
        and {c.rank for c in player.hand} == {"J", "Q", "K"}
    ):
        return 66 + extra, gold_delta

    final_pts = raw + extra
    if "liberation_of_7" in player.blessing_ids and raw == 21:
        final_pts *= 2

    return final_pts, gold_delta


def _trigger_elegy_transform(player: PlayerSimState, rng: random.Random) -> bool:
    """将牌库中随机 1 张非 7 牌（若全是 7 则任意 1 张）点数永久变为 7，并同步运行态。"""
    if not player.deck_cards and not player.remaining_deck:
        return False

    def _is_non7(c: Card) -> bool:
        return c.rank != "7"

    target_live = False
    old: Optional[Card] = None
    new_card: Optional[Card] = None
    rem_cands = [i for i, c in enumerate(player.remaining_deck) if _is_non7(c)]
    if rem_cands:
        ri = int(rng.choice(rem_cands))
        old = player.remaining_deck[ri]
        new_card = Card(rank="7", suit=old.suit, enchantment=old.enchantment)
        player.remaining_deck[ri] = new_card
        target_live = True
    else:
        cands = [i for i, c in enumerate(player.deck_cards) if _is_non7(c)]
        if not cands:
            cands = list(range(len(player.deck_cards)))
        if not cands:
            return False
        idx = int(rng.choice(cands))
        old = player.deck_cards[idx]
        new_card = Card(rank="7", suit=old.suit, enchantment=old.enchantment)
        player.deck_cards[idx] = new_card

    assert old is not None and new_card is not None
    deck_changed = any(c is new_card for c in player.deck_cards) or (
        not target_live and new_card in player.deck_cards
    )
    for cards in (player.deck_cards, player.hand, player.discarded):
        for i, c in enumerate(cards):
            if c is old:
                cards[i] = new_card
                if cards is player.deck_cards:
                    deck_changed = True
    if not deck_changed:
        for i, c in enumerate(player.deck_cards):
            if c == old:
                player.deck_cards[i] = new_card
                deck_changed = True
                break
    if target_live and not deck_changed:
        # 极端不一致（运行态与镜像脱节）兜底：仍保证 deck_cards 中随机 1 张非 7 变 7
        cands = [i for i, c in enumerate(player.deck_cards) if _is_non7(c)]
        if not cands:
            cands = list(range(len(player.deck_cards)))
        if cands:
            di = int(rng.choice(cands))
            dold = player.deck_cards[di]
            player.deck_cards[di] = Card(
                rank="7", suit=dold.suit, enchantment=dold.enchantment
            )
    return True


def add_card_to_hand(
    player: PlayerSimState,
    card: Card,
    config: SimRulesConfig,
    rng: random.Random,
    registry: BlessingRegistry = DEFAULT_REGISTRY,
    is_initial_deal: bool = False,
    on_draw_already_applied: bool = False,
    all_players: Optional[List[PlayerSimState]] = None,
) -> Dict[str, Any]:
    """将一张牌置入手牌并依次执行裁军 FIFO、王国附术、抽牌/保留祝福钩子及防爆/爆牌逻辑。"""
    hand_before = list(player.hand)
    discarded_len_before = len(player.discarded)
    limit_before = player.round_limit
    extra_before = player.round_extra_points
    score_bonus_before = player.round_score_bonus
    kings_before = player.kings_triggers_this_round
    override_before = player.score_override
    override_len_before = player.score_override_hand_len
    gold_before = player.gold

    # 1. 裁军 3 张 FIFO 顶替（当尚未在 fifo_before_rewind 提前顶替时）
    has_disarmament = "disarmament" in player.blessing_ids
    if has_disarmament and len(player.hand) >= config.disarmament_hand_limit:
        evicted = player.hand.pop(0)
        player.discarded.append(evicted)
        if player.score_override is not None:
            player.score_override_hand_len = max(0, player.score_override_hand_len - 1)

    # 2. 王国附术
    if card.enchantment == "kingdom":
        player.round_limit += config.kingdom_limit_bonus
        if config.is_enchantment_consumed("kingdom"):
            old_card = card
            card = Card(rank=old_card.rank, suit=old_card.suit, enchantment=None)
            _carry_temp_marker(old_card, card)
            _mirror_replace_card(player, old_card, card)

    # 3. 抽牌瞬间钩子（先于加入手牌，双生子等需要判定原手牌），再入手牌并分发保留钩子
    if not on_draw_already_applied:
        draw_results = registry.dispatch(
            "on_card_drawn",
            player,
            card=card,
            config=config,
            rng=rng,
            is_initial_deal=is_initial_deal,
            all_players=all_players,
        )
        card = _extract_drawn_card(draw_results, card)
    player.hand.append(card)
    registry.dispatch(
        "on_card_kept",
        player,
        card=card,
        config=config,
        rng=rng,
        is_initial_deal=is_initial_deal,
    )
    # 向后兼容：外部直接注册的自定义 on_card_added 钩子仍按原语义分发
    if not on_draw_already_applied:
        registry.dispatch(
            "on_card_added",
            player,
            card=card,
            config=config,
            rng=rng,
            is_initial_deal=is_initial_deal,
        )

    # 4. 爆牌与防爆判定（优先级：暴君 -> 7的挽歌 -> 命结 -> 爆牌+复生）
    raw = player.current_raw_score()
    if raw <= player.round_limit:
        return {"busted": False, "saved_by": None}

    if (
        "tyrant" in player.blessing_ids
        and "tyrant" not in player.once_per_round_used
        and (raw - player.round_limit) >= 9
    ):
        player.once_per_round_used.add("tyrant")
        player.round_limit += 10
        raw = player.current_raw_score()
        if raw <= player.round_limit:
            return {"busted": False, "saved_by": "tyrant"}

    if (
        "elegy_of_7" in player.blessing_ids
        and "elegy_of_7" not in player.once_per_round_used
        and raw <= 24
    ):
        player.once_per_round_used.add("elegy_of_7")
        player.score_override = 21
        player.score_override_hand_len = len(player.hand)
        player.round_score_bonus = 0
        _trigger_elegy_transform(player, rng)
        return {"busted": False, "saved_by": "elegy_of_7"}

    if (
        "fate_knot" in player.blessing_ids
        and "fate_knot" not in player.once_per_round_used
    ):
        player.once_per_round_used.add("fate_knot")
        # 官服实机逐帧实锤（R5 第8手 46+7=53 vs 上限 51 -> 0/53，+1血/+3金/+2上限）：
        # 同时持有可用「命结」与「复生」时，只要抽牌超原上限（哪怕仅超 1~2 点），两者必然同步发动：
        # 1) 先发动「复生」：回 1 血（不超上限）、永久与本轮上限 +2（51 -> 53）、获得 3 金块；
        # 2) 再发动「命结」：按抬升后的新上限计算溢出 max(0, raw - new_limit)（53 - 53 = 0）设为当前基础点数，绝不爆牌！
        # 单持「命结」时新上限即原上限（如 40 抽 46 -> 6）。
        revive_co_triggered = False
        if (
            "revive_buff" in player.blessing_ids
            and "revive_buff" not in player.once_per_round_used
        ):
            player.once_per_round_used.add("revive_buff")
            player.revive_triggered_this_round = True
            player.hp_carrot = min(player.hp_max, player.hp_carrot + 1)
            player.base_point_limit += 2
            player.round_limit += 2
            add_gold(player, 3)
            revive_co_triggered = True

        new_limit = player.round_limit
        overflow = max(0, raw - new_limit)
        player.score_override = overflow
        player.score_override_hand_len = len(player.hand)
        player.round_score_bonus = 0

        if player.current_raw_score() <= player.round_limit:
            return {
                "busted": False,
                "saved_by": "fate_knot+revive_buff" if revive_co_triggered else "fate_knot",
            }

    if (
        "revive_buff" in player.blessing_ids
        and "revive_buff" not in player.once_per_round_used
    ):
        player.once_per_round_used.add("revive_buff")
        player.revive_triggered_this_round = True
        # 官服实机确认：爆牌触发瞬间先立刻回 1 血（不超上限，先回血再待轮末扣血）、
        # 永久与本轮点数上限均 +2、立刻获得 3 金块（每轮限 1 次）。
        # 若上限 +2 后重算手牌点数 <= 新本轮上限，则包住点数不算爆牌，可继续本轮！
        player.hp_carrot = min(player.hp_max, player.hp_carrot + 1)
        player.base_point_limit += 2
        player.round_limit += 2
        add_gold(player, 3)
        raw = player.current_raw_score()
        if raw <= player.round_limit:
            return {"busted": False, "saved_by": "revive_buff"}

    player.is_busted = True
    player.decision_done = True
    return {"busted": True, "saved_by": None}


def process_drawn_card(
    player: PlayerSimState,
    card: Card,
    config: SimRulesConfig,
    rng: random.Random,
    registry: BlessingRegistry = DEFAULT_REGISTRY,
    is_initial_deal: bool = False,
    all_players: Optional[List[PlayerSimState]] = None,
) -> Dict[str, Any]:
    """处理刚抽到的牌：先结算黄金附术，再判定是否触发回溯子选择，否则直接入手。"""
    if card.enchantment == "gold":
        add_gold(player, config.gold_enchant_bonus)
        if config.is_enchantment_consumed("gold"):
            old_card = card
            card = Card(rank=old_card.rank, suit=old_card.suit, enchantment=None)
            _carry_temp_marker(old_card, card)
            _mirror_replace_card(player, old_card, card)

    if card.enchantment == "rewind":
        has_disarmament = "disarmament" in player.blessing_ids
        if (
            has_disarmament
            and len(player.hand) >= config.disarmament_hand_limit
            and config.disarmament_rewind_order == "fifo_before_rewind"
        ):
            evicted = player.hand.pop(0)
            player.discarded.append(evicted)
            if player.score_override is not None:
                player.score_override_hand_len = max(0, player.score_override_hand_len - 1)
        on_draw_applied = bool(config.rewind_keeps_on_draw_effects)
        if on_draw_applied:
            draw_results = registry.dispatch(
                "on_card_drawn",
                player,
                card=card,
                config=config,
                rng=rng,
                is_initial_deal=is_initial_deal,
                all_players=all_players,
            )
            card = _extract_drawn_card(draw_results, card)
        player.pending_choice = PendingChoice(
            kind="TABLE_REWIND",
            cards=[card],
            meta={
                "is_initial_deal": is_initial_deal,
                "on_draw_applied": on_draw_applied,
            },
        )
        return {"pending": "TABLE_REWIND"}

    return add_card_to_hand(
        player,
        card,
        config=config,
        rng=rng,
        registry=registry,
        is_initial_deal=is_initial_deal,
        all_players=all_players,
    )


def resolve_rewind_choice(
    player: PlayerSimState,
    keep: bool,
    config: SimRulesConfig,
    rng: random.Random,
    registry: BlessingRegistry = DEFAULT_REGISTRY,
    all_players: Optional[List[PlayerSimState]] = None,
) -> Dict[str, Any]:
    if player.pending_choice is None or player.pending_choice.kind != "TABLE_REWIND":
        raise ValueError("Player does not have a pending TABLE_REWIND choice.")
    card = player.pending_choice.cards[0]
    is_initial_deal = bool(player.pending_choice.meta.get("is_initial_deal", False))
    on_draw_applied = bool(player.pending_choice.meta.get("on_draw_applied", False))
    player.pending_choice = None

    if config.is_enchantment_consumed("rewind") and card.enchantment == "rewind":
        old_card = card
        card = Card(rank=old_card.rank, suit=old_card.suit, enchantment=None)
        _carry_temp_marker(old_card, card)
        _mirror_replace_card(player, old_card, card)

    if keep:
        return add_card_to_hand(
            player,
            card,
            config=config,
            rng=rng,
            registry=registry,
            is_initial_deal=is_initial_deal,
            on_draw_already_applied=on_draw_applied,
            all_players=all_players,
        )

    player.discarded.append(card)
    return {"busted": False, "saved_by": "rewind_discard"}


def settle_player_post_effects(
    player: PlayerSimState,
    config: SimRulesConfig,
    rng: random.Random,
    registry: BlessingRegistry = DEFAULT_REGISTRY,
) -> None:
    if config.is_enchantment_consumed("wild"):
        for i, c in enumerate(player.hand):
            if c.enchantment == "wild":
                new_card = Card(rank=c.rank, suit=c.suit, enchantment=None)
                _carry_temp_marker(c, new_card)
                player.hand[i] = new_card
                _mirror_replace_card(player, c, new_card)

    # 官服实机确认：爆牌那张牌仍在手牌中，所有「结算时」触发的附术/删牌/变牌/成长/给金祝福
    # 无论是否爆牌均照常按当前手牌结算；仅依赖未爆点数=21 的「7的解放 +3金」要求未爆牌。
    registry.dispatch("on_settlement_post", player, config=config, rng=rng)
    if (
        not player.is_busted
        and "liberation_of_7" in player.blessing_ids
        and player.current_raw_score() == 21
    ):
        add_gold(player, 3)

    if "gold_proliferation" in player.blessing_ids:
        add_gold(player, 3)
