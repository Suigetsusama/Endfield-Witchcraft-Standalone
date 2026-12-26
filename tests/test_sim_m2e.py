from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional

from core.models import Card, ShopItem, Suit
from core.shop_advisor import BlessingDB

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import (
    Action,
    ActionType,
    FULL_IMPLEMENTED_BLESSINGS,
    HeuristicBot,
    IMPLEMENTED_BLESSINGS,
    M1_IMPLEMENTED_BLESSINGS,
    M2_IMPLEMENTED_BLESSINGS,
    M2_NEW_BLESSINGS,
    M2E_NEW_BLESSINGS,
    RandomBot,
    ShopEngine,
    SimRulesConfig,
    WitchcraftBrawlEnv,
    run_match,
)
from sim.blessings_engine import (
    ALL_ENCHANTMENTS,
    DEFAULT_REGISTRY,
    STANDARD_SUITS,
    add_card_to_hand,
    add_gold,
    compute_settlement_score,
    is_temp_card,
    process_drawn_card,
    settle_player_post_effects,
)


def _load_db() -> BlessingDB:
    return BlessingDB(ROOT / "data" / "blessings.json")


class _FixedRng:
    """Fixed RNG for deterministic hook tests."""

    def __init__(self, num: float = 0.0, suit: Suit = Suit.HEARTS, ench: str = "gold") -> None:
        self.num = num
        self.suit = suit
        self.ench = ench

    def random(self) -> float:
        return self.num

    def choice(self, seq: Iterable[Any]) -> Any:
        items = list(seq)
        if not items:
            raise ValueError("empty sequence")
        if all(isinstance(x, Suit) for x in items):
            return self.suit if self.suit in items else items[0]
        if all(isinstance(x, str) for x in items):
            return self.ench if self.ench in items else items[0]
        return items[0]


def _fresh(
    blessings: Optional[List[str]] = None,
    seed: int = 1,
    config: Optional[SimRulesConfig] = None,
):
    cfg = config or SimRulesConfig()
    env = WitchcraftBrawlEnv(cfg, _load_db())
    p = env.reset(seed).players[0]
    p.blessing_ids = list(blessings or [])
    p.blessing_params = {}
    p.hand = []
    p.discarded = []
    p.remaining_deck = list(p.deck_cards)
    p.round_limit = p.base_point_limit
    p.round_extra_points = 0
    p.round_score_bonus = 0
    p.score_override = None
    p.score_override_hand_len = 0
    p.is_busted = False
    p.decision_done = False
    p.pending_choice = None
    p.once_per_round_used.clear()
    p.gold = 0
    p.perm_extra_points = 0
    p.temp_cards_this_round = []
    p.last_drawn_suit = None
    p.last_drawn_was_portrait = False
    p.cannot_gain_gold = False
    return env, p


def _cfg(**kwargs: Any) -> SimRulesConfig:
    return SimRulesConfig(**kwargs)


def test_full51_pool_alignment_and_zero_gui_isolation():
    db = _load_db()
    assert len(M1_IMPLEMENTED_BLESSINGS) == 17
    assert len(M2_NEW_BLESSINGS) == 12
    assert len(M2_IMPLEMENTED_BLESSINGS) == 29
    assert len(M2E_NEW_BLESSINGS) == 22
    assert IMPLEMENTED_BLESSINGS == M2_IMPLEMENTED_BLESSINGS
    assert len(FULL_IMPLEMENTED_BLESSINGS) == 55
    assert set(FULL_IMPLEMENTED_BLESSINGS) == set(db.by_id.keys())

    cfg = _cfg(blessing_pool_mode="full51")
    assert cfg.blessing_pool_mode == "full51"
    assert cfg.shop_time_limit_enabled is True
    assert cfg.shop_time_budget_sec == 90.0
    assert cfg.shop_action_time_costs == {
        "lock": 0.3,
        "refresh": 1.0,
        "buy_blessing": 1.2,
        "buy_suit_blessing": 2.2,
        "buy_pack": 3.0,
        "buy_change": 4.5,
    }

    shop = ShopEngine(cfg, db)
    reg = shop._eligible_pool(True, set())
    ext = shop._eligible_pool(False, set())
    ids = {b["id"] for b in reg} | {b["id"] for b in ext}
    assert ids == set(FULL_IMPLEMENTED_BLESSINGS)
    assert "value_inflation" in ids and "gold_proliferation" in ids

    # 既有默认池仍严格 29 条，unverified 开关语义不变
    assert {b["id"] for b in ShopEngine(SimRulesConfig(), db)._eligible_pool(True, set())}.issubset(
        set(M2_IMPLEMENTED_BLESSINGS)
    )
    off = ShopEngine(SimRulesConfig(unverified_blessings_enabled=False), db)
    on = ShopEngine(SimRulesConfig(unverified_blessings_enabled=True), db)
    assert "value_inflation" not in {b["id"] for b in off._eligible_pool(True, set())}
    assert "value_inflation" in {b["id"] for b in on._eligible_pool(True, set())}

    code = (
        "import sys; "
        "import sim, sim.config, sim.state, sim.blessings_engine, sim.shop_engine, "
        "sim.env, sim.agents; "
        "forbidden = ['PyQt6', 'cv2', 'rapidocr', 'rapidocr_onnxruntime', 'vision', 'ui']; "
        "hits = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "hits += [m for m in sys.modules if m == 'core.match_logger']; "
        "assert not hits, f'Forbidden modules imported: {hits}'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in proc.stdout


def test_blessing_consumerism_half_chance_perm_extra():
    cfg = _cfg()
    db = _load_db()
    env, p = _fresh(["consumerism"], seed=11, config=cfg)
    p.deck_cards = [Card("2", Suit.SPADES), Card("3", Suit.HEARTS)]
    p.remaining_deck = list(p.deck_cards)
    p.gold = 10
    env.state.phase = "SHOP"
    env.state.round_num = 2
    env.state.active_seat = 0
    p.shop_done = False
    p.shop_actions_taken = 0
    p.pending_choice = None
    p.shop_locked = [False, False]
    p.shop_items = [
        ShopItem(0, db.by_id["limit_expand"]["name"], db.by_id["limit_expand"]["description"], price=1),
        ShopItem(1, db.by_id["scavenger"]["name"], db.by_id["scavenger"]["description"], price=1),
    ]
    env._rng = _FixedRng(0.0)
    env.step(0, Action(ActionType.BUY_SLOT, 0))
    assert p.perm_extra_points == 1
    assert "limit_expand" in p.blessing_ids

    env._rng = _FixedRng(0.99)
    env.step(0, Action(ActionType.BUY_SLOT, 1))
    assert p.perm_extra_points == 1
    assert "scavenger" in p.blessing_ids


def test_blessing_all_in_blocks_all_gold_gains():
    cfg = _cfg()
    env, p = _fresh(["all_in"], seed=12, config=cfg)
    DEFAULT_REGISTRY.dispatch_single("all_in", "on_acquire", p, rng=random.Random(1), config=cfg)
    assert p.base_point_limit == 27
    assert p.perm_extra_points == 6
    assert p.cannot_gain_gold is True
    assert add_gold(p, 5) == 0 and p.gold == 0
    process_drawn_card(p, Card("5", Suit.HEARTS, enchantment="gold"), cfg, random.Random(2))
    assert p.gold == 0
    settle_player_post_effects(p, cfg, random.Random(3), DEFAULT_REGISTRY)
    assert p.gold == 0

    env2 = WitchcraftBrawlEnv(cfg, _load_db())
    st = env2.reset(13)
    p0 = st.players[0]
    p0.blessing_ids = ["all_in"]
    p0.cannot_gain_gold = False
    DEFAULT_REGISTRY.dispatch_single("all_in", "on_acquire", p0, rng=random.Random(4), config=cfg)
    p0.gold = 0
    p0.hand = [Card("10", Suit.SPADES), Card("10", Suit.HEARTS)]
    for idx, pl in enumerate(st.players[1:], start=1):
        pl.hand = [Card(str(6 - idx), Suit.CLUBS)]
        pl.decision_done = True
    env2._settle_round()
    assert p0.gold == 0
    assert st.last_round_summary["gold_gains"][0] == 0


def test_blessing_accumulate_suit_consecutive_suits():
    cfg = _cfg()
    env, p = _fresh(["accumulate_suit"], seed=14, config=cfg)
    rng = random.Random(21)
    add_card_to_hand(p, Card("2", Suit.HEARTS), cfg, rng)
    assert p.last_drawn_suit == Suit.HEARTS
    assert p.round_extra_points == 0 and p.gold == 0

    add_card_to_hand(p, Card("3", Suit.HEARTS), cfg, rng)
    assert p.round_extra_points == 1 and p.gold == 1
    add_card_to_hand(p, Card("4", Suit.SPADES), cfg, rng)
    assert p.last_drawn_suit == Suit.SPADES
    assert p.round_extra_points == 1 and p.gold == 1

    add_card_to_hand(p, Card("5", Suit.HEARTS, enchantment="wild"), cfg, rng)
    assert p.round_extra_points == 2 and p.gold == 2
    assert p.last_drawn_suit == Suit.SPADES
    add_card_to_hand(p, Card("6", Suit.SPADES), cfg, rng)
    assert p.round_extra_points == 3
    assert p.gold == 3


def test_blessing_branch_suit_shop_choose_and_round_start():
    cfg = _cfg()
    db = _load_db()
    env, p = _fresh([], seed=15, config=cfg)
    p.deck_cards = [
        Card("2", Suit.HEARTS),
        Card("3", Suit.HEARTS),
        Card("4", Suit.HEARTS),
        Card("5", Suit.HEARTS),
        Card("6", Suit.SPADES),
        Card("7", Suit.SPADES, enchantment="wild"),
        Card("8", Suit.SPADES),
        Card("9", Suit.SPADES),
        Card("10", Suit.CLUBS),
        Card("J", Suit.DIAMONDS),
    ]
    p.remaining_deck = list(p.deck_cards)
    p.gold = 10
    env.state.phase = "SHOP"
    env.state.round_num = 2
    env.state.active_seat = 0
    p.shop_done = False
    p.shop_actions_taken = 0
    p.pending_choice = None
    p.shop_locked = [False]
    info0 = db.by_id["branch_suit"]
    p.shop_items = [ShopItem(0, info0["name"], info0["description"], price=3)]
    env.step(0, Action(ActionType.BUY_SLOT, 0))
    assert "branch_suit" in p.blessing_ids
    assert p.pending_choice is not None and p.pending_choice.kind == "SHOP_CHOOSE_SUIT"
    assert env.legal_actions(0) == [Action(ActionType.CHOOSE_SUIT, i) for i in range(4)]
    env.step(0, Action(ActionType.CHOOSE_SUIT, 1))  # hearts
    assert p.blessing_params["branch_suit"] == "hearts"
    assert p.pending_choice is None

    p.round_limit = 21
    p.round_extra_points = 0
    DEFAULT_REGISTRY.dispatch(
        "on_round_start", p, rng=random.Random(2), config=cfg, all_players=env.state.players
    )
    # 4 hearts + 1 wild = 5 -> floor(5/2) = 2
    assert p.round_limit == 23
    assert p.round_extra_points == 2

    env2, p2 = _fresh(["branch_suit"], seed=16, config=cfg)
    assert "branch_suit" not in p2.blessing_params
    from sim.blessings_engine import ensure_blessing_params

    ensure_blessing_params(p2, random.Random(3))
    assert p2.blessing_params["branch_suit"] in {s.value for s in STANDARD_SUITS}


def test_blessing_assimilate_suit_round_start():
    cfg = _cfg()
    env, p = _fresh(["assimilate_suit"], seed=17, config=cfg)
    p.deck_cards = [
        Card("2", Suit.HEARTS),
        Card("3", Suit.HEARTS),
        Card("4", Suit.HEARTS, enchantment="wild"),
    ]
    p.remaining_deck = list(p.deck_cards)
    p.round_extra_points = 0
    DEFAULT_REGISTRY.dispatch_single(
        "assimilate_suit", "on_round_start", p, rng=random.Random(1), config=cfg
    )
    assert p.round_extra_points == 8

    p.round_extra_points = 0
    p.deck_cards = [Card("2", Suit.HEARTS), Card("3", Suit.SPADES)]
    DEFAULT_REGISTRY.dispatch_single(
        "assimilate_suit", "on_round_start", p, rng=random.Random(1), config=cfg
    )
    assert p.round_extra_points == 0


def test_blessing_expand_army_acquire_copy_and_pack():
    cfg = _cfg()
    env, p = _fresh(["expand_army"], seed=18, config=cfg)
    p.deck_cards = [Card("2", Suit.SPADES), Card("3", Suit.HEARTS)]
    p.remaining_deck = list(p.deck_cards)
    DEFAULT_REGISTRY.dispatch_single(
        "expand_army", "on_acquire", p, rng=random.Random(3), config=cfg
    )
    assert len(p.deck_cards) == 3
    ace = p.deck_cards[-1]
    assert ace.rank == "A" and ace.enchantment == "rewind" and ace.suit in STANDARD_SUITS

    before = len(p.deck_cards)
    DEFAULT_REGISTRY.dispatch(
        "on_card_acquired",
        p,
        card=Card("5", Suit.CLUBS),
        rng=random.Random(4),
        config=cfg,
    )
    assert len(p.deck_cards) == before + 1
    assert p.deck_cards[-1] == Card("5", Suit.CLUBS)

    env2, p2 = _fresh(["expand_army"], seed=19, config=cfg)
    p2.deck_cards = [Card("2", Suit.SPADES)]
    p2.remaining_deck = list(p2.deck_cards)
    p2.gold = 10
    env2.state.phase = "SHOP"
    env2.state.round_num = 2
    env2.state.active_seat = 0
    p2.shop_done = False
    p2.shop_actions_taken = 0
    p2.pending_choice = None
    p2.shop_locked = [False]
    p2.shop_items = [ShopItem(0, "黑桃牌包", "测试", price=1)]
    env2.step(0, Action(ActionType.BUY_SLOT, 0))
    assert p2.pending_choice is not None and p2.pending_choice.kind == "SHOP_PACK"
    chosen = p2.pending_choice.cards[0]
    env2.step(0, Action(ActionType.PACK_PICK, 0))
    assert len(p2.deck_cards) == 3
    assert sum(1 for c in p2.deck_cards if c == chosen) == 2

    env3, p3 = _fresh(["expand_army"], seed=20, config=cfg)
    p3.deck_cards = [Card("2", Suit.SPADES) for _ in range(60)]
    p3.remaining_deck = list(p3.deck_cards)
    DEFAULT_REGISTRY.dispatch(
        "on_card_acquired",
        p3,
        card=Card("9", Suit.HEARTS),
        rng=random.Random(5),
        config=cfg,
    )
    assert len(p3.deck_cards) == 60


def test_blessing_recruit_training_acquire_and_50pct():
    cfg = _cfg()
    env, p = _fresh(["recruit_training"], seed=21, config=cfg)
    base0 = p.base_point_limit
    DEFAULT_REGISTRY.dispatch_single(
        "recruit_training", "on_acquire", p, rng=random.Random(1), config=cfg
    )
    assert p.base_point_limit == base0 - 4
    b = p.base_point_limit
    DEFAULT_REGISTRY.dispatch(
        "on_card_acquired",
        p,
        card=Card("5", Suit.SPADES),
        rng=_FixedRng(0.0),
        config=cfg,
    )
    assert p.base_point_limit == b + 1
    b = p.base_point_limit
    DEFAULT_REGISTRY.dispatch(
        "on_card_acquired",
        p,
        card=Card("6", Suit.HEARTS),
        rng=_FixedRng(0.99),
        config=cfg,
    )
    assert p.base_point_limit == b


def test_blessing_one_is_three_temp_card_not_in_permanent_deck():
    cfg = _cfg()
    env, p = _fresh(["one_is_three"], seed=22, config=cfg)
    p.deck_cards = [Card("2", Suit.SPADES), Card("4", Suit.HEARTS)]
    p.remaining_deck = list(p.deck_cards)
    p.hand = []
    rng = random.Random(7)
    res = add_card_to_hand(p, Card("5", Suit.CLUBS), cfg, rng)
    assert not res["busted"]
    assert len(p.temp_cards_this_round) == 1
    t = p.temp_cards_this_round[0]
    assert t.rank == "3"
    assert t.enchantment in ALL_ENCHANTMENTS
    assert t.suit in STANDARD_SUITS
    assert is_temp_card(t)
    assert t in p.remaining_deck
    assert t not in p.deck_cards

    for pl in env.state.players:
        pl.decision_done = True
    env._settle_round()
    assert p.temp_cards_this_round == []
    assert all(not is_temp_card(c) for c in p.deck_cards)
    assert t not in p.deck_cards


def test_blessing_dread_limit_all_alive_players_plus_2():
    cfg = _cfg()
    env, p = _fresh(["dread_limit"], seed=23, config=cfg)
    b0 = p.base_point_limit
    DEFAULT_REGISTRY.dispatch_single("dread_limit", "on_acquire", p, rng=random.Random(1), config=cfg)
    assert p.base_point_limit == b0 - 5
    for pl in env.state.players:
        pl.round_limit = 21
    env.state.players[3].alive = False
    process_drawn_card(
        p,
        Card("5", Suit.SPADES),
        cfg,
        random.Random(4),
        all_players=env.state.players,
    )
    assert env.state.players[0].round_limit == 23
    assert env.state.players[1].round_limit == 23
    assert env.state.players[2].round_limit == 23
    assert env.state.players[3].round_limit == 21

    env2, p2 = _fresh(["dread_limit"], seed=24, config=cfg)
    p2.round_limit = 21
    process_drawn_card(p2, Card("5", Suit.SPADES), cfg, random.Random(5))
    assert p2.round_limit == 23


def test_blessing_ill_gotten_gold_start_and_draw_loss():
    cfg = _cfg()
    env, p = _fresh(["ill_gotten_gold"], seed=25, config=cfg)
    p.gold = 0
    DEFAULT_REGISTRY.dispatch_single(
        "ill_gotten_gold", "on_round_start", p, rng=random.Random(1), config=cfg
    )
    assert p.gold == 9
    for _ in range(6):
        DEFAULT_REGISTRY.dispatch_single(
            "ill_gotten_gold",
            "on_card_drawn",
            p,
            card=Card("2", Suit.SPADES),
            rng=random.Random(2),
            config=cfg,
        )
    assert p.gold == 0


def test_blessing_twins_existing_rank_bonus_vs_limit():
    cfg = _cfg()
    env, p = _fresh(["twins"], seed=26, config=cfg)
    p.hand = [Card("5", Suit.SPADES)]
    add_card_to_hand(p, Card("5", Suit.HEARTS), cfg, random.Random(1))
    assert p.round_extra_points == 1
    assert p.round_limit == 21

    env2, p2 = _fresh(["twins"], seed=27, config=cfg)
    p2.hand = [Card("5", Suit.SPADES)]
    add_card_to_hand(p2, Card("6", Suit.HEARTS), cfg, random.Random(1))
    assert p2.round_extra_points == 0
    assert p2.round_limit == 22


def test_blessing_crowd_gather_acquire_and_settlement():
    cfg = _cfg()
    env, p = _fresh(["crowd_gather"], seed=28, config=cfg)
    DEFAULT_REGISTRY.dispatch_single(
        "crowd_gather", "on_acquire", p, rng=random.Random(1), config=cfg
    )
    assert p.perm_extra_points == 2
    p.round_extra_points = 2
    p.round_limit = 100
    p.hand = [Card("2", Suit.SPADES) for _ in range(10)]
    sc, _ = compute_settlement_score(p, cfg)
    assert sc == 20 + 2 + 4
    p.gold = 0
    settle_player_post_effects(p, cfg, random.Random(2), DEFAULT_REGISTRY)
    assert p.gold == 4


def test_blessing_royal_marriage_score_gold_or_transform():
    cfg = _cfg()
    env, p = _fresh(["royal_marriage"], seed=29, config=cfg)
    p.round_limit = 100
    p.hand = [Card("J", Suit.SPADES), Card("Q", Suit.HEARTS), Card("2", Suit.CLUBS)]
    sc, _ = compute_settlement_score(p, cfg)
    assert sc == 10 + 10 + 2 + 3
    p.gold = 0
    settle_player_post_effects(p, cfg, random.Random(3), DEFAULT_REGISTRY)
    assert p.gold == 3

    env2, p2 = _fresh(["royal_marriage"], seed=30, config=cfg)
    p2.round_limit = 100
    p2.hand = [Card("2", Suit.SPADES)]
    p2.deck_cards = [Card("3", Suit.HEARTS), Card("4", Suit.CLUBS)]
    p2.remaining_deck = list(p2.deck_cards)
    p2.gold = 0
    settle_player_post_effects(p2, cfg, random.Random(5), DEFAULT_REGISTRY)
    assert p2.gold == 0
    assert len(p2.deck_cards) == 2
    assert sum(1 for c in p2.deck_cards if c.is_portrait) == 1


def test_blessing_inheritance_consecutive_portrait_and_gold_enchant():
    cfg = _cfg()
    env, p = _fresh(["inheritance"], seed=31, config=cfg)
    rng = random.Random(11)
    p.hand = []
    p.deck_cards = [Card("Q", Suit.HEARTS)]
    p.remaining_deck = list(p.deck_cards)
    add_card_to_hand(p, Card("J", Suit.SPADES), cfg, rng)
    assert p.last_drawn_was_portrait is True
    assert p.round_extra_points == 0
    assert p.hand[-1].enchantment is None
    add_card_to_hand(p, Card("Q", Suit.HEARTS), cfg, rng)
    assert p.last_drawn_was_portrait is True
    assert p.round_extra_points == 3
    assert p.hand[-1].enchantment == "gold"
    assert p.deck_cards[0] == Card("Q", Suit.HEARTS, enchantment="gold")
    add_card_to_hand(p, Card("9", Suit.SPADES), cfg, rng)
    assert p.last_drawn_was_portrait is False
    assert p.round_extra_points == 3


def test_blessing_kings_gift_acquire_two_portraits_and_settlement():
    cfg = _cfg()
    env, p = _fresh(["kings_gift"], seed=32, config=cfg)
    p.deck_cards = [Card("2", Suit.SPADES)]
    p.remaining_deck = list(p.deck_cards)
    DEFAULT_REGISTRY.dispatch_single(
        "kings_gift", "on_acquire", p, rng=random.Random(5), config=cfg
    )
    assert len(p.deck_cards) == 3
    assert all(c.is_portrait for c in p.deck_cards[1:])
    assert all(c.enchantment in ALL_ENCHANTMENTS for c in p.deck_cards[1:])

    p.hand = [Card("J", Suit.SPADES), Card("Q", Suit.HEARTS), Card("K", Suit.CLUBS)]
    p.gold = 0
    settle_player_post_effects(p, cfg, random.Random(6), DEFAULT_REGISTRY)
    assert p.gold == 6


def test_blessing_rose_interfere_acquire_and_copy_to_others():
    cfg = _cfg()
    env, p = _fresh(["rose_interfere"], seed=33, config=cfg)
    b0 = p.base_point_limit
    DEFAULT_REGISTRY.dispatch_single(
        "rose_interfere", "on_acquire", p, rng=random.Random(1), config=cfg
    )
    assert p.base_point_limit == b0 + 3
    p.deck_cards = [
        Card("10", Suit.HEARTS),
        Card("7", Suit.SPADES),
        Card("J", Suit.CLUBS),
    ]
    for pl in env.state.players[1:]:
        pl.deck_cards = [Card("2", Suit.SPADES)]
        pl.remaining_deck = list(pl.deck_cards)
    env.state.players[3].alive = False
    DEFAULT_REGISTRY.dispatch_single(
        "rose_interfere",
        "on_round_start",
        p,
        rng=random.Random(4),
        config=cfg,
        all_players=env.state.players,
    )
    assert len(p.deck_cards) == 3
    for seat in (1, 2):
        opp = env.state.players[seat]
        assert len(opp.deck_cards) == 2
        assert opp.deck_cards[-1] == Card("10", Suit.HEARTS)
    assert len(env.state.players[3].deck_cards) == 1

    env2, p0 = _fresh(["rose_interfere"], seed=34, config=cfg)
    p0.deck_cards = [Card("10", Suit.SPADES)]
    env2.state.players[1].deck_cards = [Card("2", Suit.CLUBS)]
    env2.state.players[2].deck_cards = [Card("3", Suit.CLUBS)]
    env2.state.players[3].deck_cards = [Card("4", Suit.CLUBS)]
    env2._start_round()
    for seat in (1, 2, 3):
        opp = env2.state.players[seat]
        assert sum(1 for c in opp.deck_cards if c == Card("10", Suit.SPADES)) == 1
        assert any(
            c == Card("10", Suit.SPADES)
            for c in (list(opp.hand) + list(opp.remaining_deck))
        )


def test_blessing_value_inflation_and_gold_proliferation():
    cfg = _cfg()
    env, p = _fresh(["value_inflation"], seed=35, config=cfg)
    DEFAULT_REGISTRY.dispatch_single(
        "value_inflation", "on_acquire", p, rng=random.Random(1), config=cfg
    )
    assert p.perm_extra_points == 3
    env2, p2 = _fresh(["gold_proliferation"], seed=36, config=cfg)
    p2.gold = 0
    settle_player_post_effects(p2, cfg, random.Random(2), DEFAULT_REGISTRY)
    assert p2.gold == 3


def test_blessing_last_place_gold_full_hand_bonus():
    cfg = _cfg()
    env, p = _fresh(["last_place_gold"], seed=37, config=cfg)
    p.round_limit = 100
    p.hand = [Card("2", Suit.SPADES) for _ in range(15)]
    sc, _ = compute_settlement_score(p, cfg)
    assert sc == 30 + 10
    p.hand = [Card("2", Suit.SPADES) for _ in range(14)]
    sc2, _ = compute_settlement_score(p, cfg)
    assert sc2 == 28


def test_blessing_obsession_of_7_settlement_and_shop_enter():
    cfg = _cfg()
    env, p = _fresh(["obsession_of_7"], seed=38, config=cfg)
    p.hand = [Card("7", Suit.SPADES)]
    p.deck_cards = [
        Card("2", Suit.HEARTS),
        Card("3", Suit.CLUBS, enchantment="gold"),
    ]
    p.remaining_deck = list(p.deck_cards)
    settle_player_post_effects(p, cfg, random.Random(1), DEFAULT_REGISTRY)
    assert sum(1 for c in p.deck_cards if c.enchantment == "rewind") == 1
    assert sum(1 for c in p.deck_cards if c.enchantment == "gold") == 1
    assert any(c == Card("2", Suit.HEARTS, enchantment="rewind") for c in p.deck_cards)

    env2, p2 = _fresh(["obsession_of_7"], seed=39, config=cfg)
    p2.hand = [Card("7", Suit.SPADES)]
    p2.deck_cards = [Card("4", Suit.HEARTS, enchantment="gold")]
    p2.remaining_deck = list(p2.deck_cards)
    settle_player_post_effects(p2, cfg, random.Random(2), DEFAULT_REGISTRY)
    assert p2.deck_cards[0].enchantment == "gold"

    env3, p3 = _fresh(["obsession_of_7"], seed=40, config=cfg)
    p3.deck_cards = [Card("7", Suit.SPADES), Card("5", Suit.HEARTS), Card("8", Suit.CLUBS)]
    p3.remaining_deck = list(p3.deck_cards)
    DEFAULT_REGISTRY.dispatch_single(
        "obsession_of_7", "on_enter_shop", p3, rng=random.Random(3), config=cfg
    )
    assert len(p3.deck_cards) == 3
    assert sum(1 for c in p3.deck_cards if c.rank == "7") == 2
    assert sum(1 for c in p3.deck_cards if c.enchantment is None) >= 2

    env4, p4 = _fresh(["obsession_of_7"], seed=41, config=cfg)
    p4.deck_cards = [Card("7", Suit.SPADES), Card("7", Suit.HEARTS)]
    DEFAULT_REGISTRY.dispatch_single(
        "obsession_of_7", "on_enter_shop", p4, rng=random.Random(4), config=cfg
    )
    assert p4.deck_cards == [Card("7", Suit.SPADES), Card("7", Suit.HEARTS)]


def test_blessing_blood_exchange_draw_gold_and_reduce_rank():
    cfg = _cfg()
    env, p = _fresh(["blood_exchange"], seed=42, config=cfg)
    rng = random.Random(21)
    p.gold = 0
    add_card_to_hand(p, Card("3", Suit.HEARTS), cfg, rng)
    assert p.gold == 1
    assert p.hand[-1].rank == "3"

    p.gold = 0
    p.deck_cards = [Card("7", Suit.CLUBS)]
    p.remaining_deck = list(p.deck_cards)
    add_card_to_hand(p, Card("7", Suit.CLUBS), cfg, rng)
    assert p.hand[-1].rank == "6"
    assert p.deck_cards[0].rank == "6"
    assert p.gold == 0

    env2, p2 = _fresh(["blood_exchange"], seed=43, config=cfg)
    p2.deck_cards = [Card("10", Suit.SPADES)]
    p2.remaining_deck = list(p2.deck_cards)
    add_card_to_hand(p2, Card("10", Suit.SPADES), cfg, rng)
    assert p2.hand[-1].rank == "9"
    assert p2.deck_cards[0].rank == "9"


def test_blessing_expansion_of_7_add_sevens_or_delete_non7():
    cfg = _cfg()
    env, p = _fresh(["expansion_of_7"], seed=44, config=cfg)
    p.deck_cards = [Card("2", Suit.SPADES), Card("7", Suit.HEARTS)]
    p.remaining_deck = list(p.deck_cards)
    p.hand = [Card("7", Suit.HEARTS)]
    settle_player_post_effects(p, cfg, random.Random(1), DEFAULT_REGISTRY)
    assert len(p.deck_cards) == 4
    assert all(c.rank == "7" for c in p.deck_cards[-2:])
    assert all(c.enchantment in ALL_ENCHANTMENTS for c in p.deck_cards[-2:])

    env2, p2 = _fresh(["expansion_of_7"], seed=45, config=cfg)
    p2.deck_cards = [
        Card("7", Suit.SPADES),
        Card("5", Suit.HEARTS),
        Card("9", Suit.CLUBS),
    ]
    p2.remaining_deck = list(p2.deck_cards)
    p2.hand = [Card("7", Suit.SPADES), Card("5", Suit.HEARTS)]
    settle_player_post_effects(p2, cfg, random.Random(2), DEFAULT_REGISTRY)
    assert len(p2.deck_cards) == 2
    assert all(c.rank == "7" or c.rank == "9" for c in p2.deck_cards)
    assert all(c.rank == "7" for c in p2.hand)

    env3, p3 = _fresh(["expansion_of_7"], seed=46, config=cfg)
    p3.deck_cards = [Card("5", Suit.SPADES)]
    p3.remaining_deck = list(p3.deck_cards)
    p3.hand = [Card("5", Suit.SPADES)]
    settle_player_post_effects(p3, cfg, random.Random(3), DEFAULT_REGISTRY)
    assert len(p3.deck_cards) >= 1


def test_existing_goliath_liberation_elegy_details():
    cfg = _cfg()
    env, p = _fresh(["goliath"], seed=47, config=cfg)
    assert p.base_point_limit == 21
    DEFAULT_REGISTRY.dispatch_single("goliath", "on_acquire", p, rng=random.Random(1), config=cfg)
    assert p.base_point_limit == 26
    assert p.round_limit == 26

    env2, p2 = _fresh(["liberation_of_7"], seed=48, config=cfg)
    p2.round_limit = 100
    p2.gold = 0
    p2.hand = [Card("10", Suit.SPADES), Card("9", Suit.HEARTS), Card("2", Suit.CLUBS)]
    sc, _ = compute_settlement_score(p2, cfg)
    assert sc == 42
    settle_player_post_effects(p2, cfg, random.Random(2), DEFAULT_REGISTRY)
    assert p2.gold == 3

    env3, p3 = _fresh(["liberation_of_7"], seed=49, config=cfg)
    p3.round_limit = 100
    p3.gold = 0
    p3.hand = [Card("10", Suit.SPADES), Card("9", Suit.HEARTS)]
    sc3, _ = compute_settlement_score(p3, cfg)
    assert sc3 == 19
    settle_player_post_effects(p3, cfg, random.Random(3), DEFAULT_REGISTRY)
    assert p3.gold == 0

    env4, p4 = _fresh(["elegy_of_7"], seed=50, config=cfg)
    p4.hand = [Card("10", Suit.SPADES), Card("8", Suit.CLUBS)]
    p4.round_limit = 21
    p4.deck_cards = [Card("2", Suit.SPADES), Card("3", Suit.HEARTS)]
    p4.remaining_deck = list(p4.deck_cards)
    res4 = add_card_to_hand(p4, Card("6", Suit.DIAMONDS), cfg, random.Random(4))
    assert res4["saved_by"] == "elegy_of_7"
    assert not p4.is_busted
    assert p4.current_raw_score() == 21
    assert any(c.rank == "7" for c in p4.remaining_deck)
    assert sum(1 for c in p4.deck_cards if c.rank == "7") == 1

    env5, p5 = _fresh(["elegy_of_7"], seed=51, config=cfg)
    p5.hand = [Card("10", Suit.SPADES), Card("10", Suit.HEARTS)]
    p5.round_limit = 21
    p5.deck_cards = [Card("2", Suit.SPADES)]
    p5.remaining_deck = list(p5.deck_cards)
    res5 = add_card_to_hand(p5, Card("6", Suit.DIAMONDS), cfg, random.Random(5))
    assert res5["busted"] is True
    assert p5.is_busted is True
    assert p5.deck_cards[0].rank == "2"


def test_shop_time_budget_costs_and_legal_action_filter():
    cfg = _cfg(shop_time_budget_sec=10.0)
    db = _load_db()
    env = WitchcraftBrawlEnv(cfg, db)
    st = env.reset(101)
    for pl in st.players:
        pl.decision_done = True
    env._settle_round()
    assert st.phase == "SHOP"
    p = st.players[0]
    assert p.shop_time_remaining == 10.0
    assert env.observe(0).shop_time_remaining == 10.0

    p.gold = 100
    p.shop_done = False
    p.shop_actions_taken = 0
    p.pending_choice = None
    p.shop_locked = [False] * 4
    p.shop_items = [
        ShopItem(0, "大牌牌包", "测试", price=1),
        ShopItem(1, "花色变化", "测试", price=2),
        ShopItem(2, db.by_id["morph_suit"]["name"], db.by_id["morph_suit"]["description"], price=3),
        ShopItem(3, db.by_id["limit_expand"]["name"], db.by_id["limit_expand"]["description"], price=3),
    ]
    assert env.shop_action_time_cost(p, Action(ActionType.BUY_SLOT, 0)) == 3.0
    assert env.shop_action_time_cost(p, Action(ActionType.BUY_SLOT, 1)) == 4.5
    assert env.shop_action_time_cost(p, Action(ActionType.BUY_SLOT, 2)) == 2.2
    assert env.shop_action_time_cost(p, Action(ActionType.BUY_SLOT, 3)) == 1.2
    assert env.shop_action_time_cost(p, Action(ActionType.TOGGLE_LOCK, 0)) == 0.3
    assert env.shop_action_time_cost(p, Action(ActionType.REFRESH)) == 1.0
    assert env.shop_action_time_cost(p, Action(ActionType.FINISH_SHOP)) == 0.0

    p.shop_time_remaining = 0.25
    legal = set(env.legal_actions(0))
    assert legal == {Action(ActionType.FINISH_SHOP)}
    p.shop_time_remaining = 0.35
    legal = set(env.legal_actions(0))
    assert Action(ActionType.FINISH_SHOP) in legal
    assert Action(ActionType.TOGGLE_LOCK, 0) in legal
    assert Action(ActionType.BUY_SLOT, 3) not in legal
    p.shop_time_remaining = 1.25
    legal = set(env.legal_actions(0))
    assert Action(ActionType.BUY_SLOT, 3) in legal
    assert Action(ActionType.REFRESH) in legal
    assert Action(ActionType.BUY_SLOT, 0) not in legal
    p.shop_time_remaining = 4.5
    assert Action(ActionType.BUY_SLOT, 1) in set(env.legal_actions(0))

    p.shop_time_remaining = 10.0
    p.gold = 100
    env.step(0, Action(ActionType.BUY_SLOT, 0))
    assert p.shop_time_remaining == 7.0
    assert p.pending_choice is not None and p.pending_choice.kind == "SHOP_PACK"
    env.step(0, Action(ActionType.PACK_SKIP))
    assert p.shop_time_remaining == 7.0
    env.step(0, Action(ActionType.BUY_SLOT, 1))
    assert p.shop_time_remaining == 2.5
    assert p.pending_choice is not None and p.pending_choice.kind == "SHOP_TARGET"
    env.step(0, Action(ActionType.SELECT_CARD_SKIP))
    assert p.shop_time_remaining == 2.5
    env.step(0, Action(ActionType.BUY_SLOT, 2))
    assert p.shop_time_remaining == 0.3
    assert p.pending_choice is not None and p.pending_choice.kind == "SHOP_CHOOSE_SUIT"
    assert Action(ActionType.CHOOSE_SUIT, 0) in set(env.legal_actions(0))
    env.step(0, Action(ActionType.CHOOSE_SUIT, 0))
    assert p.pending_choice is None
    assert p.shop_time_remaining == 0.3
    assert Action(ActionType.TOGGLE_LOCK, 3) in set(env.legal_actions(0))
    assert Action(ActionType.FINISH_SHOP) in set(env.legal_actions(0))


def test_shop_time_limit_prevents_infinite_rich_pack_buying():
    def _run(config: SimRulesConfig) -> int:
        env = WitchcraftBrawlEnv(config, _load_db())
        st = env.reset(202)
        for pl in st.players:
            pl.decision_done = True
        env._settle_round()
        assert st.phase == "SHOP"
        p = st.players[0]
        st.active_seat = 0
        p.gold = 100
        p.pending_choice = None
        p.shop_done = False
        p.shop_actions_taken = 0
        p.shop_locked = [False]
        p.shop_items = [ShopItem(0, "大牌牌包", "测试", price=1)]
        count = 0
        while count < 40:
            if Action(ActionType.BUY_SLOT, 0) not in env.legal_actions(0):
                break
            env.step(0, Action(ActionType.BUY_SLOT, 0))
            count += 1
            assert p.pending_choice is not None and p.pending_choice.kind == "SHOP_PACK"
            env.step(0, Action(ActionType.PACK_SKIP))
            if count >= 40:
                break
            if Action(ActionType.REFRESH) not in env.legal_actions(0):
                break
            env.step(0, Action(ActionType.REFRESH))
            p.shop_items = [ShopItem(0, "大牌牌包", "测试", price=1)]
            p.shop_locked = [False]
            p.pending_choice = None
        assert Action(ActionType.FINISH_SHOP) in set(env.legal_actions(0))
        return count

    limited = _run(
        _cfg(
            shop_time_budget_sec=60.0,
            shop_time_limit_enabled=True,
            max_shop_actions_per_round=300,
        )
    )
    unlimited = _run(
        _cfg(
            shop_time_budget_sec=60.0,
            shop_time_limit_enabled=False,
            max_shop_actions_per_round=300,
        )
    )
    assert 1 <= limited <= 20
    assert unlimited > limited


def test_change_card_pre_draw_effects_same_screen():
    cfg = _cfg()
    db = _load_db()
    env = WitchcraftBrawlEnv(cfg, db)
    st = env.reset(303)
    p = st.players[0]
    p.deck_cards = [
        Card(r, Suit.HEARTS) for r in ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J")
    ]
    p.remaining_deck = list(p.deck_cards)
    p.gold = 10
    p.pending_choice = None
    p.shop_done = False
    p.shop_actions_taken = 0
    p.shop_locked = [False]
    p.shop_items = [ShopItem(0, "随机变化", "测试", price=2)]
    st.phase = "SHOP"
    st.round_num = 2
    st.active_seat = 0
    env.step(0, Action(ActionType.BUY_SLOT, 0))
    assert p.pending_choice is not None and p.pending_choice.kind == "SHOP_TARGET"
    effects0 = list(p.pending_choice.meta.get("effects", []))
    assert len(effects0) == 4
    idxs = list(p.pending_choice.meta["deck_indices"])
    assert len(idxs) == 7
    env.step(0, Action(ActionType.SELECT_CARD, idxs[0]))
    assert p.pending_choice is not None and p.pending_choice.kind == "SHOP_CHANGE_EFFECT"
    effects1 = list(p.pending_choice.meta.get("effects", []))
    assert effects1 == effects0
    assert len(effects1) == 4
    assert Action(ActionType.CHANGE_EFFECT_PICK, 0) in set(env.legal_actions(0))
    assert Action(ActionType.CHANGE_EFFECT_SKIP) in set(env.legal_actions(0))


def _full51_invariant(env: WitchcraftBrawlEnv) -> None:
    st = env.state
    cfg = env.config
    for p in st.players:
        pending = 0
        if p.pending_choice is not None and p.pending_choice.kind in (
            "TABLE_REWIND",
            "TABLE_ENLIST",
        ):
            pending = len(p.pending_choice.cards)
        total = len(p.hand) + len(p.remaining_deck) + len(p.discarded) + pending
        expected = len(p.deck_cards) + len(p.temp_cards_this_round)
        assert total == expected, f"Seat {p.seat} conservation {total} != {expected}"
        assert p.gold >= 0
        assert 0 <= p.hp_carrot <= p.hp_max
        assert p.alive == (p.hp_carrot > 0)
        hand_cap = (
            cfg.disarmament_hand_limit
            if "disarmament" in p.blessing_ids
            else cfg.regular_hand_limit
        )
        assert len(p.hand) <= hand_cap
        assert len(p.deck_cards) >= 1


def test_full51_full_match_stress_random_and_heuristic_deterministic():
    db = _load_db()
    cfg = SimRulesConfig(
        blessing_pool_mode="full51",
        table_turn_mode="turn_sync",
        shop_time_limit_enabled=True,
    )
    random_results = []
    for i in range(16):
        env = WitchcraftBrawlEnv(cfg, db)
        policies = [RandomBot() for _ in range(4)]
        res = run_match(env, policies, seed=7000 + i, invariant_checker=_full51_invariant)
        assert env.state.done
        assert res["steps"] < 20000
        random_results.append(res)

    env_replay = WitchcraftBrawlEnv(cfg, db)
    res_replay = run_match(
        env_replay,
        [RandomBot() for _ in range(4)],
        seed=7000,
        invariant_checker=_full51_invariant,
    )
    assert res_replay == random_results[0]

    for i in range(4):
        env = WitchcraftBrawlEnv(cfg, db)
        policies = [HeuristicBot(db, env) for _ in range(4)]
        res = run_match(env, policies, seed=8000 + i, invariant_checker=_full51_invariant)
        assert env.state.done
        assert res["steps"] < 20000


def test_standing_player_ace_reupgrades_when_dread_limit_raises_cap():
    """官服实机确认：停牌后若场上「忌惮」继续抽牌拉高全员上限，停牌方原本按 1 点计的 A 在上限足够时自动变回 11 点。"""
    from sim.state import PlayerSimState

    cfg = SimRulesConfig(blessing_pool_mode="full51", table_turn_mode="turn_sync")
    p_stand = PlayerSimState(
        seat=0,
        name="StandingAce",
        alive=True,
        round_limit=21,
        decision_done=True,
        hand=[Card("10", Suit.SPADES), Card("5", Suit.HEARTS), Card("A", Suit.CLUBS)],
    )
    p_dread = PlayerSimState(
        seat=1,
        name="DreadHolder",
        alive=True,
        round_limit=16,
        blessing_ids=["dread_limit"],
        hand=[Card("2", Suit.DIAMONDS)],
    )
    # 停牌时 10+5+1=16（A 因 26 > 21 自动降为 1）
    assert p_stand.current_raw_score() == 16
    rng = random.Random(77)
    all_p = [p_stand, p_dread]
    # 忌惮抽 2 次 -> 上限 21->25，26 > 25 仍为 16
    for rk in ("2", "3"):
        DEFAULT_REGISTRY.dispatch("on_card_drawn", p_dread, card=Card(rk, Suit.SPADES), config=cfg, rng=rng, all_players=all_p)
    assert p_stand.round_limit == 25
    assert p_stand.current_raw_score() == 16
    # 忌惮再抽第 3 次 -> 上限 25->27，停牌方小 A 自动从 1 变大回 11 -> 10+5+11=26！
    DEFAULT_REGISTRY.dispatch("on_card_drawn", p_dread, card=Card("4", Suit.SPADES), config=cfg, rng=rng, all_players=all_p)
    assert p_stand.round_limit == 27
    assert p_stand.current_raw_score() == 26
    settled, _ = compute_settlement_score(p_stand, cfg)
    assert settled == 26


def test_fate_knot_and_revive_buff_co_trigger_official():
    """官服实机逐帧确认（R5 第8手 46+7=53 vs 上限 51 -> 0/53）：
    同时持有「命结」与「复生」且抽牌超原上限（无论仅超 1~2 点还是超 ≥3 点）时两者必然同步发动：
    先由复生回 1 血、永久与本轮点数上限 +2、+3 金块，再由命结按抬升后的新上限算溢出 max(0, raw - new_limit) 并阻止爆牌。"""
    from core.models import GameState
    from core.solver import solve_turn
    from sim.blessings_engine import add_card_to_hand
    from sim.ismcts import _can_survive_bust
    from sim.state import PlayerSimState

    cfg = SimRulesConfig(blessing_pool_mode="full51", table_turn_mode="turn_sync")
    rng = random.Random(101)

    # 场景 A：仅超原上限 2 点（实机复现 46+7=53 vs 上限 51 -> 复生抬至 53，命结按新上限归零 0/53）
    p_exact = PlayerSimState(
        seat=0,
        name="ExactOver2",
        alive=True,
        hp_carrot=7,
        hp_max=10,
        gold=10,
        base_point_limit=51,
        round_limit=51,
        blessing_ids=["fate_knot", "revive_buff"],
        hand=[
            Card("8", Suit.CLUBS),
            Card("4", Suit.DIAMONDS),
            Card("7", Suit.DIAMONDS),
            Card("7", Suit.SPADES),
            Card("2", Suit.HEARTS),
            Card("10", Suit.SPADES),
            Card("8", Suit.HEARTS),
        ],
    )
    assert p_exact.current_raw_score() == 46
    res_a = add_card_to_hand(p_exact, Card("7", Suit.HEARTS), cfg, rng)
    assert res_a == {"busted": False, "saved_by": "fate_knot+revive_buff"}
    assert p_exact.is_busted is False
    assert p_exact.current_raw_score() == 0  # 53 - 53 = 0
    assert p_exact.round_limit == 53
    assert p_exact.base_point_limit == 53
    assert p_exact.hp_carrot == 8
    assert p_exact.gold == 13
    assert "fate_knot" in p_exact.once_per_round_used
    assert "revive_buff" in p_exact.once_per_round_used
    # 后续再抽 ♠9 -> 直接从 0 加到 9
    res_next = add_card_to_hand(p_exact, Card("9", Suit.SPADES), cfg, rng)
    assert res_next == {"busted": False, "saved_by": None}
    assert p_exact.current_raw_score() == 9

    # 场景 B：超原上限 6 点（40 抽 46 -> 复生抬至 42，命结按新上限 42 算溢出 46 - 42 = 4）
    p = PlayerSimState(
        seat=0,
        name="FateRevive",
        alive=True,
        hp_carrot=7,
        hp_max=10,
        gold=5,
        base_point_limit=40,
        round_limit=40,
        blessing_ids=["fate_knot", "revive_buff"],
        hand=[
            Card("10", Suit.SPADES),
            Card("10", Suit.HEARTS),
            Card("10", Suit.CLUBS),
            Card("8", Suit.DIAMONDS),
        ],
    )
    assert p.current_raw_score() == 38
    res = add_card_to_hand(p, Card("8", Suit.SPADES), cfg, rng)
    assert res == {"busted": False, "saved_by": "fate_knot+revive_buff"}
    assert p.is_busted is False
    assert p.current_raw_score() == 4  # 按复生后新上限 42 计算溢出 46 - 42 = 4
    assert p.round_limit == 42  # 复生本轮上限 +2
    assert p.base_point_limit == 42  # 复生永久上限 +2
    assert p.hp_carrot == 8  # 复生回 1 血
    assert p.gold == 8  # 复生 +3 金块
    assert "fate_knot" in p.once_per_round_used
    assert "revive_buff" in p.once_per_round_used
    assert p.revive_triggered_this_round is True

    # 同轮两者均已用完，若再次累加超过新上限 42 则正常爆牌
    for _ in range(3):
        r_ok = add_card_to_hand(p, Card("10", Suit.HEARTS), cfg, rng)
        assert r_ok["busted"] is False
    assert p.current_raw_score() == 34
    r_bust = add_card_to_hand(p, Card("10", Suit.CLUBS), cfg, rng)
    assert r_bust == {"busted": True, "saved_by": None}
    assert p.is_busted is True

    # ISMCTS 判定一致（无论超 2 点还是超 6 点均为 fate_knot+revive_buff）
    p_chk = PlayerSimState(
        seat=0,
        name="Chk",
        round_limit=40,
        blessing_ids=["fate_knot", "revive_buff"],
    )
    assert _can_survive_bust(p_chk, 42, 40, Card("4", Suit.SPADES)) == (True, "fate_knot+revive_buff")
    assert _can_survive_bust(p_chk, 46, 40, Card("8", Suit.SPADES)) == (True, "fate_knot+revive_buff")

    # 实机算牌引擎 solve_turn 同步对齐（0% 爆牌、复生不死 100%、溢出分 4、新上限 42；超 2 点归 0）
    st = GameState(
        round_num=5,
        point_limit=40,
        current_score_ocr=38,
        hand=[
            Card("10", Suit.SPADES),
            Card("10", Suit.HEARTS),
            Card("10", Suit.CLUBS),
            Card("8", Suit.DIAMONDS),
        ],
        blessing_ids=["fate_knot", "revive_buff"],
        remaining_deck=[Card("8", Suit.SPADES), Card("4", Suit.SPADES)],
    )
    sr = solve_turn(st)
    assert sr.immediate_bust_prob == 0.0
    assert sr.revive_bust_prob == 0.0
    assert sr.revive_survive_prob == 1.0
    d8 = next(d for d in sr.next_draw_breakdown if "8" in d.card_label)
    d4 = next(d for d in sr.next_draw_breakdown if "4" in d.card_label)
    assert d8.new_score == 4 and d8.new_limit == 42 and d8.saved_by_revive is True
    assert d4.new_score == 0 and d4.new_limit == 42 and d4.saved_by_revive is True
