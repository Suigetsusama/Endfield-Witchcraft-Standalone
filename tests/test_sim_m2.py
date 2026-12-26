from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import Card, GameState, ShopItem, Suit
from core.shop_advisor import BlessingDB
from core.solver import solve_turn
from sim import (
    Action,
    ActionType,
    HeuristicBot,
    IMPLEMENTED_BLESSINGS,
    M1_IMPLEMENTED_BLESSINGS,
    M2_IMPLEMENTED_BLESSINGS,
    M2_NEW_BLESSINGS,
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
    compute_settlement_score,
    process_drawn_card,
    resolve_rewind_choice,
    settle_player_post_effects,
)
from sim.replay_calibrator import (
    CalibrationMetrics,
    collect_sim_metrics,
    compare_metrics,
    extract_real_metrics,
    format_calibration_report,
)
from sim.state import PendingChoice


def _load_db() -> BlessingDB:
    return BlessingDB(ROOT / "data" / "blessings.json")


class _ScriptRng:
    """Deterministic scripted RNG for hook unit tests."""

    def __init__(self, suit: Suit = Suit.HEARTS, enchantment: str = "gold") -> None:
        self.suit = suit
        self.enchantment = enchantment

    def choice(self, seq: Iterable[Any]) -> Any:
        items = list(seq)
        if not items:
            raise ValueError("empty sequence")
        if all(isinstance(x, Suit) for x in items):
            return self.suit if self.suit in items else items[0]
        if all(isinstance(x, str) for x in items):
            return self.enchantment if self.enchantment in items else items[0]
        return items[0]


def _fresh_player(
    blessings: List[str],
    seed: int = 1,
    config: Optional[SimRulesConfig] = None,
):
    cfg = config or SimRulesConfig()
    db = _load_db()
    env = WitchcraftBrawlEnv(cfg, db)
    p = env.reset(seed).players[0]
    p.blessing_ids = list(blessings)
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
    p.once_per_round_used.clear()
    p.gold = 0
    p.perm_extra_points = 0
    return env, p


def _assert_m2_invariants(env: WitchcraftBrawlEnv) -> None:
    st = env.state
    reg_limit = env.config.regular_blessing_slots
    for p in st.players:
        pending = 0
        if p.pending_choice is not None and p.pending_choice.kind in ("TABLE_REWIND", "TABLE_ENLIST"):
            pending = len(p.pending_choice.cards)
        total = len(p.hand) + len(p.remaining_deck) + len(p.discarded) + pending
        assert total == len(p.deck_cards), (
            f"Seat {p.seat} card conservation failed: {total} != {len(p.deck_cards)}"
        )
        assert 0 <= p.hp_carrot <= p.hp_max
        assert p.alive == (p.hp_carrot > 0)
        assert p.gold >= 0
        assert len(p.blessing_ids) == len(set(p.blessing_ids))
        assert env.shop_engine.count_regular_slots(p) <= reg_limit
        for bid in p.blessing_ids:
            assert bid in M2_IMPLEMENTED_BLESSINGS, f"Unexpected non-M2 blessing: {bid}"
        hand_cap = (
            env.config.disarmament_hand_limit
            if "disarmament" in p.blessing_ids
            else env.config.regular_hand_limit
        )
        assert len(p.hand) <= hand_cap
    if not st.done:
        actor = env.current_actor()
        assert actor is not None
        assert st.players[actor].alive
        assert len(env.legal_actions(actor)) > 0
    else:
        assert env.current_actor() is None
        assert st.phase == "DONE"


def test_zero_gui_ocr_import_isolation_including_calibrator():
    code = (
        "import sys; "
        "import sim, sim.config, sim.state, sim.blessings_engine, sim.shop_engine, "
        "sim.env, sim.agents, sim.replay_calibrator; "
        "forbidden = ['PyQt6', 'cv2', 'rapidocr', 'rapidocr_onnxruntime', 'vision', 'ui']; "
        "hits = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "hits += [m for m in sys.modules if m == 'core.match_logger']; "
        "assert not hits, f'Forbidden modules imported: {hits}'; "
        "assert 'sim.replay_calibrator' in sys.modules; "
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


def test_m2_blessing_sets_and_config_defaults():
    assert len(M1_IMPLEMENTED_BLESSINGS) == 17
    assert len(M2_NEW_BLESSINGS) == 12
    assert M1_IMPLEMENTED_BLESSINGS.isdisjoint(M2_NEW_BLESSINGS)
    assert M2_IMPLEMENTED_BLESSINGS == (M1_IMPLEMENTED_BLESSINGS | M2_NEW_BLESSINGS)
    assert len(M2_IMPLEMENTED_BLESSINGS) == 29
    assert IMPLEMENTED_BLESSINGS == M2_IMPLEMENTED_BLESSINGS
    cfg = SimRulesConfig()
    assert cfg.blessing_pool_mode == "m2"
    assert cfg.m1_implemented_only is False
    assert cfg.refresh_cost_cap == 3
    assert cfg.unverified_blessings_enabled is False


def test_blessing_scavenger():
    cfg = SimRulesConfig()
    env = WitchcraftBrawlEnv(cfg, _load_db())
    p = env.reset(2026).players[0]
    p.blessing_ids = ["scavenger"]
    base_before = p.base_point_limit
    deck_before = len(p.deck_cards)

    env._start_round()

    assert p.base_point_limit == base_before + 2
    assert p.round_limit == p.base_point_limit
    assert len(p.deck_cards) == deck_before + 1
    added = [c for c in p.deck_cards if c.enchantment is not None]
    assert len(added) == 1
    assert added[0].rank == "10"
    assert added[0].suit in STANDARD_SUITS
    assert added[0].enchantment in ALL_ENCHANTMENTS
    assert len(p.hand) + len(p.remaining_deck) + len(p.discarded) == len(p.deck_cards)


def test_blessing_perpetual_check():
    cfg = SimRulesConfig()
    env, p = _fresh_player(["perpetual_check"])
    rng = random.Random(3)

    p.deck_cards = [Card("2", Suit.SPADES), Card("3", Suit.HEARTS), Card("4", Suit.CLUBS)]
    p.remaining_deck = list(p.deck_cards)
    DEFAULT_REGISTRY.dispatch_single("perpetual_check", "on_acquire", p, rng=rng, config=cfg)
    assert sum(1 for c in p.deck_cards if c.enchantment == "gold") == 1
    assert p.remaining_deck == p.deck_cards

    p.deck_cards = [
        Card("2", Suit.SPADES, enchantment="gold"),
        Card("3", Suit.HEARTS, enchantment="wild"),
    ]
    p.remaining_deck = list(p.deck_cards)
    DEFAULT_REGISTRY.dispatch_single("perpetual_check", "on_acquire", p, rng=rng, config=cfg)
    assert all(c.enchantment == "gold" for c in p.deck_cards)

    p.deck_cards = [Card("2", Suit.SPADES), Card("5", Suit.CLUBS)]
    p.remaining_deck = list(p.deck_cards)
    DEFAULT_REGISTRY.dispatch_single(
        "perpetual_check", "on_enter_shop", p, rng=random.Random(9), config=cfg
    )
    assert sum(1 for c in p.deck_cards if c.enchantment == "gold") == 1


def test_blessing_converge_suit():
    cfg = SimRulesConfig()
    env, p = _fresh_player(["converge_suit"])
    rng = random.Random(5)
    DEFAULT_REGISTRY.dispatch_single("converge_suit", "on_acquire", p, rng=rng, config=cfg)
    bound = p.blessing_params["converge_suit"]
    assert bound in {s.value for s in STANDARD_SUITS}

    base0, gold0 = p.base_point_limit, p.gold
    DEFAULT_REGISTRY.dispatch("on_card_acquired", p, card=Card("5", Suit(bound)), rng=rng, config=cfg)
    assert p.base_point_limit == base0 + 1 and p.gold == gold0 + 1

    other = next(s for s in STANDARD_SUITS if s.value != bound)
    DEFAULT_REGISTRY.dispatch("on_card_acquired", p, card=Card("5", other), rng=rng, config=cfg)
    assert p.base_point_limit == base0 + 1 and p.gold == gold0 + 1

    wild_card = Card("5", other, enchantment="wild")
    DEFAULT_REGISTRY.dispatch("on_card_acquired", p, card=wild_card, rng=rng, config=cfg)
    assert p.base_point_limit == base0 + 2 and p.gold == gold0 + 2


def test_converge_suit_links_with_scavenger_and_pack():
    cfg = SimRulesConfig()
    db = _load_db()

    env, p = _fresh_player(["scavenger", "converge_suit"])
    p.blessing_params = {"converge_suit": "hearts"}
    base0, gold0, deck0 = p.base_point_limit, p.gold, len(p.deck_cards)
    script_rng = _ScriptRng(Suit.HEARTS, "gold")
    DEFAULT_REGISTRY.dispatch_single("scavenger", "on_round_start", p, rng=script_rng, config=cfg)
    assert p.base_point_limit == base0 + 3
    assert p.gold == gold0 + 1
    assert len(p.deck_cards) == deck0 + 1
    assert p.deck_cards[-1] == Card("10", Suit.HEARTS, enchantment="gold")

    env3 = WitchcraftBrawlEnv(cfg, db)
    p3 = env3.reset(77).players[0]
    p3.blessing_ids = ["converge_suit"]
    p3.blessing_params = {"converge_suit": "hearts"}
    p3.gold = 0
    base3, deck3 = p3.base_point_limit, len(p3.deck_cards)
    selected = Card("5", Suit.HEARTS)
    p3.pending_choice = PendingChoice(
        kind="SHOP_PACK",
        cards=[selected, Card("6", Suit.SPADES), Card("7", Suit.CLUBS)],
        meta={"pack_title": "红桃牌包"},
    )
    env3.state.phase = "SHOP"
    env3.state.active_seat = 0
    env3.step(0, Action(ActionType.PACK_PICK, 0))
    assert p3.base_point_limit == base3 + 1
    assert p3.gold == 1
    assert len(p3.deck_cards) == deck3 + 1
    assert selected in p3.deck_cards


def test_blessing_morph_suit():
    cfg = SimRulesConfig()
    env, p = _fresh_player(["morph_suit"])
    deck = [Card("2", Suit.HEARTS) for _ in range(8)] + [
        Card("3", Suit.SPADES),
        Card("4", Suit.SPADES),
    ]
    p.deck_cards = list(deck)
    p.remaining_deck = list(deck)
    rng = random.Random(1)

    DEFAULT_REGISTRY.dispatch_single("morph_suit", "on_acquire", p, rng=rng, config=cfg)
    assert p.blessing_params["morph_suit"] == "hearts"
    assert p.base_point_limit == 22
    assert sum(1 for c in p.deck_cards if c.suit == Suit.HEARTS) == 9
    assert len(p.deck_cards) == 10

    DEFAULT_REGISTRY.dispatch_single("morph_suit", "on_enter_shop", p, rng=rng, config=cfg)
    assert p.base_point_limit == 23
    assert all(c.suit == Suit.HEARTS for c in p.deck_cards)

    before = list(p.deck_cards)
    DEFAULT_REGISTRY.dispatch_single("morph_suit", "on_enter_shop", p, rng=rng, config=cfg)
    assert p.base_point_limit == 24
    assert p.deck_cards == before


def test_blessing_full_roster():
    cfg = SimRulesConfig()
    env, p = _fresh_player(["full_roster"])
    p.hand = [Card("5", Suit.SPADES)]
    p.round_extra_points = 0
    p.round_limit = p.base_point_limit

    for n, extra in [(10, 4), (15, 6), (9, 2)]:
        p.deck_cards = [Card("3", Suit.CLUBS) for _ in range(n)]
        sc, gold_delta = compute_settlement_score(p, cfg)
        assert sc == 5 + extra, f"n={n}"
        assert gold_delta == 0


def test_blessing_attrition():
    cfg = SimRulesConfig()
    env, p = _fresh_player(["attrition"])
    p.hand = [Card("5", Suit.SPADES)]
    p.round_extra_points = 0
    p.round_limit = p.base_point_limit
    for n, extra in [(8, 2), (10, 3), (12, 4), (15, 5)]:
        p.deck_cards = [Card("3", Suit.CLUBS) for _ in range(n)]
        sc, gold_delta = compute_settlement_score(p, cfg)
        assert sc == 5 + extra, f"n={n}"
        assert gold_delta == 0


def test_blessing_award_medal():
    cfg = SimRulesConfig()
    env, p = _fresh_player(["award_medal"])
    p.deck_cards = [
        Card("2", Suit.SPADES),
        Card("3", Suit.HEARTS),
        Card("J", Suit.CLUBS),
        Card("Q", Suit.DIAMONDS),
        Card("4", Suit.SPADES),
    ]
    p.remaining_deck = list(p.deck_cards)
    DEFAULT_REGISTRY.dispatch_single("award_medal", "on_acquire", p, rng=_ScriptRng(), config=cfg)
    assert len(p.deck_cards) == 3
    assert sum(1 for c in p.deck_cards if c.is_portrait) == 2
    assert len(p.remaining_deck) == len(p.deck_cards)

    env2, p2 = _fresh_player(["award_medal"])
    p2.deck_cards = [Card("5", Suit.SPADES)]
    p2.remaining_deck = list(p2.deck_cards)
    DEFAULT_REGISTRY.dispatch_single("award_medal", "on_acquire", p2, rng=_ScriptRng(), config=cfg)
    assert len(p2.deck_cards) == 1

    env3, p3 = _fresh_player(["award_medal"])
    portraits = [
        Card("J", Suit.SPADES),
        Card("Q", Suit.HEARTS),
        Card("K", Suit.CLUBS),
        Card("J", Suit.DIAMONDS),
    ]
    p3.deck_cards = list(portraits)
    p3.remaining_deck = list(portraits)
    env3._start_round()
    assert p3.round_extra_points == len(portraits)
    assert p3.round_limit == p3.base_point_limit

    p3.deck_cards = [Card("J", Suit.SPADES), Card("2", Suit.HEARTS)]
    env3._start_round()
    assert p3.round_extra_points == 0


def test_blessing_gravity_of_7():
    cfg = SimRulesConfig()
    env, p = _fresh_player(["gravity_of_7"])
    ranks = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A", "J", "Q", "K"]
    suits = [Suit.SPADES, Suit.HEARTS]
    cards = []
    for i, r in enumerate(ranks):
        cards.append(Card(r, suits[i % 2], enchantment=("gold" if i == 0 else None)))
    p.deck_cards = list(cards)
    p.remaining_deck = list(cards)

    DEFAULT_REGISTRY.dispatch_single("gravity_of_7", "on_acquire", p, config=cfg)
    expected = ["3", "4", "5", "6", "7", "7", "7", "8", "9", "A", "J", "Q", "K"]
    assert [c.rank for c in p.deck_cards] == expected
    assert [c.suit for c in p.deck_cards] == [suits[i % 2] for i in range(len(ranks))]
    assert p.deck_cards[0].enchantment == "gold"
    assert p.deck_cards[1].enchantment is None
    assert p.remaining_deck == p.deck_cards

    DEFAULT_REGISTRY.dispatch_single("gravity_of_7", "on_enter_shop", p, config=cfg)
    expected2 = ["4", "5", "6", "7", "7", "7", "7", "7", "8", "A", "J", "Q", "K"]
    assert [c.rank for c in p.deck_cards] == expected2
    assert p.remaining_deck == p.deck_cards


def test_blessing_limit_expand():
    cfg = SimRulesConfig()
    env, p = _fresh_player(["limit_expand"])
    assert p.base_point_limit == 21
    DEFAULT_REGISTRY.dispatch_single("limit_expand", "on_acquire", p, config=cfg)
    assert p.base_point_limit == 25


def test_blessing_elitism():
    cfg = SimRulesConfig()

    env, p = _fresh_player(["elitism"])
    small_deck = [Card("2", Suit.SPADES) for _ in range(11)]
    p.deck_cards = list(small_deck)
    p.remaining_deck = list(small_deck)
    DEFAULT_REGISTRY.dispatch_single("elitism", "on_acquire", p, rng=_ScriptRng(), config=cfg)
    assert len(p.deck_cards) == 11
    assert all(c.enchantment is None for c in p.deck_cards)
    assert p.base_point_limit == 21

    env2, p2 = _fresh_player(["elitism", "converge_suit"])
    p2.blessing_params = {"converge_suit": "hearts"}
    p2.gold = 0
    deck12 = [Card("2", Suit.SPADES) for _ in range(9)] + [
        Card("A", Suit.CLUBS) for _ in range(3)
    ]
    p2.deck_cards = list(deck12)
    p2.remaining_deck = list(deck12)
    script_rng = _ScriptRng(Suit.HEARTS, "gold")
    DEFAULT_REGISTRY.dispatch_single("elitism", "on_acquire", p2, rng=script_rng, config=cfg)
    assert len(p2.deck_cards) == 12
    assert sum(1 for c in p2.deck_cards if c.is_ace) == 6
    new_aces = p2.deck_cards[-3:]
    assert all(c.rank == "A" for c in new_aces)
    assert all(c.suit == Suit.HEARTS for c in new_aces)
    assert all(c.enchantment in ALL_ENCHANTMENTS for c in new_aces)
    assert p2.base_point_limit == 24
    assert p2.gold == 3
    assert len(p2.remaining_deck) == 12


def test_blessing_goliath_and_fate_knot_rollback():
    rng = random.Random(123)
    combos = [(False, True), (True, True), (False, False), (True, False)]
    for include_ace, can_bust in combos:
        cfg = SimRulesConfig(goliath_rule={"include_ace": include_ace, "can_bust": can_bust})

        env, p = _fresh_player(["goliath"], config=cfg)
        res = add_card_to_hand(p, Card("2", Suit.SPADES), cfg, rng)
        assert not res["busted"]
        if can_bust:
            assert p.round_score_bonus == 10 and p.round_extra_points == 0
            assert p.current_raw_score() == 12
        else:
            assert p.round_score_bonus == 0 and p.round_extra_points == 10
            assert p.current_raw_score() == 2

        env, p = _fresh_player(["goliath"], config=cfg)
        add_card_to_hand(p, Card("A", Suit.HEARTS), cfg, rng)
        if include_ace:
            if can_bust:
                assert p.round_score_bonus == 10 and p.round_extra_points == 0
            else:
                assert p.round_score_bonus == 0 and p.round_extra_points == 10
        else:
            assert p.round_score_bonus == 0 and p.round_extra_points == 0

        env, p = _fresh_player(["goliath"], config=cfg)
        add_card_to_hand(p, Card("J", Suit.CLUBS), cfg, rng)
        assert p.round_score_bonus == 0 and p.round_extra_points == 0


def test_goliath_bust_modes_and_fate_knot_rollback():
    rng = random.Random(321)
    cfg_bust = SimRulesConfig(goliath_rule={"include_ace": False, "can_bust": True})
    env, p = _fresh_player(["goliath"], config=cfg_bust)
    p.hand = [Card("10", Suit.SPADES), Card("9", Suit.HEARTS)]
    p.round_limit = 21
    res = add_card_to_hand(p, Card("2", Suit.CLUBS), cfg_bust, rng)
    assert res["busted"] is True
    assert p.is_busted is True

    cfg_safe = SimRulesConfig(goliath_rule={"include_ace": False, "can_bust": False})
    env, p = _fresh_player(["goliath"], config=cfg_safe)
    p.hand = [Card("10", Suit.SPADES), Card("9", Suit.HEARTS)]
    p.round_limit = 21
    res = add_card_to_hand(p, Card("2", Suit.CLUBS), cfg_safe, rng)
    assert res["busted"] is False
    assert p.round_extra_points == 10
    sc, _ = compute_settlement_score(p, cfg_safe)
    assert sc == 21 + 10

    cfg_fk = SimRulesConfig(goliath_rule={"include_ace": False, "can_bust": True})
    env, p = _fresh_player(["goliath", "fate_knot"], config=cfg_fk)
    p.hand = [Card("10", Suit.SPADES), Card("9", Suit.HEARTS)]
    p.round_limit = 21
    res = add_card_to_hand(p, Card("2", Suit.CLUBS), cfg_fk, rng)
    assert res["saved_by"] == "fate_knot"
    assert not p.is_busted
    assert p.round_score_bonus == 0
    assert p.round_limit == 21
    assert len(p.hand) == 3 and p.hand[-1] == Card("2", Suit.CLUBS)
    assert p.current_raw_score() == 10  # (10 + 9 + 2 + 10歌莉娅 = 31) - 21 = 10
    assert p.discarded == []


def test_blessing_bluff_high():
    cfg = SimRulesConfig(bluff_high_decay_per_draw=5)
    env, p = _fresh_player(["bluff_high"], config=cfg)
    assert p.base_point_limit == 21
    DEFAULT_REGISTRY.dispatch_single("bluff_high", "on_acquire", p, config=cfg)
    assert p.base_point_limit == 46
    p.round_limit = p.base_point_limit
    rng = random.Random(7)

    add_card_to_hand(p, Card("2", Suit.SPADES), cfg, rng, is_initial_deal=True)
    assert p.round_limit == 46
    add_card_to_hand(p, Card("3", Suit.HEARTS), cfg, rng, is_initial_deal=False)
    assert p.round_limit == 46 - 5

    cfg3 = SimRulesConfig(bluff_high_decay_per_draw=3)
    env3, p3 = _fresh_player(["bluff_high"], config=cfg3)
    DEFAULT_REGISTRY.dispatch_single("bluff_high", "on_acquire", p3, config=cfg3)
    p3.round_limit = p3.base_point_limit
    add_card_to_hand(p3, Card("4", Suit.CLUBS), cfg3, rng, is_initial_deal=False)
    assert p3.round_limit == p3.base_point_limit - 3


def test_m2_default_pool_and_full_invariants_selfplay():
    cfg = SimRulesConfig()
    db = _load_db()

    def _full_pool(shop_engine):
        reg = shop_engine._eligible_pool(True, set())
        ext = shop_engine._eligible_pool(False, set())
        return {b["id"] for b in reg} | {b["id"] for b in ext}

    shop_m2 = ShopEngine(cfg, db)
    pool_m2 = _full_pool(shop_m2)
    assert pool_m2 == set(M2_IMPLEMENTED_BLESSINGS)
    assert "value_inflation" not in pool_m2 and "gold_proliferation" not in pool_m2

    pool_m1 = _full_pool(ShopEngine(SimRulesConfig(blessing_pool_mode="m1"), db))
    assert pool_m1 == set(M1_IMPLEMENTED_BLESSINGS)

    shop_force = ShopEngine(SimRulesConfig(blessing_pool_mode="m2", m1_implemented_only=True), db)
    assert _full_pool(shop_force) == set(M1_IMPLEMENTED_BLESSINGS)

    pool_all = _full_pool(ShopEngine(SimRulesConfig(blessing_pool_mode="all"), db))
    expected_verified = {b["id"] for b in db.blessings if bool(b.get("verified_ingame", True))}
    assert pool_all == expected_verified

    env = WitchcraftBrawlEnv(cfg, db)
    for seed in (5001, 5002, 5003):
        res = run_match(
            env, [RandomBot() for _ in range(4)], seed=seed, invariant_checker=_assert_m2_invariants
        )
        assert env.state.done
        assert res["steps"] < 20000

    h_policies = [HeuristicBot(db, env) for _ in range(4)]
    for seed in (5101, 5102):
        res = run_match(env, h_policies, seed=seed, invariant_checker=_assert_m2_invariants)
        assert env.state.done
        assert res["steps"] < 20000


def test_m2_heuristic_1v3_vs_random():
    db = _load_db()
    env = WitchcraftBrawlEnv(SimRulesConfig(), db)
    policies = [HeuristicBot(db, env), RandomBot(), RandomBot(), RandomBot()]
    n_matches = 20
    wins = 0
    rank_sum = 0
    for i in range(n_matches):
        res = run_match(env, policies, seed=3000 + i)
        if 0 in res["winner_seats"]:
            wins += 1
        rank_sum += res["rankings"][0]
    win_rate = wins / n_matches
    avg_rank = rank_sum / n_matches
    print(
        f"\n[M2 29-pool HeuristicBot 1v3 vs RandomBot] matches={n_matches}, "
        f"win_rate={win_rate:.3f} ({wins}/{n_matches}), avg_rank={avg_rank:.3f}"
    )
    assert win_rate >= 0.55
    assert avg_rank < 1.8


def _write_synth_logs(tmp_path: Path) -> Path:
    log_dir = tmp_path / "match_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    sid = "synth_sess"
    records: List[Dict[str, Any]] = []

    def add(event: str, rnd: int, data: Dict[str, Any]) -> None:
        records.append(
            {
                "schema_version": "1.0",
                "session_id": sid,
                "seq": len(records) + 1,
                "event": event,
                "round": rnd,
                "turn": 1,
                "data": data,
            }
        )

    def settle(rnd: int, pen: int, hp_delta: int, gold_delta: int, score: int, limit: int) -> None:
        add(
            "round_settlement",
            rnd,
            {
                "settled_round": rnd,
                "failure_penalty": pen,
                "my_score": score,
                "my_limit": limit,
                "hp_before": 10,
                "hp_after": 10 + hp_delta,
                "hp_delta": hp_delta,
                "gold_delta": gold_delta,
            },
        )

    settle(1, 1, 0, 6, 15, 21)
    settle(1, 1, 0, 99, 15, 21)
    settle(2, 2, -2, 4, 22, 21)


    def item(slot: int, title: str, price: int, disc: int = 0, **extra: Any) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "slot_index": slot,
            "title": title,
            "description": "",
            "price": price,
            "discount_pct": disc,
            "is_locked": False,
        }
        base.update(extra)
        return base

    item_a = item(0, "食腐者", 6, 0, matched_blessing_id="scavenger", is_locked=True)
    item_b = item(1, "永续支票", 3, 50, matched_blessing_id="perpetual_check")
    item_c = item(
        2,
        "方块牌包",
        1,
        0,
        is_pack=True,
        description="随机查看3张方块牌，可以选择1张加入牌库。",
    )
    item_d = item(0, "容器扩张", 6, 0, matched_blessing_id="limit_expand")
    item_junk = item(0, "X", 6, 0)
    item_bad = item(0, "未知商品X", 999, 0)

    def shop(rnd: int, rc: int, slots_used: int, items: List[Dict[str, Any]]) -> None:
        add(
            "shop_snapshot",
            rnd,
            {"shop_refresh_cost": rc, "blessing_count_ocr": slots_used, "items": items},
        )


    shop(2, 0, 1, [item_a, item_b, item_c])
    shop(2, 0, 1, [item_a, item_b, item_c])
    shop(2, 1, 1, [item_d, item_b, item_c])
    shop(2, 2, 1, [item_a, item_b, item_c])
    shop(2, 3, 1, [item_junk, item_b, item_c])
    shop(2, 3, 1, [item_bad, item_b, item_c])

    settle(3, 2, -3, 50, 15, 21)
    settle(4, 3, -3, -20, 15, 21)
    add(
        "round_settlement",
        5,
        {"settled_round": 5, "failure_penalty": 3, "my_score": 15, "my_limit": 21, "gold_delta": 6},
    )
    settle(6, 3, 0, 8, 20, 21)

    item_extra = item(0, "命结", 10, 0, matched_blessing_id="fate_knot", description="额外祝福")
    item_change = item(1, "随机变化", 2, 0, description="变化牌库中1张牌。")
    item_pack2 = item(
        2,
        "梅花牌包",
        1,
        0,
        is_pack=True,
        description="随机查看3张梅花牌，可以选择1张加入牌库。",
    )
    shop(6, 0, 4, [item_extra, item_change, item_pack2])

    fp = log_dir / "match_synth.jsonl"
    fp.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    return log_dir


def test_replay_calibrator_synthetic_fixture(tmp_path):
    log_dir = _write_synth_logs(tmp_path)
    m = extract_real_metrics(log_dir, db=_load_db())

    assert m.source == "real"
    assert m.matches_count == 1
    assert m.total_settlements == 3
    assert m.avg_match_rounds == pytest.approx(6.0)
    assert m.median_match_rounds == pytest.approx(6.0)
    assert m.loss_rate == pytest.approx(1 / 3, abs=1e-4)
    assert m.bust_rate == pytest.approx(1 / 3, abs=1e-4)
    assert m.penalty_by_round == {1: 1.0, 2: 2.0, 6: 3.0}
    assert m.win_gold_by_round == {1: 6.0, 6: 8.0}
    assert m.loss_gold_by_round == {2: 4.0}

    assert m.total_shop_offers == 7
    assert m.overall_discount_rate == pytest.approx(1 / 7, abs=1e-4)
    assert m.slot_discount_rates == {
        0: 0.0,
        1: 0.5,
        2: 0.0,
        3: 0.0,
        4: 0.0,
    }
    assert m.regular_blessing_slot_discount_rates == {
        0: 0.0,
        1: 1.0,
        2: 0.0,
        3: 0.0,
        4: 0.0,
    }
    assert m.pre_full_category_shares == pytest.approx(
        {"regular_blessing": 0.75, "extra_blessing": 0.0, "pack": 0.25, "change": 0.0}
    )
    assert m.post_full_category_shares == pytest.approx(
        {"regular_blessing": 0.0, "extra_blessing": 1 / 3, "pack": 1 / 3, "change": 1 / 3},
        abs=1e-4,
    )
    assert m.refresh_cost_counts == {0: 2, 1: 1, 2: 1, 3: 1}
    assert m.max_refresh_cost_seen == 3
    assert m.pack_type_shares["方块牌包"] == pytest.approx(0.5)
    assert m.pack_type_shares["梅花牌包"] == pytest.approx(0.5)


def test_replay_calibrator_compare_and_format(tmp_path):
    real = extract_real_metrics(_write_synth_logs(tmp_path), db=_load_db())
    sim = CalibrationMetrics(
        source="sim",
        matches_count=4,
        total_settlements=10,
        avg_match_rounds=5.0,
        median_match_rounds=5.0,
        loss_rate=0.5,
        bust_rate=0.1,
        win_gold_by_round={1: 6.0},
        loss_gold_by_round={2: 4.5},
        total_shop_offers=20,
        overall_discount_rate=0.5,
        slot_discount_rates={0: 0.5, 1: 0.5, 2: 0.0},
        regular_blessing_slot_discount_rates={0: 0.5, 1: 0.5, 2: 0.0},
        pre_full_category_shares={
            "regular_blessing": 0.5,
            "extra_blessing": 0.0,
            "pack": 0.5,
            "change": 0.0,
        },
        post_full_category_shares={
            "regular_blessing": 0.0,
            "extra_blessing": 0.0,
            "pack": 0.5,
            "change": 0.5,
        },
        refresh_cost_counts={0: 4, 1: 2, 2: 1, 3: 1},
        max_refresh_cost_seen=3,
        pack_type_shares={"大牌牌包": 1.0},
    )
    report = compare_metrics(real, sim)

    assert report.avg_match_rounds_delta == pytest.approx(-1.0)
    assert report.loss_rate_delta == pytest.approx(0.5 - 1 / 3, abs=1e-4)
    assert report.bust_rate_delta == pytest.approx(0.1 - 1 / 3, abs=1e-4)
    assert report.overall_discount_rate_delta == pytest.approx(0.5 - 1 / 7, abs=1e-4)
    assert report.slot_discount_deltas == {
        0: 0.5,
        1: 0.0,
        2: 0.0,
        3: 0.0,
        4: 0.0,
    }
    assert report.pre_full_l1_error == pytest.approx(0.5, abs=1e-4)
    assert report.post_full_l1_error == pytest.approx(2 / 3, abs=1e-3)
    assert report.win_gold_r1_5_delta == pytest.approx(0.0)
    assert report.loss_gold_r1_5_delta == pytest.approx(0.5)
    assert isinstance(report.findings, list) and len(report.findings) >= 3
    assert any("刷新费用封顶一致" in f for f in report.findings)


def test_replay_calibrator_real_logs_and_sim_comparison():
    log_dir = ROOT / "data" / "match_logs"
    if not log_dir.exists():
        pytest.skip("data/match_logs not present")
    db = _load_db()
    real = extract_real_metrics(log_dir, db=db)
    assert real.source == "real"
    assert real.matches_count > 0
    assert real.total_settlements > 0
    assert real.total_shop_offers > 0
    assert real.max_refresh_cost_seen <= 3
    assert real.overall_discount_rate > 0.0
    assert sum(real.pre_full_category_shares.values()) == pytest.approx(1.0, abs=1e-3)
    assert sum(real.post_full_category_shares.values()) == pytest.approx(1.0, abs=1e-3)
    assert sum(real.pack_type_shares.values()) == pytest.approx(1.0, abs=1e-3)

    sim = collect_sim_metrics(
        config=SimRulesConfig(), db=db, n_matches=12, seed=42, bot="random"
    )
    assert sim.source == "sim"
    assert sim.matches_count == 12
    assert sim.total_settlements > 0
    assert sim.total_shop_offers > 0
    assert sim.max_refresh_cost_seen <= 3

    report = compare_metrics(real, sim)
    assert isinstance(report.findings, list) and len(report.findings) >= 3
    text = format_calibration_report(report)
    assert "Sim-vs-Real" in text
    assert "Real" in text and "Sim" in text
    assert "刷新费用" in text
    assert "诊断结论" in text
    print("\n" + text)


def test_discovered_blessings_json_not_polluted_by_m2_sim():
    disc_path = ROOT / "data" / "discovered_blessings.json"
    assert not disc_path.exists()
    db = _load_db()
    env = WitchcraftBrawlEnv(SimRulesConfig(), db)
    run_match(env, [RandomBot() for _ in range(4)], seed=9101)
    run_match(env, [HeuristicBot(db, env), RandomBot(), RandomBot(), RandomBot()], seed=9102)
    run_match(env, [HeuristicBot(db, env) for _ in range(4)], seed=9103)
    assert not disc_path.exists()


def test_rewind_discard_keeps_on_draw_blessings_and_no_double_trigger():
    cfg = SimRulesConfig()
    rng = random.Random(7)

    cases = [
        (["siege_city"], Card("10", Suit.SPADES), {}, 25, 0),
        (["crimson_form"], Card("9", Suit.HEARTS), {}, 22, 0),
        (["crimson_form"], Card("9", Suit.DIAMONDS), {}, 22, 0),
        (["dark_humor"], Card("9", Suit.SPADES), {}, 22, 0),
        (["dark_humor"], Card("9", Suit.CLUBS), {}, 22, 0),
        (["grow_strong"], Card("9", Suit.HEARTS), {"grow_strong_suit": "hearts"}, 22, 1),
    ]
    for blessings, card_base, params, expected_limit, expected_gold in cases:
        _env, p = _fresh_player(blessings, config=cfg)
        p.blessing_params = dict(params)
        p.round_limit = 21
        p.gold = 0
        rewind_card = Card(card_base.rank, card_base.suit, enchantment="rewind")
        res = process_drawn_card(p, rewind_card, cfg, rng)
        assert res == {"pending": "TABLE_REWIND"}
        assert p.pending_choice is not None
        assert p.pending_choice.meta["on_draw_applied"] is True
        assert p.round_limit == expected_limit
        assert p.gold == expected_gold

        resolve_rewind_choice(p, keep=False, config=cfg, rng=rng)
        assert p.round_limit == expected_limit
        assert p.gold == expected_gold
        assert len(p.hand) == 0
        assert rewind_card in p.discarded

    # Combined keep path must not apply on_card_drawn a second time.
    _env, p = _fresh_player(
        ["siege_city", "crimson_form", "dark_humor", "grow_strong"], config=cfg
    )
    p.blessing_params = {"grow_strong_suit": "hearts"}
    p.round_limit = 21
    p.gold = 0
    card = Card("10", Suit.HEARTS, enchantment="rewind")
    process_drawn_card(p, card, cfg, rng)
    assert p.round_limit == 27
    assert p.gold == 1
    resolve_rewind_choice(p, keep=True, config=cfg, rng=rng)
    assert p.round_limit == 27
    assert p.gold == 1
    assert len(p.hand) == 1

    # kings_portrait only triggers when kept, and only once.
    _env, p = _fresh_player(["kings_portrait"], config=cfg)
    p.hand = [Card("J", Suit.SPADES), Card("Q", Suit.SPADES)]
    p.round_limit = 21
    p.gold = 0
    p.kings_triggers_this_round = 0
    rewind_k = Card("K", Suit.SPADES, enchantment="rewind")
    process_drawn_card(p, rewind_k, cfg, rng)
    assert p.round_limit == 21 and p.gold == 0
    resolve_rewind_choice(p, keep=False, config=cfg, rng=rng)
    assert p.round_limit == 21 and p.gold == 0
    assert p.kings_triggers_this_round == 0

    _env, p2 = _fresh_player(["kings_portrait"], config=cfg)
    p2.hand = [Card("J", Suit.SPADES), Card("Q", Suit.SPADES)]
    p2.round_limit = 21
    p2.gold = 0
    p2.kings_triggers_this_round = 0
    process_drawn_card(p2, rewind_k, cfg, rng)
    resolve_rewind_choice(p2, keep=True, config=cfg, rng=rng)
    assert p2.round_limit == 24
    assert p2.gold == 1
    assert p2.kings_triggers_this_round == 1
    assert len(p2.hand) == 3

    # goliath only triggers when kept, and only once.
    _env, p = _fresh_player(["goliath"], config=cfg)
    p.round_limit = 21
    rewind_10 = Card("10", Suit.CLUBS, enchantment="rewind")
    process_drawn_card(p, rewind_10, cfg, rng)
    assert p.round_score_bonus == 0 and p.round_extra_points == 0
    resolve_rewind_choice(p, keep=False, config=cfg, rng=rng)
    assert p.round_score_bonus == 0 and p.round_extra_points == 0
    assert len(p.hand) == 0

    _env, p2 = _fresh_player(["goliath"], config=cfg)
    p2.round_limit = 21
    process_drawn_card(p2, rewind_10, cfg, rng)
    resolve_rewind_choice(p2, keep=True, config=cfg, rng=rng)
    assert p2.round_score_bonus == 10
    assert p2.round_extra_points == 0
    assert not p2.is_busted

    # Ablation switch: discard must keep no on_draw limit/gold gain.
    cfg_off = SimRulesConfig(rewind_keeps_on_draw_effects=False)
    _env, p = _fresh_player(
        ["siege_city", "crimson_form", "dark_humor", "grow_strong"], config=cfg_off
    )
    p.blessing_params = {"grow_strong_suit": "hearts"}
    p.round_limit = 21
    p.gold = 0
    res = process_drawn_card(p, Card("10", Suit.HEARTS, enchantment="rewind"), cfg_off, rng)
    assert res == {"pending": "TABLE_REWIND"}
    assert p.pending_choice.meta["on_draw_applied"] is False
    assert p.round_limit == 21 and p.gold == 0
    resolve_rewind_choice(p, keep=False, config=cfg_off, rng=rng)
    assert p.round_limit == 21 and p.gold == 0
    assert len(p.hand) == 0


def test_solver_rewind_discard_values_on_draw_limit_gain():
    gs = GameState(
        point_limit=21,
        current_score_ocr=15,
        hand=[Card("10", Suit.HEARTS), Card("5", Suit.CLUBS)],
        remaining_deck=[Card("10", Suit.SPADES) for _ in range(5)],
        next_card_enchantment="rewind",
        blessing_ids=["siege_city"],
    )
    res = solve_turn(gs)
    assert res.stand_final_score == 15
    assert res.draw_expected_score > float(res.stand_final_score)
    assert res.next_draw_breakdown
    assert all(detail.new_limit == 25 for detail in res.next_draw_breakdown)

    # Saved-by-rewind breakdown must use limit + disc_lim_gain only
    # (no kings_portrait +3 bonus on discard).
    gs_kings = GameState(
        point_limit=21,
        current_score_ocr=20,
        hand=[Card("J", Suit.SPADES), Card("Q", Suit.CLUBS)],
        remaining_deck=[Card("K", Suit.SPADES) for _ in range(3)],
        next_card_enchantment="rewind",
        blessing_ids=["kings_portrait"],
    )
    res_kings = solve_turn(gs_kings)
    assert res_kings.next_draw_breakdown
    assert all(detail.new_limit == 21 for detail in res_kings.next_draw_breakdown)
    assert all(detail.new_score == 20 for detail in res_kings.next_draw_breakdown)
    assert all(detail.busted is False for detail in res_kings.next_draw_breakdown)


def test_shop_r1_all_blessings_and_r2_plus_five_slots_with_extra_only_when_full():
    cfg = SimRulesConfig()
    db = _load_db()
    shop = ShopEngine(cfg, db)
    env = WitchcraftBrawlEnv(cfg, db)
    p = env.reset(123).players[0]
    p.blessing_ids = []
    p.shop_locked = [False, False, False]

    # round_num=None 保持旧 3 槽兼容模式（test_sim_m1.py 直接调用）。
    compat = shop.generate_shop(p, random.Random(0), preserve_locked=False)
    assert len(compat) == 3 and all(it is not None for it in compat)

    # R1：固定 3 槽纯常规祝福（无牌包/变化卡/额外祝福）。
    for seed in range(30):
        r1 = shop.generate_shop(p, random.Random(seed), preserve_locked=False, round_num=1)
        assert len(r1) == 3 and all(it is not None for it in r1)
        for it in r1:
            matched = db.match_name(it.title)
            assert matched is not None
            assert matched.get("occupies_slot", True) is True
            assert it.discount_pct in (0, 50)
            assert it.price == (3 if it.discount_pct == 50 else 6)

    # R2+ 未满 4 槽：固定 5 槽 = 3 常规祝福 + 1 牌包 + 1 变化卡，绝不出额外祝福。
    for rnum in (2, 3, 8):
        for seed in range(30):
            r2 = shop.generate_shop(
                p, random.Random(seed), preserve_locked=False, round_num=rnum
            )
            assert len(r2) == 5 and all(it is not None for it in r2)
            for idx in (0, 1, 2):
                matched = db.match_name(r2[idx].title)  # type: ignore[union-attr]
                assert matched is not None
                assert matched.get("occupies_slot", True) is True
                assert r2[idx].discount_pct in (0, 50)  # type: ignore[union-attr]
            pack_item = r2[3]
            assert pack_item is not None
            assert "牌包" in pack_item.title
            assert db.match_name(pack_item.title) is None
            assert pack_item.price == 1 and pack_item.discount_pct == 0
            change_item = r2[4]
            assert change_item is not None
            assert change_item.title in cfg.change_card_types
            assert change_item.price == 2 and change_item.discount_pct == 0

    # R2+ 已满 4/4：仍为 5 槽，不再刷常规祝福；额外祝福 100% 仅此时出现。
    p.blessing_ids = ["cluster_flush", "kings_portrait", "siege_city", "all_souls"]
    seen_full_kinds = set()
    for seed in range(80):
        full = shop.generate_shop(p, random.Random(seed), preserve_locked=False, round_num=2)
        assert len(full) == 5 and all(it is not None for it in full)
        for it in full:
            matched = db.match_name(it.title)
            if matched is not None:
                assert matched.get("occupies_slot", True) is False
                # M2-D 真实规则：额外祝福 25% 概率 -40% 折扣（原价 10 / 折后 6）。
                assert (it.price, it.discount_pct) in ((10, 0), (6, 40))
                seen_full_kinds.add("extra")
            elif "变化" in it.title:
                assert it.price == 2 and it.discount_pct == 0
                seen_full_kinds.add("change")
            else:
                assert "牌包" in it.title
                assert it.price == 1 and it.discount_pct == 0
                seen_full_kinds.add("pack")
    assert seen_full_kinds == {"extra", "change", "pack"}

    # 锁槽 3→5 自动补齐并原位保留。
    p.blessing_ids = []
    p.shop_locked = [False, False, False]
    r1_shelf = shop.generate_shop(p, random.Random(7), preserve_locked=False, round_num=1)
    p.shop_items = r1_shelf
    p.shop_locked = [True, False, False]
    locked_title = r1_shelf[0].title  # type: ignore[union-attr]
    r2_shelf = shop.generate_shop(p, random.Random(8), preserve_locked=True, round_num=2)
    assert len(r2_shelf) == 5
    assert len(p.shop_locked) == 5 and p.shop_locked[0] is True
    assert r2_shelf[0] is not None and r2_shelf[0].title == locked_title
    assert r2_shelf[0].is_locked is True

    # Integrated R1 shop generation through env.
    env_r1 = WitchcraftBrawlEnv(cfg, db)
    st_r1 = env_r1.reset(555)
    for pl in st_r1.players:
        pl.decision_done = True
    env_r1._settle_round()
    assert st_r1.phase == "SHOP" and st_r1.round_num == 1
    for pl in st_r1.players:
        assert len(pl.shop_items) == 3
        assert all(
            it is not None and db.match_name(it.title) is not None
            for it in pl.shop_items
        )


def test_turn_sync_mode_hidden_intra_turn_and_simultaneous_reveal():
    cfg = SimRulesConfig(table_turn_mode="turn_sync")
    db = _load_db()
    env = WitchcraftBrawlEnv(cfg, db)
    st = env.reset(201)
    start_snapshot = {k: dict(v) for k, v in st.turn_visible_snapshot.items()}
    p0_hand_before = len(st.players[0].hand)
    p0_score_before = st.players[0].current_raw_score()

    assert env.current_actor() == 0
    st, _, _, _ = env.step(0, Action(ActionType.DRAW))
    assert len(st.players[0].hand) == p0_hand_before
    assert st.players[0].current_raw_score() == p0_score_before
    assert env.current_actor() == 1
    obs1 = env.observe(1, mode="public")
    view0 = next(o for o in obs1.opponents if o.seat == 0)
    assert view0.visible_score == start_snapshot[0]["visible_score"]
    assert view0.hand_count == start_snapshot[0]["hand_count"]
    assert view0.decision_done is False
    assert view0.is_busted is False
    _assert_m2_invariants(env)

    for seat in (1, 2, 3):
        assert env.current_actor() == seat
        st, _, _, _ = env.step(seat, Action(ActionType.DRAW))
        _assert_m2_invariants(env)

    # After all decisions, unified reveal has applied one new card to each seat.
    assert all(len(p.hand) == 2 for p in st.players)
    assert st.turn_num == 2
    assert env.current_actor() == 0
    assert st.turn_visible_snapshot[0]["hand_count"] == 2
    assert st.turn_visible_snapshot[0]["visible_score"] == st.players[0].current_raw_score()

    # Snapshot also hides a submitted STAND until reveal completes.
    env_stand = WitchcraftBrawlEnv(cfg, db)
    st_stand = env_stand.reset(203)
    st_stand, _, _, _ = env_stand.step(0, Action(ActionType.STAND))
    assert st_stand.players[0].decision_done is True
    obs_stand = env_stand.observe(1, mode="public")
    view_stand0 = next(o for o in obs_stand.opponents if o.seat == 0)
    assert view_stand0.decision_done is False

    # TABLE_ENLIST sub-choice in unified reveal.
    env_en = WitchcraftBrawlEnv(cfg, db)
    st_en = env_en.reset(301)
    p0_en = st_en.players[0]
    p0_en.blessing_ids = ["enlist_check"]
    extra_cards = [Card(r, Suit.SPADES) for r in ("2", "3", "4", "5", "6")]
    p0_en.deck_cards = list(p0_en.deck_cards) + extra_cards
    p0_en.remaining_deck = list(p0_en.remaining_deck) + extra_cards
    st_en, _, _, _ = env_en.step(0, Action(ActionType.DRAW))
    for seat in (1, 2, 3):
        st_en, _, _, _ = env_en.step(seat, Action(ActionType.STAND))
    assert p0_en.pending_choice is not None
    assert p0_en.pending_choice.kind == "TABLE_ENLIST"
    assert env_en.current_actor() == 0
    enlist_legal = env_en.legal_actions(0)
    assert len(enlist_legal) == 3
    assert all(a.kind == ActionType.ENLIST_PICK for a in enlist_legal)
    st_en, _, _, _ = env_en.step(0, enlist_legal[0])
    assert p0_en.pending_choice is None
    assert len(p0_en.hand) == 2
    assert st_en.turn_num == 2
    _assert_m2_invariants(env_en)

    # TABLE_REWIND sub-choice in unified reveal.
    env_rw = WitchcraftBrawlEnv(cfg, db)
    st_rw = env_rw.reset(302)
    p0_rw = st_rw.players[0]
    p0_rw.blessing_ids = ["siege_city"]
    p0_rw.round_limit = 21
    p0_rw.gold = 0
    p0_rw.remaining_deck[0] = Card("10", Suit.SPADES, enchantment="rewind")
    st_rw, _, _, _ = env_rw.step(0, Action(ActionType.DRAW))
    for seat in (1, 2, 3):
        st_rw, _, _, _ = env_rw.step(seat, Action(ActionType.STAND))
    assert p0_rw.pending_choice is not None
    assert p0_rw.pending_choice.kind == "TABLE_REWIND"
    assert p0_rw.round_limit == 25
    assert env_rw.current_actor() == 0
    rewind_legal = env_rw.legal_actions(0)
    assert [a.kind for a in rewind_legal] == [
        ActionType.REWIND_KEEP,
        ActionType.REWIND_DISCARD,
    ]
    st_rw, _, _, _ = env_rw.step(0, Action(ActionType.REWIND_DISCARD))
    assert p0_rw.pending_choice is None
    assert p0_rw.round_limit == 25
    assert len(p0_rw.hand) == 1
    assert st_rw.turn_num == 2
    _assert_m2_invariants(env_rw)

    # Full matches with invariants + deterministic replay in turn_sync mode.
    match_env = WitchcraftBrawlEnv(cfg, db)
    for seed in (7101, 7102):
        run_match(
            match_env,
            [RandomBot() for _ in range(4)],
            seed=seed,
            invariant_checker=_assert_m2_invariants,
        )
    for seed in (7201, 7202):
        run_match(
            match_env,
            [HeuristicBot(db, match_env) for _ in range(4)],
            seed=seed,
            invariant_checker=_assert_m2_invariants,
        )

    def _record(seed: int, bot_kind: str):
        local_env = WitchcraftBrawlEnv(cfg, db)
        state = local_env.reset(seed)
        action_rng = random.Random(seed ^ 0x5F3759DF)
        if bot_kind == "random":
            policies: List[Any] = [RandomBot() for _ in range(4)]
        else:
            policies = [HeuristicBot(db, local_env) for _ in range(4)]
        trace = []
        while not state.done:
            seat = local_env.current_actor()
            assert seat is not None
            legal = local_env.legal_actions(seat)
            obs = local_env.observe(seat, mode="public")
            act = policies[seat].select_action(obs, legal, action_rng)
            state, _, _, _ = local_env.step(seat, act)
            _assert_m2_invariants(local_env)
            trace.append(
                (
                    seat,
                    act.kind.value,
                    act.arg,
                    state.round_num,
                    state.turn_num,
                    tuple(
                        (
                            p.seat,
                            p.hp_carrot,
                            p.gold,
                            len(p.hand),
                            p.current_raw_score(),
                            p.decision_done,
                            p.is_busted,
                        )
                        for p in state.players
                    ),
                )
            )
        return trace, list(state.winner_seats)

    for seed, bot_kind in ((8101, "random"), (8102, "heuristic")):
        first = _record(seed, bot_kind)
        second = _record(seed, bot_kind)
        assert first == second


def test_shared_starter_deck_52_disjoint_and_start_player_rotation():
    cfg = SimRulesConfig()
    db = _load_db()
    env = WitchcraftBrawlEnv(cfg, db)
    st = env.reset(910)

    standard_52 = {(r, s) for s in STANDARD_SUITS for r in ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")}
    shared_cards = [(c.rank, c.suit) for p in st.players for c in p.deck_cards]
    assert len(shared_cards) == 40
    assert len(set(shared_cards)) == 40
    assert set(shared_cards).issubset(standard_52)

    cfg_off = SimRulesConfig(shared_starter_deck_52=False)
    env_off = WitchcraftBrawlEnv(cfg_off, db)
    st_off = env_off.reset(910)
    independent_cards = [(c.rank, c.suit) for p in st_off.players for c in p.deck_cards]
    assert len(independent_cards) == 40
    assert set(independent_cards).issubset(standard_52)
    assert len(set(independent_cards)) < 40

    assert st.start_player_seat == 0
    for expected_start in (1, 2):
        for p in st.players:
            p.decision_done = True
        env._settle_round()
        assert st.phase == "SHOP"
        assert st.start_player_seat == expected_start
        while st.phase == "SHOP":
            actor = env.current_actor()
            assert actor is not None
            st, _, done, _ = env.step(actor, Action(ActionType.FINISH_SHOP))
            assert not done
        assert st.round_num == expected_start + 1
        assert st.start_player_seat == expected_start


def test_m2b_calibrator_discount_and_shelf_alignment():
    log_dir = ROOT / "data" / "match_logs"
    if not log_dir.exists():
        pytest.skip("data/match_logs not present")
    db = _load_db()
    real = extract_real_metrics(log_dir, db=db)
    sim = collect_sim_metrics(
        config=SimRulesConfig(), db=db, n_matches=12, seed=42, bot="random"
    )
    report = compare_metrics(real, sim)
    # 实机日志历史样本为 3 槽采集；模拟器已对齐 R2+ 5 槽后放宽对齐阈值，
    # 但仍要求 5 槽折扣/货架结构指标完整产出且偏差受控。
    assert set(report.slot_discount_deltas.keys()) == {0, 1, 2, 3, 4}
    assert abs(report.overall_discount_rate_delta) < 0.15
    assert report.pre_full_l1_error < 0.40
    # M2-D 首买半价真实规则落地后随机 Bot 更快买满 4 槽，满槽后样本中变化卡占比上升；
    # 保留实机对比可视化的同时把满槽 L1 阈值平滑放宽到 0.35（实测 0.30 左右）。
    assert report.post_full_l1_error < 0.35
    text = format_calibration_report(report)
    assert "常规祝福条件折扣率" in text
    assert "槽位0/1/2/3/4" in text


def test_enchantment_real_consumable_and_all_souls_no_overwrite():
    cfg = SimRulesConfig()
    assert cfg.enchantment_persistence == "real"
    assert cfg.is_enchantment_consumed("gold") is True
    assert cfg.is_enchantment_consumed("kingdom") is True
    assert cfg.is_enchantment_consumed("wild") is False
    assert cfg.is_enchantment_consumed("rewind") is False
    assert SimRulesConfig(enchantment_persistence="permanent").is_enchantment_consumed("gold") is False
    assert SimRulesConfig(enchantment_persistence="single_use").is_enchantment_consumed("wild") is True

    rng = random.Random(20261223)
    env, p = _fresh_player(["all_souls"], config=cfg)
    p.hand = [
        Card("3", Suit.SPADES, enchantment="wild"),
        Card("4", Suit.HEARTS, enchantment="rewind"),
    ]
    p.round_limit = 21
    p.gold = 0

    process_drawn_card(p, Card("5", Suit.CLUBS, enchantment="gold"), cfg, rng)
    assert p.gold == 5
    assert p.hand[-1].enchantment is None  # 黄金触发后立即消耗为普通牌

    process_drawn_card(p, Card("6", Suit.DIAMONDS, enchantment="kingdom"), cfg, rng)
    assert p.round_limit == 24  # 王国上限 +3
    assert p.hand[-1].enchantment is None  # 王国触发后立即消耗为普通牌

    # 众魂仅给无附术手牌贴附术：刚消耗的黄金/王国牌可被重新贴，已有 wild/rewind 绝不覆盖。
    settle_player_post_effects(p, cfg, rng, DEFAULT_REGISTRY)
    assert p.hand[0].enchantment == "wild"
    assert p.hand[1].enchantment == "rewind"
    assert p.hand[2].enchantment is not None
    assert p.hand[3].enchantment is not None

    # 多彩/回溯在实机默认规则下永久保留（多次结算后不消失）。
    env2, p2 = _fresh_player([], config=cfg)
    process_drawn_card(p2, Card("5", Suit.CLUBS, enchantment="wild"), cfg, rng)
    assert p2.hand[-1].enchantment == "wild"
    resolve_rewind_choice(p2, keep=True, config=cfg, rng=rng) if p2.pending_choice else None
    process_drawn_card(p2, Card("6", Suit.HEARTS, enchantment="rewind"), cfg, rng)
    assert p2.pending_choice is not None and p2.pending_choice.kind == "TABLE_REWIND"
    resolve_rewind_choice(p2, keep=True, config=cfg, rng=rng)
    assert p2.hand[-1].enchantment == "rewind"
    settle_player_post_effects(p2, cfg, rng, DEFAULT_REGISTRY)
    assert any(c.enchantment == "wild" for c in p2.hand)
    assert any(c.enchantment == "rewind" for c in p2.hand)


def test_change_cards_two_stage_7_cards_and_4_effects_with_skip():
    cfg = SimRulesConfig()
    db = _load_db()
    shop = ShopEngine(cfg, db)
    ranks = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J")

    def _make_deck() -> List[Card]:
        return [Card(r, Suit.HEARTS) for r in ranks]

    def _begin(title: str):
        env = WitchcraftBrawlEnv(cfg, db)
        st = env.reset(321)
        p = st.players[0]
        st.phase = "SHOP"
        st.round_num = 2
        st.active_seat = 0
        p.shop_done = False
        p.shop_actions_taken = 0
        p.shop_locked = [False, False, False]
        p.shop_items = [ShopItem(0, title, "变化测试", price=2)]
        p.gold = 10
        p.blessing_ids = []
        p.hand = []
        p.discarded = []
        p.deck_cards = _make_deck()
        p.remaining_deck = list(p.deck_cards)
        legal = env.legal_actions(0)
        assert Action(ActionType.BUY_SLOT, 0) in legal
        env.step(0, Action(ActionType.BUY_SLOT, 0))
        assert p.pending_choice is not None
        assert p.pending_choice.kind == "SHOP_TARGET"
        idxs = list(p.pending_choice.meta["deck_indices"])
        assert len(idxs) == 7
        assert idxs == sorted(idxs) and len(set(idxs)) == 7
        assert p.pending_choice.cards == [p.deck_cards[i] for i in idxs]
        target_legal = env.legal_actions(0)
        assert target_legal == [
            Action(ActionType.SELECT_CARD, i) for i in idxs
        ] + [Action(ActionType.SELECT_CARD_SKIP)]
        return env, p, idxs, target_legal

    # 花色变化：阶段 A 7 选 1 -> 阶段 B 固定 4 花色效果。
    env, p, idxs, target_legal = _begin("花色变化")
    target_idx = next(i for i in idxs if p.deck_cards[i].suit != Suit.SPADES)
    old_card = p.deck_cards[target_idx]
    env.step(0, Action(ActionType.SELECT_CARD, target_idx))
    assert p.pending_choice.kind == "SHOP_CHANGE_EFFECT"
    effects = list(p.pending_choice.meta["effects"])
    assert [e[2] for e in effects] == ["变♠黑桃", "变♥红桃", "变♦方块", "变♣梅花"]
    assert env.legal_actions(0) == [
        Action(ActionType.CHANGE_EFFECT_PICK, i) for i in range(4)
    ] + [Action(ActionType.CHANGE_EFFECT_SKIP)]
    env.step(0, Action(ActionType.CHANGE_EFFECT_PICK, 0))
    assert p.pending_choice is None
    assert len(p.deck_cards) == 10
    assert any(
        c.rank == old_card.rank
        and c.suit == Suit.SPADES
        and c.enchantment == old_card.enchantment
        for c in p.deck_cards
    )

    # 附术变化：阶段 A 7 选 1 -> 阶段 B 固定 4 附术效果。
    env, p, idxs, _ = _begin("附术变化")
    target_idx = idxs[0]
    old_card = p.deck_cards[target_idx]
    env.step(0, Action(ActionType.SELECT_CARD, target_idx))
    effects = list(p.pending_choice.meta["effects"])
    assert [e[2] for e in effects] == ["附术·黄金", "附术·王国", "附术·多彩", "附术·回溯"]
    env.step(0, Action(ActionType.CHANGE_EFFECT_PICK, 2))
    assert p.pending_choice is None
    assert any(
        c.rank == old_card.rank and c.suit == old_card.suit and c.enchantment == "wild"
        for c in p.deck_cards
    )

    # 随机变化：完整 11 项池无放回抽 4 项；每局阶段 A 仍是 7 选 1。
    expected_pool = {
        "点数变为 7",
        "点数变为 A",
        "花色变为 ♠黑桃",
        "花色变为 ♥红桃",
        "花色变为 ♦方块",
        "花色变为 ♣梅花",
        "赋予 黄金附术",
        "赋予 王国附术",
        "赋予 多彩附术",
        "赋予 回溯附术",
        "删除该卡牌",
    }
    seen_labels = set()
    for seed in range(160):
        effs = shop.generate_change_effects("随机变化", random.Random(seed), deck_size=5)
        assert len(effs) == 4
        assert len(set(effs)) == 4
        seen_labels.update(e[2] for e in effs)
    assert seen_labels == expected_pool

    env, p, idxs, _ = _begin("随机变化")
    target_idx = idxs[0]
    old_card = p.deck_cards[target_idx]
    env.step(0, Action(ActionType.SELECT_CARD, target_idx))
    effects = list(p.pending_choice.meta["effects"])
    assert len(effects) == 4 and len(set(effects)) == 4
    assert all(e[2] in expected_pool for e in effects)
    chosen = effects[0]
    env.step(0, Action(ActionType.CHANGE_EFFECT_PICK, 0))
    assert p.pending_choice is None
    kind, value, _label = chosen
    if kind == "delete":
        assert len(p.deck_cards) == 9
    elif kind == "rank":
        assert any(
            c.rank == value and c.suit == old_card.suit and c.enchantment == old_card.enchantment
            for c in p.deck_cards
        )
    elif kind == "suit":
        assert any(
            c.rank == old_card.rank and c.suit.value == value and c.enchantment == old_card.enchantment
            for c in p.deck_cards
        )
    else:
        assert any(
            c.rank == old_card.rank and c.suit == old_card.suit and c.enchantment == value
            for c in p.deck_cards
        )
    assert p.remaining_deck == p.deck_cards

    # 仅剩 1 张牌时随机变化候选池必须排除「删除该卡牌」。
    for seed in range(40):
        effs = shop.generate_change_effects("随机变化", random.Random(seed), deck_size=1)
        assert len(effs) == 4
        assert all(e[0] != "delete" for e in effs)

    # 两阶段放弃：SELECT_CARD_SKIP 与 CHANGE_EFFECT_SKIP 均不改牌库。
    env, p, idxs, _ = _begin("花色变化")
    deck_before = list(p.deck_cards)
    env.step(0, Action(ActionType.SELECT_CARD_SKIP))
    assert p.pending_choice is None
    assert p.deck_cards == deck_before

    env, p, idxs, _ = _begin("附术变化")
    target_idx = idxs[0]
    env.step(0, Action(ActionType.SELECT_CARD, target_idx))
    deck_before = list(p.deck_cards)
    env.step(0, Action(ActionType.CHANGE_EFFECT_SKIP))
    assert p.pending_choice is None
    assert p.deck_cards == deck_before


def test_solver_deck_top_skin_conditional_filtering():
    # ① 牌堆顶皮肤=王国，且牌库中唯一王国牌为 ♠K(kingdom) -> 第一抽 100% 锁定。
    gs_kingdom = GameState(
        point_limit=21,
        current_score_ocr=10,
        hand=[Card("10", Suit.HEARTS)],
        remaining_deck=[
            Card("K", Suit.SPADES, enchantment="kingdom"),
            Card("2", Suit.DIAMONDS),
            Card("3", Suit.CLUBS),
        ],
        next_card_enchantment="kingdom",
    )
    res_k = solve_turn(gs_kingdom)
    assert len(res_k.next_draw_breakdown) == 1
    detail = res_k.next_draw_breakdown[0]
    assert detail.count == 1
    assert detail.prob == pytest.approx(1.0)
    assert detail.card_label == "♠K(kingdom)"
    assert any("100%" in h and "锁定" in h for h in res_k.active_blessing_hooks)

    # ② 牌堆顶=普通蓝背：100% 排除王国/黄金附术牌，仅在普通牌中算爆牌率与 EV。
    gs_plain = GameState(
        point_limit=21,
        current_score_ocr=18,
        hand=[Card("10", Suit.SPADES), Card("8", Suit.HEARTS)],
        remaining_deck=[
            Card("K", Suit.SPADES, enchantment="kingdom"),
            Card("7", Suit.HEARTS, enchantment="gold"),
            Card("2", Suit.CLUBS),
        ],
        next_card_enchantment="none",
    )
    res_p = solve_turn(gs_plain)
    assert len(res_p.next_draw_breakdown) == 1
    p_detail = res_p.next_draw_breakdown[0]
    assert p_detail.card_label == "♣2"
    assert p_detail.count == 1
    assert p_detail.prob == pytest.approx(1.0)
    assert p_detail.busted is False
    assert res_p.immediate_bust_prob == pytest.approx(0.0)
    assert sum(d.prob for d in res_p.next_draw_breakdown) == pytest.approx(1.0)
    assert any("普通蓝背" in h and "已排除2张附术牌" in h for h in res_p.active_blessing_hooks)

    # ③ 牌库尚未标出匹配附术牌时平滑回退，不报错且概率分布仍归一。
    gs_fallback = GameState(
        point_limit=21,
        current_score_ocr=10,
        hand=[Card("10", Suit.HEARTS)],
        remaining_deck=[Card("5", Suit.CLUBS), Card("6", Suit.DIAMONDS)],
        next_card_enchantment="rewind",
    )
    res_fb = solve_turn(gs_fallback)
    assert res_fb.next_draw_breakdown
    assert sum(d.prob for d in res_fb.next_draw_breakdown) == pytest.approx(1.0)


def test_regular_blessing_first_buy_half_price_and_lock_reset_next_round():
    """M2-D 修复1：每轮首买常规祝福 -50%（¥3），买 1 个后其余立即涨回 ¥6，跨轮锁定重置回 ¥3。"""
    cfg = SimRulesConfig()
    db = _load_db()
    env = WitchcraftBrawlEnv(cfg, db)
    st = env.reset(4242)
    for pl in st.players:
        pl.decision_done = True
    env._settle_round()
    assert st.phase == "SHOP" and st.round_num == 1
    p = st.players[0]
    assert p.bought_regular_blessing_this_round is False
    assert len(p.shop_items) == 3
    for it in p.shop_items:
        assert it is not None
        matched = db.match_name(it.title)
        assert matched is not None and matched.get("occupies_slot", True) is True
        assert it.price == 3 and it.discount_pct == 50

    p.gold = 99
    suit_choice_ids = {"morph_suit", "converge_suit", "grow_strong"}

    def _item_id(item: ShopItem) -> str:
        m = db.match_name(item.title) or db.match_by_description(
            f"{item.title} {item.description}"
        )
        return str(m["id"]) if m is not None else ""

    buy_idx = next(
        i
        for i, it in enumerate(p.shop_items)
        if it is not None and _item_id(it) not in suit_choice_ids
    )
    lock_idx = next(i for i in range(3) if i != buy_idx)

    # 先锁定一个常规祝福：本轮首买后它同样涨回 ¥6（但下轮会重置回 ¥3）。
    env.step(0, Action(ActionType.TOGGLE_LOCK, lock_idx))
    assert p.shop_locked[lock_idx] is True
    locked_title = p.shop_items[lock_idx].title
    assert p.shop_items[lock_idx].price == 3

    env.step(0, Action(ActionType.BUY_SLOT, buy_idx))
    assert p.bought_regular_blessing_this_round is True
    assert p.pending_choice is None
    for i, it in enumerate(p.shop_items):
        if i == buy_idx:
            assert it is None
            continue
        assert it is not None
        assert it.price == 6 and it.discount_pct == 0
        if i == lock_idx:
            assert it.is_locked is True and it.title == locked_title

    # 本轮继续 REFRESH：新刷出的常规祝福同为 ¥6 (0%)，锁定槽保留 ¥6。
    env.step(0, Action(ActionType.REFRESH))
    assert p.shop_items[lock_idx] is not None
    assert p.shop_items[lock_idx].is_locked is True
    assert p.shop_items[lock_idx].title == locked_title
    assert p.shop_items[lock_idx].price == 6
    for i, it in enumerate(p.shop_items):
        if it is None:
            continue
        assert it.price == 6 and it.discount_pct == 0
    obs_r1 = env.observe(0)
    assert obs_r1.bought_regular_blessing_this_round is True

    # 锁定该 ¥6 常规祝福并结束本轮商店。
    if not p.shop_locked[lock_idx]:
        env.step(0, Action(ActionType.TOGGLE_LOCK, lock_idx))
    guard = 0
    while st.phase == "SHOP" and guard < 20:
        guard += 1
        actor = env.current_actor()
        assert actor is not None
        env.step(actor, Action(ActionType.FINISH_SHOP))
    assert st.phase == "TABLE" and st.round_num == 2

    # 走完 R2 牌桌（全部停牌）进入 R2 商店。
    guard = 0
    while st.phase == "TABLE" and not st.done and guard < 300:
        guard += 1
        actor = env.current_actor()
        assert actor is not None
        pl = st.players[actor]
        if pl.pending_choice is not None:
            if pl.pending_choice.kind == "TABLE_REWIND":
                env.step(actor, Action(ActionType.REWIND_DISCARD))
            elif pl.pending_choice.kind == "TABLE_ENLIST":
                env.step(actor, Action(ActionType.ENLIST_PICK, 0))
            else:
                raise AssertionError(f"unexpected pending {pl.pending_choice.kind}")
        else:
            env.step(actor, Action(ActionType.STAND))
    assert st.phase == "SHOP" and st.round_num == 2
    p = st.players[0]
    assert p.bought_regular_blessing_this_round is False
    assert env.observe(0).bought_regular_blessing_this_round is False
    locked_r2 = p.shop_items[lock_idx]
    assert locked_r2 is not None
    assert locked_r2.is_locked is True and locked_r2.title == locked_title
    assert locked_r2.price == 3 and locked_r2.discount_pct == 50
    # 其余新生成的常规祝福在进店后同样全部为 ¥3 (-50%)。
    for it in p.shop_items:
        if it is None:
            continue
        matched = db.match_name(it.title)
        if matched is not None and matched.get("occupies_slot", True):
            assert it.price == 3 and it.discount_pct == 50


def test_extra_blessing_lock_preserves_original_or_discounted_price():
    """M2-D 修复1：额外祝福 25% 概率 -40% 折扣（10/6），锁定后跨刷新跨轮严格保留自身价格。"""
    cfg = SimRulesConfig()
    assert cfg.extra_blessing_discount_rate == pytest.approx(0.25)
    assert cfg.extra_blessing_discount_price == 6
    db = _load_db()
    shop = ShopEngine(cfg, db)
    env = WitchcraftBrawlEnv(cfg, db)
    p = env.reset(321).players[0]
    p.blessing_ids = ["cluster_flush", "kings_portrait", "siege_city", "all_souls"]
    assert shop.count_regular_slots(p) == 4

    found_plain = None
    found_discount = None
    for seed in range(300):
        shelf = shop.generate_shop(p, random.Random(seed), preserve_locked=False, round_num=2)
        assert len(shelf) == 5
        for idx, it in enumerate(shelf):
            assert it is not None
            matched = db.match_name(it.title)
            if matched is not None:
                assert matched.get("occupies_slot", True) is False
                if it.price == 10 and it.discount_pct == 0 and found_plain is None:
                    found_plain = (seed, idx)
                if it.price == 6 and it.discount_pct == 40 and found_discount is None:
                    found_discount = (seed, idx)
                assert (it.price, it.discount_pct) in ((10, 0), (6, 40))
        if found_plain is not None and found_discount is not None:
            break
    assert found_plain is not None, "应能刷出原价 10 金额外祝福"
    assert found_discount is not None, "应能刷出 -40% 折扣 6 金额外祝福"

    for found, expected_price, expected_disc, label in (
        (found_plain, 10, 0, "原价"),
        (found_discount, 6, 40, "折后"),
    ):
        seed, idx = found
        shelf = shop.generate_shop(p, random.Random(seed), preserve_locked=False, round_num=2)
        p.shop_items = shelf
        p.shop_locked = [False] * len(shelf)
        p.shop_locked[idx] = True
        locked = p.shop_items[idx]
        assert locked is not None
        locked_title = locked.title
        assert locked.price == expected_price and locked.discount_pct == expected_disc

        # 常规祝福首买状态切换绝不能改写锁定额外祝福价格。
        p.bought_regular_blessing_this_round = True
        shop.sync_regular_blessing_prices(p)
        assert p.shop_items[idx].price == expected_price
        assert p.shop_items[idx].discount_pct == expected_disc

        # 跨刷新（同轮）锁定保留。
        nxt = shop.generate_shop(p, random.Random(seed + 100), preserve_locked=True, round_num=3)
        kept = nxt[idx]
        assert kept is not None and kept.is_locked is True and kept.title == locked_title
        assert kept.price == expected_price and kept.discount_pct == expected_disc, label

        # 跨轮（进入下轮商店重置常规首买）额外祝福仍保持锁定时自身价格/折扣。
        p.shop_items = nxt
        p.bought_regular_blessing_this_round = False
        shop.sync_regular_blessing_prices(p)
        nxt2 = shop.generate_shop(
            p, random.Random(seed + 200), preserve_locked=True, round_num=4
        )
        kept2 = nxt2[idx]
        assert kept2 is not None and kept2.is_locked is True and kept2.title == locked_title
        assert kept2.price == expected_price and kept2.discount_pct == expected_disc, label


def test_suit_choice_blessings_morph_converge_grow_strong_interactive():
    """M2-D 修复2：变形/汇聚/壮大购入后进入 SHOP_CHOOSE_SUIT，玩家主动选色精确写入并立即生效。"""
    cfg = SimRulesConfig()
    db = _load_db()
    cases = (
        ("morph_suit", "morph_suit"),
        ("converge_suit", "converge_suit"),
        ("grow_strong", "grow_strong_suit"),
    )
    for seed, (bid, param_key) in enumerate(cases, start=7001):
        env = WitchcraftBrawlEnv(cfg, db)
        st = env.reset(seed)
        for pl in st.players:
            pl.decision_done = True
        env._settle_round()
        assert st.phase == "SHOP" and env.state.active_seat == 0
        p = st.players[0]
        p.gold = 10
        # 刻意让 ♠黑桃 占绝对多数，验证玩家仍可指定 ♥红桃（不是随机/不是最大花色决定）。
        p.deck_cards = [
            Card("2", Suit.SPADES),
            Card("3", Suit.SPADES),
            Card("4", Suit.SPADES),
            Card("5", Suit.SPADES),
            Card("6", Suit.SPADES),
            Card("7", Suit.SPADES),
            Card("8", Suit.SPADES),
            Card("9", Suit.HEARTS),
            Card("10", Suit.DIAMONDS),
            Card("J", Suit.CLUBS),
        ]
        p.remaining_deck = list(p.deck_cards)
        binfo = db.by_id[bid]
        p.shop_items = [
            ShopItem(0, binfo["name"], binfo.get("description", ""), price=3, discount_pct=50),
            ShopItem(1, "大牌牌包", "测试", price=1, discount_pct=0),
            ShopItem(2, "花色变化", "测试", price=2, discount_pct=0),
        ]
        p.shop_locked = [False, False, False]
        p.shop_actions_taken = 0
        p.shop_done = False
        p.pending_choice = None
        base_before = p.base_point_limit
        deck_before = list(p.deck_cards)

        assert Action(ActionType.BUY_SLOT, 0) in env.legal_actions(0)
        env.step(0, Action(ActionType.BUY_SLOT, 0))
        assert bid in p.blessing_ids
        assert p.pending_choice is not None
        assert p.pending_choice.kind == "SHOP_CHOOSE_SUIT"
        assert p.pending_choice.meta["blessing_id"] == bid
        assert param_key not in p.blessing_params, "购入后不得自动随机选色"
        assert env.legal_actions(0) == [
            Action(ActionType.CHOOSE_SUIT, i) for i in range(4)
        ]

        _, _, _, info = env.step(0, Action(ActionType.CHOOSE_SUIT, 1))  # 1 = HEARTS
        assert p.pending_choice is None
        assert p.blessing_params[param_key] == "hearts"
        eff = info.get("effect", {})
        assert eff.get("suit") == "hearts" and eff.get("blessing_id") == bid

        if bid == "morph_suit":
            assert p.base_point_limit == base_before + 1
            assert eff.get("base_point_limit_delta") == 1
            morph = eff.get("morph")
            assert isinstance(morph, dict)
            assert morph["old"].suit != Suit.HEARTS
            assert morph["new"].suit == Suit.HEARTS
            assert morph["old"].rank == morph["new"].rank
            hearts_before = sum(
                1
                for c in deck_before
                if c.suit == Suit.HEARTS and c.enchantment != "wild"
            )
            hearts_after = sum(
                1
                for c in p.deck_cards
                if c.suit == Suit.HEARTS and c.enchantment != "wild"
            )
            assert hearts_after == hearts_before + 1
            assert len(p.deck_cards) == len(deck_before)
            assert sorted((c.rank, c.enchantment) for c in p.deck_cards) == sorted(
                (c.rank, c.enchantment) for c in deck_before
            )
            assert p.remaining_deck == p.deck_cards
        else:
            assert p.base_point_limit == base_before
            assert eff.get("morph") is None
            assert p.deck_cards == sorted(
                deck_before,
                key=lambda c: (c.suit.value, c.rank, c.enchantment or ""),
            )
            assert p.remaining_deck == p.deck_cards


def test_official_shop_weights_v2_calibration() -> None:
    """55 局严格去锁 + 无漏记检验版官服商店结构验收：
    - R2 槽 0 100% 经济池、R3+ 6 张终极解锁祝福在 R1/R2 严格 0 次；
    - 永续支票/变形 R3+ 不再强行退场；
    - 众魂正式归属 small_hand（单持众魂 100% 联动小牌/手牌池）；
    - 高战槽 1 恢复合理等权（不再被漏记脏数据放大歌莉娅/虚张 7 倍）；
    - 满 4 槽后新出额外祝福率 ~28.6%（槽 0/1/2 均匀、4 张等权）；变化卡 10.5/44.7/44.8。"""
    from collections import Counter
    from sim.shop_engine import (
        OFFICIAL_ARCHETYPE_POOLS,
        OFFICIAL_R1_SLOT2_BLESSINGS,
        OFFICIAL_R3_ONLY_BLESSINGS,
        ShopEngine,
    )
    from sim.state import PlayerSimState

    db = _load_db()
    cfg = SimRulesConfig(
        blessing_pool_mode="full51",
        blessing_pool_tiering="official_r1_r2",
        shop_refresh_no_repeat=True,
        shop_archetype_synergy_slot=True,
        official_shop_weights_v2=True,
    )
    shop = ShopEngine(cfg, db)
    rng = random.Random(20261226)

    # 0) 众魂归属 small_hand，不再归属 high_combat；昭示×4 归属 suit_trigger
    assert "all_souls" in OFFICIAL_ARCHETYPE_POOLS["small_hand"]
    assert "all_souls" not in OFFICIAL_ARCHETYPE_POOLS["high_combat"]

    # 1) R2: 槽 0 100% 4 基础经济，R3+ 6 张终极解锁在 R2 严格 0 次，单持众魂槽 1 100% 联动 small_hand
    p_r2 = PlayerSimState(seat=0, name="R2", blessing_ids=["all_souls"])
    for _ in range(300):
        items = shop.generate_shop(p_r2, rng, preserve_locked=False, round_num=2)
        assert len(items) == 5
        m0 = shop._match_blessing_item(items[0])
        m1 = shop._match_blessing_item(items[1])
        assert m0 is not None and m0["id"] in OFFICIAL_R1_SLOT2_BLESSINGS
        assert m1 is not None and m1["id"] in OFFICIAL_ARCHETYPE_POOLS["small_hand"]
        for s in (0, 1, 2):
            ms = shop._match_blessing_item(items[s])
            assert ms is not None and ms["id"] not in OFFICIAL_R3_ONLY_BLESSINGS

    # 2) R3+: 6 张终极解锁正常出现、永续支票/变形不再强行退场、高战单持歌莉娅槽 1 6 张候选近似等权（不偏置虚张/歌莉娅）
    p_hc = PlayerSimState(seat=0, name="HC", blessing_ids=["goliath"])
    s1_counts: Counter[str] = Counter()
    free_counts: Counter[str] = Counter()
    change_counts: Counter[str] = Counter()
    r3_only_seen = 0
    for _ in range(1500):
        items = shop.generate_shop(p_hc, rng, preserve_locked=False, round_num=3)
        for s in (0, 1, 2):
            ms = shop._match_blessing_item(items[s])
            assert ms is not None
            bid = ms["id"]
            if bid in OFFICIAL_R3_ONLY_BLESSINGS:
                r3_only_seen += 1
            if s == 1:
                s1_counts[bid] += 1
            else:
                free_counts[bid] += 1
        change_counts[items[4].title] += 1

    assert r3_only_seen > 150
    assert free_counts["perpetual_check"] > 0 and free_counts["morph_suit"] > 0
    # 单持歌莉娅时，剩余 6 张高战牌（虚张/夺城/复生/食腐/玫瑰/不义之财）各自命中率均在合理等权区间 (~16.7% ± 4%)
    for k in ("bluff_high", "siege_city", "revive_buff", "scavenger", "rose_interfere", "ill_gotten_gold"):
        assert 0.12 <= s1_counts[k] / 1500.0 <= 0.22, f"{k} rate={s1_counts[k]/1500.0:.3f}"
    # 77 局实锤：未满槽槽 4 严格 0% 附术变化、50/50 花色/随机
    assert change_counts["附术变化"] == 0
    assert 0.44 <= change_counts["花色变化"] / 1500.0 <= 0.56
    assert 0.44 <= change_counts["随机变化"] / 1500.0 <= 0.56

    # 3) 满 4 常规槽后：额外祝福整页出率 ~50% (槽 0/1/2 ≈ 20%/20%/10%，单页至多 1 张，4 张等权)，
    #    且槽 2 非额外祝福时 3 种变化卡 1/3 等权（附术变化专属入口）；槽 4 仍 0% 附术变化。
    p_full = PlayerSimState(
        seat=0,
        name="Full",
        blessing_ids=["goliath", "scavenger", "siege_city", "revive_buff"],
    )
    extra_pages = 0
    extra_slots: Counter[int] = Counter()
    extra_ids: Counter[str] = Counter()
    pf_s2_changes: Counter[str] = Counter()
    pf_s4_changes: Counter[str] = Counter()
    for _ in range(3000):
        items = shop.generate_shop(p_full, rng, preserve_locked=False, round_num=4)
        page_ex = 0
        for s, it in enumerate(items):
            ms = shop._match_blessing_item(it)
            if ms is not None and ms.get("occupies_slot") is False:
                page_ex += 1
                extra_slots[s] += 1
                extra_ids[ms["id"]] += 1
        assert page_ex <= 1
        if page_ex == 1:
            extra_pages += 1
        if items[2] is not None and items[2].title in ("附术变化", "花色变化", "随机变化"):
            pf_s2_changes[items[2].title] += 1
        assert items[4] is not None
        pf_s4_changes[items[4].title] += 1
    assert 0.46 <= extra_pages / 3000.0 <= 0.54
    assert set(extra_slots.keys()) == {0, 1, 2}
    assert extra_slots[0] > extra_slots[2] * 1.4 and extra_slots[1] > extra_slots[2] * 1.4
    assert len(extra_ids) == 4
    tot_s2_ch = sum(pf_s2_changes.values())
    assert tot_s2_ch > 2400
    for k in ("附术变化", "花色变化", "随机变化"):
        assert 0.28 <= pf_s2_changes[k] / tot_s2_ch <= 0.39, f"pf_s2 {k}={pf_s2_changes[k]}/{tot_s2_ch}"
    assert pf_s4_changes["附术变化"] == 0

    # 4) 77 局同槽同位防重复刷新（允许跨槽串位，同位 0 重复）
    p_ref = PlayerSimState(seat=0, name="Ref", blessing_ids=["goliath"])
    p_ref.shop_items = shop.generate_shop(p_ref, rng, preserve_locked=False, round_num=2)
    p_ref.shop_locked = [False] * 5
    cross_slot_seen = 0
    for _ in range(250):
        prev_ids = [shop._match_blessing_item(p_ref.shop_items[s])["id"] for s in (0, 1, 2)]
        nxt = shop.generate_shop(p_ref, rng, preserve_locked=True, round_num=2)
        nxt_ids = [shop._match_blessing_item(nxt[s])["id"] for s in (0, 1, 2)]
        for s in (0, 1, 2):
            assert nxt_ids[s] != prev_ids[s], f"R2 same-slot repeat at slot {s}: {nxt_ids[s]}"
        if set(prev_ids) & set(nxt_ids):
            cross_slot_seen += 1
        p_ref.shop_items = list(nxt)
    assert cross_slot_seen > 0, "R2 refresh should allow cross-slot transfers while blocking same-slot repeat"


def test_coach_alt_archetype_hints_preserve_rl_top_pick() -> None:
    """校验多流派参考建议不改动 RL 最优主推 (options[0])，同时为玩家提供坚持当前流派/转流派参考。"""
    from sim.coach import WitchcraftGoCoach
    from sim.rl_agent import ActorCriticNet
    from sim.rl_features import ACTION_DIM, STATE_DIM

    db = _load_db()
    cfg = SimRulesConfig(
        blessing_pool_mode="full51",
        blessing_pool_tiering="official_r1_r2",
        official_shop_weights_v2=True,
        shop_archetype_synergy_slot=True,
        shop_refresh_no_repeat=True,
    )
    net = ActorCriticNet(STATE_DIM, ACTION_DIM, h1=64, h2=32, seed=7, scope="full", arch_type="set_ctx")
    coach = WitchcraftGoCoach(db=db, config=cfg, net=net, model_name="test_net")

    env = WitchcraftBrawlEnv(cfg, db)
    env.reset(2026)
    p = env.state.players[0]
    env.state.round_num = 3
    env.state.phase = "SHOP"
    env.state.active_seat = 0
    p.gold = 9
    p.blessing_ids = ["kings_portrait"]
    p.bought_regular_blessing_this_round = False
    b_g = db.by_id["goliath"]
    b_p = db.by_id["award_medal"]
    b_f = db.by_id["morph_suit"]
    p.shop_items = [
        ShopItem(0, b_g["name"], b_g["description"], 3, 50, False),
        ShopItem(1, b_p["name"], b_p["description"], 3, 50, False),
        ShopItem(2, b_f["name"], b_f["description"], 3, 50, False),
        ShopItem(3, "肖像牌包", "卡包", 1, 0, False),
        ShopItem(4, "花色变化", "变化", 2, 0, False),
    ]
    p.shop_locked = [False] * 5
    p.shop_done = False

    obs = env.observe(0, mode="public")
    legal = env.legal_actions(0)
    advice = coach.advise(obs, legal)

    # 1) options[0] 仍严格等于神经网络概率最高动作（零削弱 AI 主推）
    assert advice.options
    assert advice.options[0].prob == max(o.prob for o in advice.options)

    # 2) alt_archetype_hints 至少提供 1 条非主推流派建议，且摘要与明细均可见
    assert advice.alt_archetype_hints
    assert any("若坚持【" in h or "若转【" in h or "若走【" in h for h in advice.alt_archetype_hints)
    assert "其他流派参考" in "\n".join(advice.detail_lines)

    # 3) 实机 GameState 入口同样生成 alt_archetype_hints
    gs = GameState(
        round_num=3,
        gold=9,
        hp_carrot=10,
        point_limit=21,
        blessing_ids=["kings_portrait"],
        shop_items=list(p.shop_items),
        shop_refresh_cost=0,
    )
    live_adv = coach.advise_from_game_state(gs, phase="shop")
    assert live_adv is not None
    assert live_adv.alt_archetype_hints
    assert any("若坚持【" in h or "若转【" in h or "若走【" in h for h in live_adv.alt_archetype_hints)
