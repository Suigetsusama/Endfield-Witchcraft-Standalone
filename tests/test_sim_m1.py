from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Dict, List

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import Card, Suit
from core.shop_advisor import BlessingDB
from sim import (
    Action,
    ActionType,
    HeuristicBot,
    M1_IMPLEMENTED_BLESSINGS,
    RandomBot,
    ShopEngine,
    SimRulesConfig,
    WitchcraftBrawlEnv,
    failure_penalty,
    run_match,
)
from sim.blessings_engine import (
    DEFAULT_REGISTRY,
    add_card_to_hand,
    compute_settlement_score,
    process_drawn_card,
    resolve_rewind_choice,
)


def _load_db() -> BlessingDB:
    return BlessingDB(ROOT / "data" / "blessings.json")


def assert_env_invariants(env: WitchcraftBrawlEnv) -> None:
    """全链路状态不变量校验：牌库守恒、血金合法、祝福槽、手牌上限、终局合法。"""
    st = env.state
    reg_slots_limit = env.config.regular_blessing_slots

    for p in st.players:
        pending_table_cards = 0
        if p.pending_choice is not None and p.pending_choice.kind in ("TABLE_REWIND", "TABLE_ENLIST"):
            pending_table_cards = len(p.pending_choice.cards)

        # 1. 牌库张数守恒
        total_cards = len(p.hand) + len(p.remaining_deck) + len(p.discarded) + pending_table_cards
        assert total_cards == len(p.deck_cards), (
            f"Seat {p.seat} card conservation failed: {total_cards} != {len(p.deck_cards)} "
            f"(phase={st.phase}, round={st.round_num})"
        )

        # 2. 萝卜血量与存活一致
        assert 0 <= p.hp_carrot <= p.hp_max
        assert p.alive == (p.hp_carrot > 0)

        # 3. 金块非负
        assert p.gold >= 0

        # 4. 祝福不重复且常规槽不超限
        assert len(p.blessing_ids) == len(set(p.blessing_ids))
        reg_used = env.shop_engine.count_regular_slots(p)
        assert reg_used <= reg_slots_limit

        # 5. 手牌上限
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


# ---------------------------------------------------------------------------
# 1. 零 GUI / OCR 导入隔离测试
# ---------------------------------------------------------------------------
def test_zero_gui_ocr_import_isolation():
    code = (
        "import sys; "
        "import sim, sim.config, sim.state, sim.blessings_engine, sim.shop_engine, sim.env, sim.agents; "
        "forbidden = ['PyQt6', 'cv2', 'rapidocr', 'rapidocr_onnxruntime', 'vision', 'ui']; "
        "hits = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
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


# ---------------------------------------------------------------------------
# 2. SimRulesConfig 默认值与第 6 节 8 个开关验证
# ---------------------------------------------------------------------------
def test_config_defaults_and_eight_switches():
    cfg = SimRulesConfig()
    assert cfg.num_players == 4
    assert cfg.init_hp == 10 and cfg.init_hp_max == 10
    assert cfg.init_gold == 3
    assert cfg.init_point_limit == 21
    assert cfg.init_deck_size == 10
    assert cfg.regular_blessing_slots == 4
    assert cfg.regular_hand_limit == 15
    assert cfg.disarmament_hand_limit == 3
    assert cfg.pack_price == 1
    assert cfg.pack_discountable is False
    assert cfg.failure_penalty(1) == 1
    assert cfg.failure_penalty(2) == 2
    assert cfg.failure_penalty(3) == 2
    assert cfg.failure_penalty(4) == 3
    assert failure_penalty(7) == 3
    assert cfg.win_gold_for_round(1) == 6
    assert cfg.win_gold_for_round(5) == 6
    assert cfg.win_gold_for_round(6) == 8
    assert cfg.win_gold_for_round(7) == 9
    assert cfg.win_gold_for_round(8) == 10
    assert cfg.win_gold_for_round(12) == 10

    db = _load_db()

    # Switch 1: refresh_cost_cap (3 vs None)
    env_cap = WitchcraftBrawlEnv(SimRulesConfig(refresh_cost_cap=3), db)
    env_uncap = WitchcraftBrawlEnv(SimRulesConfig(refresh_cost_cap=None), db)
    p_cap = env_cap.reset(1).players[0]
    p_uncap = env_uncap.reset(1).players[0]
    p_cap.shop_refresh_count = 5
    p_uncap.shop_refresh_count = 5
    assert env_cap.shop_engine.refresh_cost(p_cap) == 3
    assert env_uncap.shop_engine.refresh_cost(p_uncap) == 5

    # Switch 2: loser_gold_mode ("rank_gradient" vs "flat_loser")
    for mode, expected_golds in [("rank_gradient", [6, 5, 4, 3]), ("flat_loser", [6, 4, 4, 4])]:
        env = WitchcraftBrawlEnv(SimRulesConfig(loser_gold_mode=mode), db)
        st = env.reset(7)
        for p in st.players:
            p.gold = 0
            p.is_busted = False
            p.decision_done = True
        st.players[0].hand = [Card("10", Suit.SPADES), Card("10", Suit.HEARTS)]  # 20
        st.players[1].hand = [Card("9", Suit.SPADES), Card("9", Suit.HEARTS)]    # 18
        st.players[2].hand = [Card("8", Suit.SPADES), Card("8", Suit.HEARTS)]    # 16
        st.players[3].hand = [Card("7", Suit.SPADES), Card("7", Suit.HEARTS)]    # 14
        env._settle_round()
        assert [p.gold for p in st.players] == expected_golds

    # Switch 3: tie_top_damage_mode ("no_damage" vs "strict_unique_winner" vs "all_bust_no_damage")
    def _run_tie_case(mode: str, all_bust: bool) -> List[int]:
        env = WitchcraftBrawlEnv(SimRulesConfig(tie_top_damage_mode=mode), db)
        st = env.reset(11)
        for p in st.players:
            p.hp_carrot = 10
            p.decision_done = True
            if all_bust:
                p.is_busted = True
                p.hand = [Card("10", Suit.SPADES), Card("10", Suit.HEARTS), Card("5", Suit.CLUBS)]
            else:
                p.is_busted = False
                p.hand = [Card("10", Suit.SPADES), Card("10", Suit.HEARTS)] if p.seat in (0, 1) else [Card("5", Suit.CLUBS)]
        env._settle_round()
        return [p.hp_carrot for p in st.players]

    assert _run_tie_case("no_damage", False) == [10, 10, 9, 9]
    assert _run_tie_case("strict_unique_winner", False) == [9, 9, 9, 9]
    assert _run_tie_case("no_damage", True) == [9, 9, 9, 9]
    assert _run_tie_case("all_bust_no_damage", True) == [10, 10, 10, 10]

    # Switch 4: enchantment_persistence ("permanent" vs "single_use")
    for persist, exp_ench in [("permanent", "gold"), ("single_use", None)]:
        cfg_p = SimRulesConfig(enchantment_persistence=persist)
        env = WitchcraftBrawlEnv(cfg_p, db)
        st = env.reset(13)
        p = st.players[0]
        p.gold = 0
        c = Card("5", Suit.SPADES, enchantment="gold")
        process_drawn_card(p, c, cfg_p, random.Random(1), DEFAULT_REGISTRY)
        assert p.gold == 5
        assert p.hand[-1].enchantment == exp_ench

    # Switch 5 & 6: goliath_rule & bluff_high_decay_per_draw
    cfg_gb = SimRulesConfig(goliath_rule={"include_ace": True, "can_bust": False}, bluff_high_decay_per_draw=3)
    assert cfg_gb.goliath_rule == {"include_ace": True, "can_bust": False}
    assert cfg_gb.bluff_high_decay_per_draw == 3
    env_b = WitchcraftBrawlEnv(cfg_gb, db)
    pb = env_b.reset(19).players[0]
    pb.blessing_ids.append("bluff_high")
    pb.round_limit = 46
    add_card_to_hand(pb, Card("4", Suit.HEARTS), cfg_gb, random.Random(1), DEFAULT_REGISTRY, is_initial_deal=False)
    assert pb.round_limit == 43

    # Switch 7: disarmament_rewind_order ("rewind_before_fifo" vs "fifo_before_rewind")
    def _run_disarm_rewind(order: str) -> int:
        cfg_dr = SimRulesConfig(disarmament_rewind_order=order)
        rng_dr = random.Random(2)
        p = WitchcraftBrawlEnv(cfg_dr, db).reset(2).players[0]
        p.blessing_ids = ["disarmament"]
        p.hand = [Card("2", Suit.SPADES), Card("3", Suit.HEARTS), Card("4", Suit.CLUBS)]
        p.discarded = []
        process_drawn_card(p, Card("10", Suit.DIAMONDS, enchantment="rewind"), cfg_dr, rng_dr)
        resolve_rewind_choice(p, keep=False, config=cfg_dr, rng=rng_dr)
        return len(p.hand)

    assert _run_disarm_rewind("rewind_before_fifo") == 3
    assert _run_disarm_rewind("fifo_before_rewind") == 2

    # Switch 8: unverified_blessings_enabled (False vs True)
    shop_off = ShopEngine(SimRulesConfig(m1_implemented_only=False, unverified_blessings_enabled=False), db)
    shop_on = ShopEngine(SimRulesConfig(m1_implemented_only=False, unverified_blessings_enabled=True), db)
    pool_off = {b["id"] for b in shop_off._eligible_pool(True, set())}
    pool_on = {b["id"] for b in shop_on._eligible_pool(True, set())}
    assert "value_inflation" not in pool_off and "gold_proliferation" not in pool_off
    assert "value_inflation" in pool_on and "gold_proliferation" in pool_on


# ---------------------------------------------------------------------------
# 3. 同 seed 100% 确定性复现
# ---------------------------------------------------------------------------
def test_deterministic_seed_replay():
    db = _load_db()

    def _record_trace(seed: int, bot_kind: str):
        env = WitchcraftBrawlEnv(SimRulesConfig(), db)
        st = env.reset(seed)
        rng = random.Random(seed + 12345)
        if bot_kind == "random":
            policies = [RandomBot() for _ in range(4)]
        else:
            policies = [HeuristicBot(db, env) for _ in range(4)]
        trace = []
        while not st.done:
            seat = env.current_actor()
            assert seat is not None
            legal = env.legal_actions(seat)
            obs = env.observe(seat)
            act = policies[seat].select_action(obs, legal, rng)
            st, rewards, _done, _info = env.step(seat, act)
            trace.append((seat, act.kind.value, act.arg, tuple(round(rewards[i], 4) for i in range(4))))
        return trace, st.winner_seats, st.elimination_order, st.last_round_summary

    t1 = _record_trace(20261223, "random")
    t2 = _record_trace(20261223, "random")
    t3 = _record_trace(999999, "random")
    assert t1 == t2
    assert t1[0] != t3[0]

    h1 = _record_trace(42, "heuristic")
    h2 = _record_trace(42, "heuristic")
    assert h1 == h2


# ---------------------------------------------------------------------------
# 4. 全链路状态不变量、非法动作与信息集隔离校验
# ---------------------------------------------------------------------------
def test_full_invariants_illegal_actions_and_observations():
    db = _load_db()
    for seed in (101, 102, 103):
        env = WitchcraftBrawlEnv(SimRulesConfig(), db)
        summary = run_match(env, [RandomBot() for _ in range(4)], seed=seed, invariant_checker=assert_env_invariants)
        assert env.state.done
        assert summary["rounds"] <= env.config.max_rounds

    # 非法动作校验
    env = WitchcraftBrawlEnv(SimRulesConfig(), db)
    env.reset(77)
    actor = env.current_actor()
    assert actor == 0
    with pytest.raises(ValueError):
        env.step(1, Action(ActionType.STAND))  # 非当前行动席位
    with pytest.raises(ValueError):
        env.step(0, Action(ActionType.BUY_SLOT, 0))  # 牌桌阶段使用商店动作

    # simultaneous 模式下隐藏对手当前分；public 隐藏牌库洗牌顺序；oracle 含完整状态
    env_sim = WitchcraftBrawlEnv(SimRulesConfig(table_turn_mode="simultaneous"), db)
    st_sim = env_sim.reset(88)
    # 故意设置可区分的乱序 remaining_deck
    st_sim.players[0].remaining_deck = [
        Card("K", Suit.SPADES),
        Card("2", Suit.HEARTS),
        Card("9", Suit.CLUBS, enchantment="gold"),
    ]
    obs_pub = env_sim.observe(0, mode="public")
    assert obs_pub.next_card_enchantment is None  # 顶牌 K 没有附术
    assert obs_pub.remaining_deck != st_sim.players[0].remaining_deck  # 已排序脱敏
    assert all(ov.visible_score is None for ov in obs_pub.opponents)
    assert obs_pub.oracle_state is None

    obs_oracle = env_sim.observe(0, mode="oracle")
    assert obs_oracle.oracle_state is not None
    assert obs_oracle.oracle_state.players[0].remaining_deck == st_sim.players[0].remaining_deck


# ---------------------------------------------------------------------------
# 5. 17 条高频祝福 + 4 种附术完整单元测试
# ---------------------------------------------------------------------------
def test_all_17_blessings_and_4_enchantments():
    assert len(M1_IMPLEMENTED_BLESSINGS) == 17
    cfg = SimRulesConfig()
    db = _load_db()
    rng = random.Random(2026)

    def _fresh_player(blessings: List[str]) -> any:
        env = WitchcraftBrawlEnv(cfg, db)
        p = env.reset(1).players[0]
        p.blessing_ids = list(blessings)
        p.hand = []
        p.discarded = []
        p.remaining_deck = list(p.deck_cards)
        p.round_limit = 21
        p.round_extra_points = 0
        p.gold = 0
        return env, p

    # 1. cluster_flush
    _env, p = _fresh_player(["cluster_flush"])
    p.hand = [Card("5", Suit.HEARTS), Card("7", Suit.HEARTS), Card("8", Suit.CLUBS, enchantment="wild")]
    sc, g = compute_settlement_score(p, cfg)
    assert sc == 26 and g == 4

    # 2. kings_portrait
    _env, p = _fresh_player(["kings_portrait"])
    for r in ("J", "Q", "K", "J"):
        add_card_to_hand(p, Card(r, Suit.SPADES), cfg, rng)
    assert p.kings_triggers_this_round == 3
    assert p.round_limit == 21 + 9
    assert p.gold == 3

    # 3. siege_city
    _env, p = _fresh_player(["siege_city"])
    add_card_to_hand(p, Card("8", Suit.CLUBS), cfg, rng)
    add_card_to_hand(p, Card("9", Suit.DIAMONDS), cfg, rng)
    assert p.round_limit == 29

    # 4 & 5. elegy_of_7 + liberation_of_7 = 42
    _env, p = _fresh_player(["elegy_of_7", "liberation_of_7"])
    p.remaining_deck = [Card("2", Suit.SPADES), Card("3", Suit.HEARTS)]
    p.hand = [Card("10", Suit.SPADES), Card("8", Suit.CLUBS)]
    res = add_card_to_hand(p, Card("6", Suit.DIAMONDS), cfg, rng)
    assert res["saved_by"] == "elegy_of_7"
    assert not p.is_busted
    assert p.current_raw_score() == 21
    assert any(c.rank == "7" for c in p.remaining_deck)
    sc, _ = compute_settlement_score(p, cfg)
    assert sc == 42

    # 6. tyrant (超上限 >= 9 抬 +10 上限)
    _env, p = _fresh_player(["tyrant"])
    p.hand = [Card("10", Suit.SPADES), Card("10", Suit.HEARTS)]
    res = add_card_to_hand(p, Card("10", Suit.CLUBS), cfg, rng)  # 30 - 21 = 9
    assert res["saved_by"] == "tyrant"
    assert p.round_limit == 31
    assert not p.is_busted

    # 7. three_demon_kings (66 + extra，优先于 liberation_of_7)
    _env, p = _fresh_player(["three_demon_kings", "liberation_of_7", "cluster_flush"])
    p.round_limit = 35
    p.hand = [Card("J", Suit.SPADES), Card("Q", Suit.SPADES), Card("K", Suit.SPADES)]
    sc, _ = compute_settlement_score(p, cfg)
    assert sc == 66 + 6

    # 8 & 9. crimson_form + dark_humor + wild 附术 (+4 上限)
    _env, p = _fresh_player(["crimson_form", "dark_humor"])
    add_card_to_hand(p, Card("5", Suit.SPADES, enchantment="wild"), cfg, rng)
    assert p.round_limit == 25

    # 10. grow_strong
    _env, p = _fresh_player(["grow_strong"])
    p.blessing_params["grow_strong_suit"] = Suit.HEARTS.value
    add_card_to_hand(p, Card("4", Suit.HEARTS), cfg, rng)
    add_card_to_hand(p, Card("2", Suit.CLUBS, enchantment="wild"), cfg, rng)
    assert p.round_limit == 23 and p.gold == 2

    # 11. fate_knot (爆牌阻止爆牌，保留手牌并将超出上限的部分变为当前基础点数；后续抽牌从溢出点继续累加)
    _env, p = _fresh_player(["fate_knot", "siege_city"])
    p.hand = [Card("10", Suit.SPADES), Card("9", Suit.HEARTS)]
    p.round_limit = 21
    res = add_card_to_hand(p, Card("5", Suit.CLUBS), cfg, rng)
    assert res["saved_by"] == "fate_knot"
    assert not p.is_busted
    assert len(p.hand) == 3 and p.round_limit == 21
    assert p.current_raw_score() == 3  # 24 - 21 = 3
    assert p.discarded == []
    # 继续抽一张 10 -> 从 3 点累加为 13 点，不再立刻爆牌
    res2 = add_card_to_hand(p, Card("10", Suit.DIAMONDS), cfg, rng)
    assert not res2["busted"] and p.current_raw_score() == 13

    # 12. disarmament + rewind 双开关
    _env, p = _fresh_player(["disarmament"])
    p.hand = [Card("2", Suit.SPADES), Card("3", Suit.HEARTS), Card("4", Suit.CLUBS)]
    add_card_to_hand(p, Card("5", Suit.DIAMONDS), cfg, rng)
    assert [c.rank for c in p.hand] == ["3", "4", "5"]
    assert p.discarded == [Card("2", Suit.SPADES)]

    # 13. enlist_check (牌库 >= 12 三选一)
    env = WitchcraftBrawlEnv(cfg, db)
    st = env.reset(55)
    p0 = st.players[0]
    p0.blessing_ids = ["enlist_check"]
    # 补足剩余牌库至 >= 12
    p0.remaining_deck.extend([Card("2", Suit.SPADES), Card("3", Suit.HEARTS), Card("4", Suit.CLUBS), Card("5", Suit.DIAMONDS)])
    p0.deck_cards = list(p0.hand) + list(p0.remaining_deck) + list(p0.discarded)
    rem_before = len(p0.remaining_deck)
    assert rem_before >= 12
    env.step(0, Action(ActionType.DRAW))
    assert p0.pending_choice is not None and p0.pending_choice.kind == "TABLE_ENLIST"
    assert len(p0.pending_choice.cards) == 3
    legal = env.legal_actions(0)
    assert legal == [Action(ActionType.ENLIST_PICK, 0), Action(ActionType.ENLIST_PICK, 1), Action(ActionType.ENLIST_PICK, 2)]
    env.step(0, Action(ActionType.ENLIST_PICK, 1))
    assert len(p0.remaining_deck) == rem_before - 1
    assert_env_invariants(env)

    # 14. parade_float (结算每花色+1 & wild=4 & 进商店随机贴 wild)
    _env, p = _fresh_player(["parade_float"])
    p.hand = [Card("2", Suit.SPADES), Card("3", Suit.HEARTS)]
    sc, _ = compute_settlement_score(p, cfg)
    assert sc == 5 + 2
    p.hand.append(Card("4", Suit.CLUBS, enchantment="wild"))
    sc2, _ = compute_settlement_score(p, cfg)
    assert sc2 == 9 + 4
    p.deck_cards = [Card("2", Suit.SPADES), Card("3", Suit.HEARTS)]
    DEFAULT_REGISTRY.dispatch("on_enter_shop", p, rng=rng, config=cfg)
    assert sum(1 for c in p.deck_cards if c.enchantment == "wild") == 1

    # 15. all_souls (结算手牌 >=4 全附魔)
    env_as = WitchcraftBrawlEnv(cfg, db)
    st_as = env_as.reset(66)
    pa = st_as.players[0]
    pa.blessing_ids = ["all_souls"]
    pa.hand = [Card("2", Suit.SPADES), Card("3", Suit.HEARTS), Card("4", Suit.CLUBS), Card("5", Suit.DIAMONDS)]
    pa.remaining_deck = list(pa.deck_cards[:6])
    pa.discarded = []
    pa.deck_cards = list(pa.hand) + list(pa.remaining_deck)
    for pl in st_as.players:
        pl.decision_done = True
    env_as._settle_round()
    enchanted_cnt = sum(1 for c in pa.deck_cards if c.enchantment is not None)
    assert enchanted_cnt >= 4

    # 16. gift_of_7
    _env, p = _fresh_player(["gift_of_7"])
    p.hand = [Card("7", Suit.SPADES), Card("7", Suit.HEARTS)]
    DEFAULT_REGISTRY.dispatch("on_settlement_post", p, config=cfg, rng=rng)
    assert p.gold == 2
    assert all(c.enchantment == "gold" for c in p.hand)

    # 17. revive_buff（官服实机确认：立刻先回1血不超上限、永久+本轮上限+2、+3金；+2后包住点不算爆牌，彻底爆才算，满血输仍扣全额）
    env_rv = WitchcraftBrawlEnv(cfg, db)
    st_rv = env_rv.reset(77)
    pr = st_rv.players[0]
    pr.blessing_ids = ["revive_buff"]
    pr.hp_carrot = 10
    pr.gold = 0
    pr.hand = [Card("10", Suit.SPADES), Card("10", Suit.HEARTS)]
    add_card_to_hand(pr, Card("5", Suit.CLUBS), cfg, rng)
    assert pr.is_busted and pr.revive_triggered_this_round
    assert pr.base_point_limit == 23 and pr.round_limit == 23 and pr.gold == 3
    for pl in st_rv.players[1:]:
        pl.decision_done = True
        pl.is_busted = False
        pl.hand = [Card("10", Suit.DIAMONDS), Card("10", Suit.CLUBS)]
    st_rv.round_num = 4  # 先回血(满血10溢出)再扣3 -> 实剩 7
    env_rv._settle_round()
    assert pr.hp_carrot == 7

    # 4 种附术独立校验：gold(+5), kingdom(+3上限), wild(全花色), rewind(弃置不改手牌上限)
    _env, p = _fresh_player([])
    process_drawn_card(p, Card("6", Suit.SPADES, enchantment="gold"), cfg, rng)
    process_drawn_card(p, Card("6", Suit.HEARTS, enchantment="kingdom"), cfg, rng)
    assert p.gold == 5 and p.round_limit == 24
    process_drawn_card(p, Card("10", Suit.CLUBS, enchantment="rewind"), cfg, rng)
    assert p.pending_choice is not None and p.pending_choice.kind == "TABLE_REWIND"
    resolve_rewind_choice(p, keep=False, config=cfg, rng=rng)
    assert len(p.hand) == 2 and p.round_limit == 24 and len(p.discarded) == 1


# ---------------------------------------------------------------------------
# 6. 商店引擎规则测试
# ---------------------------------------------------------------------------
def test_shop_engine_rules():
    cfg = SimRulesConfig()
    db = _load_db()
    shop = ShopEngine(cfg, db)
    rng = random.Random(31415)

    env = WitchcraftBrawlEnv(cfg, db)
    st = env.reset(314)
    p = st.players[0]

    # 满 4 槽前：不出现额外祝福、折扣仅常规祝福触发、牌包恒为 1 且 discount_pct=0
    p.blessing_ids = []
    regular_discount_seen = False
    for _ in range(100):
        items = shop.generate_shop(p, rng, preserve_locked=False)
        for it in items:
            assert it is not None
            matched = db.match_name(it.title)
            if matched is not None:
                assert matched.get("occupies_slot", True) is True  # 满槽前绝不出额外祝福
                assert it.price in (3, 6)
                if it.discount_pct == 50:
                    assert it.price == 3
                    regular_discount_seen = True
            elif "牌包" in it.title:
                assert it.price == 1 and it.discount_pct == 0
    assert regular_discount_seen

    # 满 4 槽后：出现额外祝福(固定10金,不打折)、牌包(1金)、变化卡(2金,不打折)
    p.blessing_ids = ["cluster_flush", "kings_portrait", "siege_city", "all_souls"]
    extra_seen = False
    change_seen = False
    for _ in range(100):
        items = shop.generate_shop(p, rng, preserve_locked=False)
        for it in items:
            assert it is not None
            matched = db.match_name(it.title)
            if matched is not None:
                assert matched.get("occupies_slot", True) is False
                assert it.price == 10 and it.discount_pct == 0
                extra_seen = True
            elif "变化" in it.title:
                assert it.price == 2 and it.discount_pct == 0
                change_seen = True
            elif "牌包" in it.title:
                assert it.price == 1 and it.discount_pct == 0
    assert extra_seen and change_seen

    # 锁槽跨刷新与跨轮保留 + 刷新阶梯 0->1->2->3
    p.blessing_ids = []
    p.shop_items = shop.generate_shop(p, rng, preserve_locked=False)
    locked_title = p.shop_items[0].title
    p.shop_locked = [True, False, False]
    assert shop.refresh_cost(p) == 0
    p.shop_refresh_count += 1
    assert shop.refresh_cost(p) == 1
    p.shop_refresh_count += 1
    assert shop.refresh_cost(p) == 2
    p.shop_refresh_count += 1
    assert shop.refresh_cost(p) == 3
    p.shop_refresh_count += 1
    assert shop.refresh_cost(p) == 3
    refreshed = shop.generate_shop(p, rng, preserve_locked=True)
    assert refreshed[0] is not None and refreshed[0].title == locked_title and refreshed[0].is_locked

    # 锁槽跨轮保留验证：R1 商店锁定槽0并结束商店 -> R2 牌桌全停牌进入 R2 商店 -> 槽0仍保留且已锁
    env_lock = WitchcraftBrawlEnv(cfg, db)
    st_lock = env_lock.reset(515)
    for seat_i in range(4):
        st_lock.players[seat_i].decision_done = True
    env_lock._settle_round()
    assert env_lock.state.phase == "SHOP"
    r1_slot0 = st_lock.players[0].shop_items[0]
    assert r1_slot0 is not None
    env_lock.step(0, Action(ActionType.TOGGLE_LOCK, 0))
    assert st_lock.players[0].shop_locked[0] is True
    for s in range(4):
        env_lock.step(s, Action(ActionType.FINISH_SHOP))
    assert env_lock.state.phase == "TABLE" and env_lock.state.round_num == 2
    for _ in range(4):
        actor = env_lock.current_actor()
        assert actor is not None
        env_lock.step(actor, Action(ActionType.STAND))
    assert env_lock.state.phase == "SHOP" and env_lock.state.round_num == 2
    r2_slot0 = st_lock.players[0].shop_items[0]
    assert r2_slot0 is not None and r2_slot0.title == r1_slot0.title and r2_slot0.is_locked is True

    # HeuristicBot(db) 无 env 绑定时通过 observation_to_game_state 也能正常走完一局
    env_no_bind = WitchcraftBrawlEnv(cfg, db)
    res_nb = run_match(env_no_bind, [HeuristicBot(db), RandomBot(), RandomBot(), RandomBot()], seed=4242)
    assert env_no_bind.state.done and res_nb["rounds"] >= 1


# ---------------------------------------------------------------------------
# 7. 吞吐基准测试 (RandomBot 50 局)
# ---------------------------------------------------------------------------
def test_throughput_benchmark_random_bot():
    db = _load_db()
    env = WitchcraftBrawlEnv(SimRulesConfig(), db)
    policies = [RandomBot() for _ in range(4)]

    total_steps = 0
    total_rounds = 0
    n_matches = 50
    t0 = time.perf_counter()
    for i in range(n_matches):
        res = run_match(env, policies, seed=1000 + i)
        total_steps += res["steps"]
        total_rounds += res["rounds"]
    dt = time.perf_counter() - t0

    matches_per_sec = n_matches / dt
    steps_per_sec = total_steps / dt
    avg_rounds = total_rounds / n_matches
    print(
        f"\n[Benchmark RandomBot] matches={n_matches}, total_steps={total_steps}, "
        f"elapsed={dt:.3f}s, matches/s={matches_per_sec:.2f}, steps/s={steps_per_sec:.1f}, "
        f"avg_rounds={avg_rounds:.2f}"
    )
    assert matches_per_sec >= 20.0
    assert steps_per_sec >= 1500.0


# ---------------------------------------------------------------------------
# 8. HeuristicBot 4 人自博弈 & 1v3 压制 RandomBot 验证
# ---------------------------------------------------------------------------
def test_heuristic_bot_selfplay_and_1v3_vs_random():
    db = _load_db()
    env = WitchcraftBrawlEnv(SimRulesConfig(), db)

    # 8a. 4 名 HeuristicBot 自博弈 8 局
    selfplay_policies = [HeuristicBot(db, env) for _ in range(4)]
    win_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
    total_rounds_sp = 0
    t0 = time.perf_counter()
    for i in range(8):
        res = run_match(env, selfplay_policies, seed=2000 + i, invariant_checker=assert_env_invariants)
        assert env.state.done
        total_rounds_sp += res["rounds"]
        win_counts[res["winner_seats"][0]] += 1
    dt_sp = time.perf_counter() - t0
    print(
        f"\n[HeuristicBot 4P Self-Play] matches=8, elapsed={dt_sp:.2f}s, "
        f"avg_rounds={total_rounds_sp / 8:.2f}, wins={win_counts}"
    )

    # 8b. 1 名 HeuristicBot (seat 0) vs 3 名 RandomBot (seats 1..3) 24 局
    vs_policies = [HeuristicBot(db, env), RandomBot(), RandomBot(), RandomBot()]
    n_vs = 24
    wins_h = 0
    rank_sum_h = 0
    t1 = time.perf_counter()
    for i in range(n_vs):
        res = run_match(env, vs_policies, seed=3000 + i)
        if 0 in res["winner_seats"]:
            wins_h += 1
        rank_sum_h += res["rankings"][0]
    dt_vs = time.perf_counter() - t1

    win_rate = wins_h / n_vs
    avg_rank = rank_sum_h / n_vs
    print(
        f"[HeuristicBot 1v3 vs RandomBot] matches={n_vs}, elapsed={dt_vs:.2f}s, "
        f"win_rate={win_rate:.3f} ({wins_h}/{n_vs}), avg_rank={avg_rank:.3f}"
    )
    assert win_rate >= 0.55
    assert avg_rank < 1.8

    import gc

    gc.collect()


# ---------------------------------------------------------------------------
# 9. `data/discovered_blessings.json` 洁净回归（本地门禁 verify[4] 同语义）
# ---------------------------------------------------------------------------
def test_discovered_blessings_json_not_polluted_by_sim():
    """模拟器全程（RandomBot + HeuristicBot 多局）不得向 data/ 写入任何脏文件。"""
    disc_path = ROOT / "data" / "discovered_blessings.json"
    assert not disc_path.exists()

    db = _load_db()
    env = WitchcraftBrawlEnv(SimRulesConfig(), db)
    run_match(env, [RandomBot() for _ in range(4)], seed=777)
    run_match(env, [HeuristicBot(db, env), RandomBot(), RandomBot(), RandomBot()], seed=778)
    run_match(env, [HeuristicBot(db, env) for _ in range(4)], seed=779)

    assert not disc_path.exists()
