from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import List

from core.models import Card, Suit
from core.shop_advisor import BlessingDB
from sim import (
    Action,
    ActionType,
    HeuristicBot,
    ISMCTSBot,
    ISMCTSConfig,
    PendingChoice,
    PlayerObservation,
    PublicOpponentView,
    RandomBot,
    SimRulesConfig,
    TableISMCTSSolver,
    WitchcraftBrawlEnv,
    determinize_table_env,
    run_match,
)

ROOT = Path(__file__).resolve().parent.parent
BLESSINGS_PATH = ROOT / "data" / "blessings.json"


def _load_db() -> BlessingDB:
    return BlessingDB(BLESSINGS_PATH)


def _make_base_obs(
    *,
    seat: int = 0,
    hp: int = 10,
    penalty: int = 2,
    round_num: int = 2,
    hand: List[Card],
    remaining_deck: List[Card],
    current_score: int,
    next_ench: str | None = None,
    opponents: List[PublicOpponentView],
    blessing_ids: List[str] | None = None,
    pending_choice: PendingChoice | None = None,
    round_limit: int = 21,
) -> PlayerObservation:
    deck_cards = list(hand) + list(remaining_deck)
    return PlayerObservation(
        seat=seat,
        name=f"P{seat}",
        round_num=round_num,
        turn_num=2,
        phase="TABLE",
        failure_penalty=penalty,
        alive=True,
        hp_carrot=hp,
        hp_max=10,
        gold=5,
        base_point_limit=round_limit,
        perm_extra_points=0,
        round_limit=round_limit,
        round_extra_points=0,
        current_score=current_score,
        is_busted=False,
        decision_done=False,
        hand=list(hand),
        deck_cards=deck_cards,
        remaining_deck=list(remaining_deck),
        discarded=[],
        next_card_enchantment=next_ench,
        blessing_ids=list(blessing_ids or []),
        blessing_params={},
        opponents=opponents,
        obs_mode="public",
        pending_choice=pending_choice,
    )


def _make_opp(
    seat: int,
    *,
    visible_score: int,
    hand: List[Card] | None = None,
    remaining_deck: List[Card] | None = None,
    decision_done: bool = True,
    is_busted: bool = False,
    hp: int = 10,
    deck_known: bool = True,
    top_enchant_known: bool = True,
    next_ench: str | None = None,
    deck_total: int | None = None,
    hand_count: int | None = None,
    point_limit: int = 21,
    blessing_ids: List[str] | None = None,
) -> PublicOpponentView:
    h = list(hand or [])
    rem = list(remaining_deck or [])
    return PublicOpponentView(
        seat=seat,
        name=f"P{seat}",
        alive=True,
        hp_carrot=hp,
        hp_max=10,
        gold=5,
        point_limit=point_limit,
        extra_points=0,
        visible_score=visible_score,
        decision_done=decision_done,
        is_busted=is_busted,
        blessing_ids=list(blessing_ids or []),
        deck_total=deck_total if deck_total is not None else len(h) + len(rem),
        suit_counts={"黑桃": len(h) + len(rem)} if deck_known else {},
        hand_count=hand_count if hand_count is not None else len(h),
        deck_known=deck_known,
        top_enchant_known=top_enchant_known,
        hand=h,
        remaining_deck=rem if deck_known else [],
        discarded=[],
        next_card_enchantment=next_ench if top_enchant_known else None,
        blessing_params={},
        round_score_bonus=0,
    )


def test_ismcts_no_gui_ocr_imports():
    """子进程导入 sim.ismcts 后，PyQt6 / cv2 / rapidocr / vision / ui 均不得在 sys.modules 中。"""
    code = (
        "import sys; import sim.ismcts; "
        "bad = [m for m in list(sys.modules) if any(m == k or m.startswith(k + '.') "
        "for k in ('PyQt6', 'cv2', 'rapidocr', 'rapidocr_onnxruntime', 'vision', 'ui'))]; "
        "assert not bad, f'Forbidden modules imported: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_public_opponent_view_masks_and_turn_sync_no_leak():
    """验证硬核/休闲双模式显式掩码与 turn_sync 回合内零泄露。"""
    db = _load_db()
    cfg = SimRulesConfig(table_turn_mode="turn_sync", blessing_pool_mode="m2")
    env = WitchcraftBrawlEnv(cfg, db)
    env.reset(seed=2026)

    # 给 P1 顶牌加个显眼附术，方便校验 top_enchant_known 掩码
    p1 = env.state.players[1]
    if p1.remaining_deck:
        c0 = p1.remaining_deck[0]
        p1.remaining_deck[0] = Card(c0.rank, c0.suit, enchantment="gold")
    env._capture_turn_visible_snapshot()

    # 1. 旧 2 参调用向后兼容
    obs_compat = env.observe(0, "public")
    assert len(obs_compat.opponents) == 3

    # 2. 硬核模式（opponent_deck_known=True）暴露完整余牌与顶牌附术
    obs_hc = env.observe(0, mode="public", opponent_deck_known=True, opponent_top_enchant_known=True)
    ov1_hc = next(o for o in obs_hc.opponents if o.seat == 1)
    assert ov1_hc.deck_known is True
    assert ov1_hc.top_enchant_known is True
    assert len(ov1_hc.remaining_deck) == len(p1.remaining_deck)
    assert ov1_hc.next_card_enchantment == "gold"
    assert ov1_hc.suit_counts

    # 3. 休闲模式（全掩码）清空 remaining_deck/discarded/suit_counts/next_card_enchantment
    obs_cas = env.observe(0, mode="public", opponent_deck_known=False, opponent_top_enchant_known=False)
    ov1_cas = next(o for o in obs_cas.opponents if o.seat == 1)
    assert ov1_cas.deck_known is False
    assert ov1_cas.top_enchant_known is False
    assert ov1_cas.remaining_deck == []
    assert ov1_cas.discarded == []
    assert ov1_cas.suit_counts == {}
    assert ov1_cas.next_card_enchantment is None
    # 仍保留基础牌桌可见信息
    assert ov1_cas.deck_total == len(p1.deck_cards)
    assert ov1_cas.visible_score is not None
    assert ov1_cas.blessing_ids == list(p1.blessing_ids)

    # 4. turn_sync 回合内 P0 与 P1 暗选 DRAW 后，P2 决断前绝不泄露 P1 的未公开变化
    assert env.current_actor() == 0
    snap_before = env.observe(2, mode="public", opponent_deck_known=True)
    p1_before = next(o for o in snap_before.opponents if o.seat == 1)
    env.step(0, Action(ActionType.DRAW))
    assert env.current_actor() == 1
    env.step(1, Action(ActionType.DRAW))
    assert env.current_actor() == 2

    snap_after = env.observe(2, mode="public", opponent_deck_known=True)
    p1_after = next(o for o in snap_after.opponents if o.seat == 1)
    assert p1_after.hand == p1_before.hand
    assert p1_after.remaining_deck == p1_before.remaining_deck
    assert p1_after.visible_score == p1_before.visible_score
    assert p1_after.decision_done == p1_before.decision_done


def test_determinizer_enchantment_and_casual_consistency():
    """验证己方/对手顶牌附术条件洗牌 100% 精确，以及休闲模式先验余牌补全与 visible_score 一致。"""
    db = _load_db()
    cfg = SimRulesConfig(table_turn_mode="turn_sync")
    rng = random.Random(42)

    rem_self = [
        Card("2", Suit.SPADES, None),
        Card("5", Suit.HEARTS, "gold"),
        Card("8", Suit.CLUBS, "rewind"),
        Card("9", Suit.DIAMONDS, None),
        Card("K", Suit.SPADES, "gold"),
    ]
    rem_opp = [
        Card("3", Suit.CLUBS, None),
        Card("7", Suit.HEARTS, "kingdom"),
        Card("10", Suit.SPADES, "rewind"),
        Card("4", Suit.DIAMONDS, None),
    ]

    for expected_ench in ("gold", "rewind", None):
        opp1 = _make_opp(
            1,
            visible_score=10,
            hand=[Card("10", Suit.CLUBS)],
            remaining_deck=rem_opp,
            decision_done=False,
            deck_known=True,
            top_enchant_known=True,
            next_ench="kingdom",
        )
        opp2_cas = _make_opp(
            2,
            visible_score=14,
            hand=[],
            remaining_deck=[],
            decision_done=True,
            deck_known=False,
            top_enchant_known=False,
            next_ench=None,
            deck_total=10,
            hand_count=2,
        )
        obs = _make_base_obs(
            hand=[Card("6", Suit.SPADES)],
            remaining_deck=rem_self,
            current_score=6,
            next_ench=expected_ench,
            opponents=[opp1, opp2_cas],
            pending_choice=PendingChoice(kind="TABLE_REWIND", cards=[Card("9", Suit.HEARTS, "rewind")]),
        )

        for _ in range(50):
            sim_env = determinize_table_env(obs, cfg, db, rng)
            p0 = sim_env.state.players[0]
            p1 = sim_env.state.players[1]
            p2 = sim_env.state.players[2]

            assert p0.remaining_deck[0].enchantment == expected_ench
            assert p1.remaining_deck[0].enchantment == "kingdom"
            # 休闲模式对手按 deck_total - hand_count 补全余牌且保持 visible_score 精确一致
            assert len(p2.remaining_deck) == 8
            assert p2.current_raw_score() == 14
            # pending_choice 必须深拷贝隔离
            assert p0.pending_choice is not obs.pending_choice
            assert p0.pending_choice is not None and p0.pending_choice.kind == "TABLE_REWIND"


def test_ismcts_four_tactical_sanity_cases():
    """验证 4 项典型 4 人战术理智单测（sims=64，固定 seed）。"""
    db = _load_db()
    cfg = SimRulesConfig(table_turn_mode="sequential")
    ismcts_cfg = ISMCTSConfig(num_simulations=64)

    # 1. 全桌对手已停牌且己方已严格领先 -> 必选 STAND
    obs_win = _make_base_obs(
        hand=[Card("10", Suit.SPADES), Card("9", Suit.HEARTS)],
        remaining_deck=[Card("8", Suit.CLUBS), Card("9", Suit.DIAMONDS), Card("10", Suit.CLUBS)],
        current_score=19,
        next_ench=None,
        opponents=[
            _make_opp(1, visible_score=16, hand=[Card("10", Suit.DIAMONDS), Card("6", Suit.SPADES)], decision_done=True),
            _make_opp(2, visible_score=15, hand=[Card("8", Suit.HEARTS), Card("7", Suit.CLUBS)], decision_done=True),
            _make_opp(3, visible_score=0, hand=[], decision_done=True, is_busted=True),
        ],
    )
    bot = ISMCTSBot(db, config=cfg, ismcts_config=ismcts_cfg)
    act_win = bot.select_action(obs_win, [Action(ActionType.DRAW), Action(ActionType.STAND)], random.Random(11))
    assert act_win == Action(ActionType.STAND), f"Expected STAND, got {act_win}, stats={bot.last_result}"

    # 2. 余牌全为安全小牌且当前落后对手 -> 必选 DRAW
    obs_safe_draw = _make_base_obs(
        hand=[Card("6", Suit.SPADES), Card("5", Suit.HEARTS)],
        remaining_deck=[Card("2", Suit.CLUBS), Card("3", Suit.DIAMONDS), Card("4", Suit.CLUBS), Card("5", Suit.SPADES)],
        current_score=11,
        next_ench=None,
        opponents=[
            _make_opp(1, visible_score=18, hand=[Card("10", Suit.DIAMONDS), Card("8", Suit.SPADES)], decision_done=True),
            _make_opp(2, visible_score=17, hand=[Card("10", Suit.HEARTS), Card("7", Suit.CLUBS)], decision_done=True),
            _make_opp(3, visible_score=14, hand=[Card("7", Suit.SPADES), Card("7", Suit.DIAMONDS)], decision_done=True),
        ],
    )
    act_safe = bot.select_action(obs_safe_draw, [Action(ActionType.DRAW), Action(ActionType.STAND)], random.Random(12))
    assert act_safe == Action(ActionType.DRAW), f"Expected DRAW, got {act_safe}, stats={bot.last_result}"

    # 3. TABLE_REWIND 抽到必爆大牌（无暴君/挽歌）-> 必选 REWIND_DISCARD
    obs_rewind = _make_base_obs(
        hand=[Card("10", Suit.SPADES), Card("6", Suit.HEARTS)],
        remaining_deck=[Card("2", Suit.CLUBS), Card("3", Suit.DIAMONDS)],
        current_score=16,
        next_ench=None,
        pending_choice=PendingChoice(kind="TABLE_REWIND", cards=[Card("K", Suit.DIAMONDS, "rewind")]),
        opponents=[
            _make_opp(1, visible_score=15, hand=[Card("9", Suit.CLUBS), Card("6", Suit.SPADES)], decision_done=True),
            _make_opp(2, visible_score=14, hand=[Card("8", Suit.HEARTS), Card("6", Suit.CLUBS)], decision_done=True),
            _make_opp(3, visible_score=13, hand=[Card("7", Suit.SPADES), Card("6", Suit.DIAMONDS)], decision_done=True),
        ],
    )
    act_rw = bot.select_action(
        obs_rewind,
        [Action(ActionType.REWIND_KEEP), Action(ActionType.REWIND_DISCARD)],
        random.Random(13),
    )
    assert act_rw == Action(ActionType.REWIND_DISCARD), f"Expected REWIND_DISCARD, got {act_rw}, stats={bot.last_result}"

    # 4. 残血防死追分（剩 2 血、惩罚 2，落后已停牌 20 分对手，己方 12 分且余牌多为中牌）-> 必选 DRAW
    obs_lethal = _make_base_obs(
        hp=2,
        penalty=2,
        round_num=3,
        hand=[Card("7", Suit.SPADES), Card("5", Suit.HEARTS)],
        remaining_deck=[
            Card("6", Suit.CLUBS),
            Card("7", Suit.DIAMONDS),
            Card("8", Suit.CLUBS),
            Card("8", Suit.SPADES),
            Card("9", Suit.HEARTS),
            Card("10", Suit.DIAMONDS),
        ],
        current_score=12,
        next_ench=None,
        opponents=[
            _make_opp(1, visible_score=20, hand=[Card("10", Suit.DIAMONDS), Card("10", Suit.SPADES)], decision_done=True),
            _make_opp(2, visible_score=17, hand=[Card("10", Suit.HEARTS), Card("7", Suit.CLUBS)], decision_done=True),
            _make_opp(3, visible_score=16, hand=[Card("9", Suit.SPADES), Card("7", Suit.DIAMONDS)], decision_done=True),
        ],
    )
    act_lethal = bot.select_action(obs_lethal, [Action(ActionType.DRAW), Action(ActionType.STAND)], random.Random(14))
    assert act_lethal == Action(ActionType.DRAW), f"Expected lethal DRAW, got {act_lethal}, stats={bot.last_result}"


def test_ismcts_determinism_same_seed():
    """同 seed 跑两局 ISMCTSBot（sims=24），动作序列与终局名次必须 100% 一致。"""
    db = _load_db()
    cfg = SimRulesConfig(blessing_pool_mode="full51", table_turn_mode="turn_sync", shop_time_limit_enabled=True)

    def _run_trace(seed: int):
        env = WitchcraftBrawlEnv(cfg, db)
        bot = ISMCTSBot(db, config=cfg, ismcts_config=ISMCTSConfig(num_simulations=24), env=env)
        trace: List[tuple[int, str, Action]] = []

        class _Recorder:
            def select_action(self, obs, legal, rng):
                a = bot.select_action(obs, legal, rng)
                trace.append((obs.round_num, obs.phase, a))
                return a

        policies = [_Recorder(), HeuristicBot(db, env=env), HeuristicBot(db, env=env), HeuristicBot(db, env=env)]
        res = run_match(env, policies, seed=seed)
        return trace, res["rankings"], res["winner_seats"]

    t1, r1, w1 = _run_trace(777)
    t2, r2, w2 = _run_trace(777)
    assert t1 == t2
    assert r1 == r2
    assert w1 == w2


def test_ismcts_full51_integration_and_benchmarks():
    """4 人整局集成（硬核 + 休闲）、1v3 vs RandomBot（胜率>=65%且均名<1.6）、1v3 vs HeuristicBot 冒烟。"""
    db = _load_db()
    cfg = SimRulesConfig(
        blessing_pool_mode="full51",
        table_turn_mode="turn_sync",
        shop_time_limit_enabled=True,
    )
    env = WitchcraftBrawlEnv(cfg, db)

    # 1. 硬核与休闲模式各跑 1 局 full51 + turn_sync + shop_time_limit_enabled 整局验证
    hc_bot = ISMCTSBot(db, config=cfg, ismcts_config=ISMCTSConfig(num_simulations=24), env=env, casual_mode=False)
    res_hc = run_match(env, [hc_bot, RandomBot(), RandomBot(), RandomBot()], seed=301)
    assert res_hc["winner_seats"]

    cas_bot = ISMCTSBot(db, config=cfg, ismcts_config=ISMCTSConfig(num_simulations=24), env=env, casual_mode=True)
    res_cas = run_match(env, [cas_bot, RandomBot(), RandomBot(), RandomBot()], seed=302)
    assert res_cas["winner_seats"]

    # 2. ISMCTSBot(sims=32) 1v3 vs 3x RandomBot 跑 12 局
    rnd_bot = ISMCTSBot(db, config=cfg, ismcts_config=ISMCTSConfig(num_simulations=32), env=env)
    rnd_wins = 0
    rnd_rank_sum = 0
    t0 = time.perf_counter()
    for i in range(12):
        res = run_match(env, [rnd_bot, RandomBot(), RandomBot(), RandomBot()], seed=500 + i)
        rnd_rank_sum += res["rankings"][0]
        if 0 in res["winner_seats"]:
            rnd_wins += 1
    rnd_dt = time.perf_counter() - t0
    rnd_win_rate = rnd_wins / 12.0
    rnd_avg_rank = rnd_rank_sum / 12.0
    print(
        f"\n[M3-A vs 3x RandomBot] wins={rnd_wins}/12 ({rnd_win_rate*100:.1f}%), "
        f"avg_rank={rnd_avg_rank:.2f}, avg_ms={rnd_bot.total_table_ms/max(1,rnd_bot.table_decisions):.2f}ms, "
        f"elapsed={rnd_dt:.2f}s"
    )
    assert rnd_win_rate >= 0.65, f"Win rate {rnd_win_rate:.2f} < 0.65"
    assert rnd_avg_rank < 1.6, f"Avg rank {rnd_avg_rank:.2f} >= 1.6"

    # 3. ISMCTSBot(sims=32) 1v3 vs 3x HeuristicBot 跑 4 局冒烟对照赛
    h_bot = ISMCTSBot(db, config=cfg, ismcts_config=ISMCTSConfig(num_simulations=32), env=env)
    h_wins = 0
    h_rank_sum = 0
    t1 = time.perf_counter()
    for i in range(4):
        res = run_match(
            env,
            [h_bot, HeuristicBot(db, env=env), HeuristicBot(db, env=env), HeuristicBot(db, env=env)],
            seed=900 + i,
        )
        h_rank_sum += res["rankings"][0]
        if 0 in res["winner_seats"]:
            h_wins += 1
    h_dt = time.perf_counter() - t1
    h_avg_ms = h_bot.total_table_ms / max(1, h_bot.table_decisions)
    print(
        f"[M3-A vs 3x HeuristicBot] wins={h_wins}/4 ({h_wins/4*100:.1f}%), "
        f"avg_rank={h_rank_sum/4:.2f}, avg_ms={h_avg_ms:.2f}ms, elapsed={h_dt:.2f}s"
    )
    assert h_bot.table_decisions > 0
    assert h_avg_ms < 250.0, f"Decision time too slow: {h_avg_ms:.2f}ms"


def test_ismcts_earlier_seat_dread_limit_reveal_order():
    """验证 1 号先手位持有「忌惮」抽牌时，后手离爆牌差 9 点（12/21，余牌全 10）在 ISMCTS 中感知 +2 上限、0% 爆牌且果断抽牌。"""
    db = _load_db()
    cfg = SimRulesConfig(table_turn_mode="turn_sync", blessing_pool_mode="full51")
    # seat 0 是 1 号先手位，持有忌惮且当前仅 4/16（一定会抽牌 -> 全员本手上限 +2）
    opp0_dread = _make_opp(
        0,
        visible_score=4,
        point_limit=16,
        hand=[Card("4", Suit.CLUBS)],
        remaining_deck=[Card("3", Suit.HEARTS), Card("4", Suit.DIAMONDS), Card("5", Suit.SPADES)],
        decision_done=False,
        blessing_ids=["dread_limit"],
    )
    opp2_stand = _make_opp(
        2,
        visible_score=18,
        point_limit=21,
        hand=[Card("10", Suit.SPADES), Card("8", Suit.HEARTS)],
        decision_done=True,
    )
    opp3_bust = _make_opp(3, visible_score=0, point_limit=21, hand=[], decision_done=True, is_busted=True)
    # 己方 seat=1，当前 12/21（差 9 点爆），余牌全是 10 点；若不考虑 1 号忌惮先抽 +2 会 100% 误判为 22 爆牌
    obs_after_dread = PlayerObservation(
        seat=1,
        name="P1",
        round_num=2,
        turn_num=2,
        phase="TABLE",
        failure_penalty=2,
        alive=True,
        hp_carrot=6,
        hp_max=10,
        gold=5,
        base_point_limit=21,
        perm_extra_points=0,
        round_limit=21,
        round_extra_points=0,
        current_score=12,
        is_busted=False,
        decision_done=False,
        hand=[Card("7", Suit.SPADES), Card("5", Suit.HEARTS)],
        remaining_deck=[Card("10", Suit.CLUBS), Card("J", Suit.DIAMONDS), Card("Q", Suit.HEARTS)],
        opponents=[opp0_dread, opp2_stand, opp3_bust],
        start_player_seat=0,
    )
    bot = ISMCTSBot(db, config=cfg, ismcts_config=ISMCTSConfig(num_simulations=48))
    act = bot.select_action(obs_after_dread, [Action(ActionType.DRAW), Action(ActionType.STAND)], random.Random(2026))
    assert act == Action(ActionType.DRAW), f"Expected DRAW thanks to seat-0 dread_limit +2, got {act}, stats={bot.last_result}"
    assert bot.last_result is not None
    draw_stats = bot.last_result.action_stats[Action(ActionType.DRAW)]
    # 第 2 手 12+10=22 <= 21+2=23 稳不爆（仅后续树探索偶有再抽一手），故胜率极高、爆牌率远低于 100%
    assert draw_stats.win_rate >= 0.70, f"Expected high win_rate when seat-0 dread draws first, got {draw_stats}"
    assert draw_stats.bust_rate < 0.30, f"Expected low bust_rate when seat-0 dread draws first, got {draw_stats}"

    # 对照组：若改为自己(seat=1)当 1 号先手位，先于忌惮(seat=0)抽牌，12+10=22 > 21 必爆 -> 必须停牌且 DRAW 100% 爆
    obs_before_dread = replace(obs_after_dread, start_player_seat=1)
    act_before = bot.select_action(obs_before_dread, [Action(ActionType.DRAW), Action(ActionType.STAND)], random.Random(2026))
    assert act_before == Action(ActionType.STAND), f"Expected STAND when drawing before dread_limit, got {act_before}"
    assert bot.last_result is not None
    assert bot.last_result.action_stats[Action(ActionType.DRAW)].bust_rate == 1.0
