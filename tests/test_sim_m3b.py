from __future__ import annotations

from pathlib import Path
import random
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import Card, ShopItem, Suit
from core.shop_advisor import BlessingDB
from sim import (
    ACTION_DIM,
    FULL_IMPLEMENTED_BLESSINGS,
    STATE_DIM,
    ActorCriticNet,
    HeuristicBot,
    RLBot,
    SimRulesConfig,
    WitchcraftBrawlEnv,
    encode_action,
    encode_state,
    run_match,
)
from sim.rl_agent import RolloutSample
from sim.rl_features import (
    ACTION_TYPE_LIST,
    BLESSING_ID_LIST,
    BLESSING_ID_TO_IDX,
    OPPONENT_FEAT_DIM,
    _ACT_OFF_CARD,
    _ACT_OFF_CHANGE_EFF,
    _OPP_OFF_DECK_KNOWN,
    _OPP_OFF_TOP_ENCHANT_HOT,
    _OPP_OFF_TOP_ENCHANT_KNOWN,
    _STATE_OFF_BLESSINGS,
    _STATE_OFF_BOUND_SUITS,
    _STATE_OFF_HAND_EXTRA,
    _STATE_OFF_OPP_BLESSINGS,
    _STATE_OFF_OPPONENTS,
    _STATE_OFF_REM_DECK,
    _STATE_OFF_SELF_ONCE_USED,
    _STATE_OFF_SHOP_CTX,
    _STATE_OFF_TOP_COND,
    CARD_BLOCK_DIM,
    CHANGE_EFFECT_BLOCK_DIM,
    REMAINING_DECK_DIM,
    TOP_BACK_COND_DIM,
    encode_legal_actions,
)
from sim.rl_train import train_self_play
from sim.state import (
    Action,
    ActionType,
    PendingChoice,
    PlayerObservation,
    PublicOpponentView,
)

DB_PATH = ROOT / "data" / "blessings.json"


def _make_sample_obs(
    *,
    phase: str = "SHOP",
    blessing_ids: list[str] | None = None,
    pending_choice: PendingChoice | None = None,
    shop_items: list[ShopItem | None] | None = None,
    deck_known: bool = True,
    top_enchant_known: bool = True,
    opp_next_ench: str | None = "gold",
) -> PlayerObservation:
    deck = [
        Card("A", Suit.SPADES, "gold"),
        Card("7", Suit.HEARTS, "kingdom"),
        Card("10", Suit.DIAMONDS, "wild"),
        Card("K", Suit.CLUBS, "rewind"),
        Card("5", Suit.SPADES),
    ]
    hand = [Card("7", Suit.HEARTS), Card("8", Suit.CLUBS)]
    opps = [
        PublicOpponentView(
            seat=1,
            name="P1",
            alive=True,
            hp_carrot=8,
            hp_max=10,
            gold=5,
            point_limit=24,
            extra_points=2,
            visible_score=18,
            decision_done=False,
            is_busted=False,
            blessing_ids=["cluster_flush"],
            deck_total=12,
            hand_count=3,
            deck_known=deck_known,
            top_enchant_known=top_enchant_known,
            next_card_enchantment=opp_next_ench if top_enchant_known else None,
        ),
        PublicOpponentView(
            seat=2,
            name="P2",
            alive=True,
            hp_carrot=6,
            hp_max=10,
            gold=3,
            point_limit=21,
            extra_points=0,
            visible_score=15,
            decision_done=True,
            is_busted=False,
            blessing_ids=[],
            deck_total=10,
            hand_count=2,
            deck_known=deck_known,
            top_enchant_known=top_enchant_known,
            next_card_enchantment="rewind" if top_enchant_known else None,
        ),
        PublicOpponentView(
            seat=3,
            name="P3",
            alive=False,
            hp_carrot=0,
            hp_max=10,
            gold=0,
            point_limit=21,
            extra_points=0,
            visible_score=None,
            decision_done=True,
            is_busted=True,
            blessing_ids=[],
            deck_total=10,
            hand_count=0,
            deck_known=deck_known,
            top_enchant_known=top_enchant_known,
            next_card_enchantment=None,
        ),
    ]
    return PlayerObservation(
        seat=0,
        name="P0",
        round_num=3,
        turn_num=2,
        phase=phase,
        failure_penalty=2,
        alive=True,
        hp_carrot=9,
        hp_max=10,
        gold=8,
        base_point_limit=21,
        perm_extra_points=1,
        round_limit=24,
        round_extra_points=2,
        current_score=15,
        is_busted=False,
        decision_done=False,
        hand=hand,
        deck_cards=deck,
        remaining_deck=deck[:3],
        discarded=[],
        next_card_enchantment="kingdom",
        blessing_ids=list(blessing_ids or []),
        shop_items=list(shop_items or [None, None, None, None, None]),
        shop_locked=[False] * 5,
        shop_refresh_count=1,
        shop_refresh_cost=1,
        shop_time_remaining=75.0,
        pending_choice=pending_choice,
        opponents=opps,
    )


def test_zero_gui_ocr_torch_isolation() -> None:
    """子进程导入 RL 模块后，PyQt6/cv2/rapidocr/torch/vision/ui 均不得出现在 sys.modules。"""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "import sim; "
        "import sim.rl_features; "
        "import sim.rl_agent; "
        "import sim.rl_train; "
        "_ = (sim.STATE_DIM, sim.ACTION_DIM, sim.encode_state, sim.encode_action, "
        "sim.ActorCriticNet, sim.RLBot); "
        "banned = ('PyQt6', 'cv2', 'rapidocr', 'torch', 'vision', 'ui'); "
        "found = [m for m in sys.modules if any(m == b or m.startswith(b + '.') for b in banned)]; "
        "assert not found, f'Forbidden modules imported: {found}'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "OK" in proc.stdout


def test_feature_encoding_invariants_and_dropout() -> None:
    """验证 51 条祝福客观编码、定长无 NaN/Inf、Information Dropout 掩码位与全部 16 类动作。"""
    db = BlessingDB(DB_PATH)
    assert len(BLESSING_ID_LIST) == 55
    assert set(BLESSING_ID_LIST) == set(FULL_IMPLEMENTED_BLESSINGS)
    assert len(ACTION_TYPE_LIST) == 16

    # 1. 全 51 祝福 multi-hot 精确对应
    s_all = encode_state(_make_sample_obs(blessing_ids=list(BLESSING_ID_LIST)), db)
    assert s_all.shape == (STATE_DIM,)
    assert s_all.dtype == np.float32
    assert np.all(np.isfinite(s_all))
    b_slice = s_all[_STATE_OFF_BLESSINGS : _STATE_OFF_BLESSINGS + 55]
    assert np.all(b_slice == 1.0)
    assert int(np.sum(b_slice)) == 55

    # 2. Information Dropout 掩码位精确为 0.0
    obs_visible = _make_sample_obs(deck_known=True, top_enchant_known=True, opp_next_ench="gold")
    obs_masked = _make_sample_obs(deck_known=False, top_enchant_known=False, opp_next_ench="gold")
    s_vis = encode_state(obs_visible, db)
    s_msk = encode_state(obs_masked, db)
    for i in range(3):
        base = _STATE_OFF_OPPONENTS + i * OPPONENT_FEAT_DIM
        assert s_vis[base + _OPP_OFF_DECK_KNOWN] == 1.0
        assert s_vis[base + _OPP_OFF_TOP_ENCHANT_KNOWN] == 1.0
        assert s_msk[base + _OPP_OFF_DECK_KNOWN] == 0.0
        assert s_msk[base + _OPP_OFF_TOP_ENCHANT_KNOWN] == 0.0
        assert np.all(s_msk[base + _OPP_OFF_TOP_ENCHANT_HOT : base + _OPP_OFF_TOP_ENCHANT_HOT + 5] == 0.0)
    # 至少第 0 个对手可见顶牌附术非全 0
    b0 = _STATE_OFF_OPPONENTS
    assert np.sum(s_vis[b0 + _OPP_OFF_TOP_ENCHANT_HOT : b0 + _OPP_OFF_TOP_ENCHANT_HOT + 5]) == 1.0

    # 3. 覆盖全部 16 种 ActionType
    b_name = db.by_id[BLESSING_ID_LIST[0]]["name"]
    shop_items = [
        ShopItem(0, b_name, "", price=3, discount_pct=50, is_locked=True),
        ShopItem(1, "大牌牌包", "随机查看3张大牌", price=1, discount_pct=0, is_locked=False),
        ShopItem(2, "附术变化", "赋予附术", price=2, discount_pct=0, is_locked=False),
        ShopItem(3, "红桃牌包", "随机查看3张红桃牌", price=1, discount_pct=0, is_locked=False),
        ShopItem(4, "花色变化", "改变花色", price=2, discount_pct=0, is_locked=False),
    ]
    obs_shop = _make_sample_obs(phase="SHOP", shop_items=shop_items)
    v_buy_b = encode_action(obs_shop, Action(ActionType.BUY_SLOT, 0), db)
    v_buy_p = encode_action(obs_shop, Action(ActionType.BUY_SLOT, 1), db)
    v_buy_c = encode_action(obs_shop, Action(ActionType.BUY_SLOT, 2), db)
    v_lock = encode_action(obs_shop, Action(ActionType.TOGGLE_LOCK, 0), db)
    assert not np.allclose(v_buy_b, v_buy_p)
    assert not np.allclose(v_buy_p, v_buy_c)
    assert not np.allclose(v_buy_b, v_lock)

    pc_cards = PendingChoice(
        kind="SHOP_PACK",
        cards=[Card("7", Suit.SPADES, "gold"), Card("Q", Suit.HEARTS, "wild")],
    )
    obs_cards = _make_sample_obs(phase="SHOP", pending_choice=pc_cards)
    pc_eff = PendingChoice(
        kind="SHOP_CHANGE_EFFECT",
        cards=[Card("7", Suit.SPADES)],
        meta={
            "effects": [
                ("rank", "A", "点数变为 A"),
                ("suit", "hearts", "变♥红桃"),
                ("enchant", "gold", "附术·黄金"),
                ("delete", "", "删除该卡牌"),
            ]
        },
    )
    obs_eff = _make_sample_obs(phase="SHOP", pending_choice=pc_eff)
    pc_rew = PendingChoice(kind="TABLE_REWIND", cards=[Card("9", Suit.DIAMONDS, "rewind")])
    obs_rew = _make_sample_obs(phase="TABLE", pending_choice=pc_rew)

    all_cases = [
        (obs_rew, Action(ActionType.DRAW)),
        (obs_rew, Action(ActionType.STAND)),
        (obs_rew, Action(ActionType.REWIND_KEEP)),
        (obs_rew, Action(ActionType.REWIND_DISCARD)),
        (obs_cards, Action(ActionType.ENLIST_PICK, 0)),
        (obs_shop, Action(ActionType.BUY_SLOT, 0)),
        (obs_shop, Action(ActionType.TOGGLE_LOCK, 0)),
        (obs_shop, Action(ActionType.REFRESH)),
        (obs_shop, Action(ActionType.FINISH_SHOP)),
        (obs_cards, Action(ActionType.PACK_PICK, 1)),
        (obs_cards, Action(ActionType.PACK_SKIP)),
        (obs_cards, Action(ActionType.SELECT_CARD, 0)),
        (obs_cards, Action(ActionType.SELECT_CARD_SKIP)),
        (obs_eff, Action(ActionType.CHANGE_EFFECT_PICK, 0)),
        (obs_eff, Action(ActionType.CHANGE_EFFECT_SKIP)),
        (obs_shop, Action(ActionType.CHOOSE_SUIT, 1)),
    ]
    seen_kinds = {act.kind for _o, act in all_cases}
    assert seen_kinds == set(ACTION_TYPE_LIST)

    for obs_case, act in all_cases:
        av = encode_action(obs_case, act, db)
        assert av.shape == (ACTION_DIM,)
        assert av.dtype == np.float32
        assert np.all(np.isfinite(av))

    # 4 种变化效果编码彼此区分
    eff_vecs = [
        encode_action(obs_eff, Action(ActionType.CHANGE_EFFECT_PICK, i), db)
        for i in range(4)
    ]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.allclose(eff_vecs[i], eff_vecs[j])

    # 确认单个祝福编码确实点亮对应 BLESSING_ID_TO_IDX 位
    first_bid = BLESSING_ID_LIST[0]
    s_one = encode_state(_make_sample_obs(blessing_ids=[first_bid]), db)
    assert s_one[_STATE_OFF_BLESSINGS + BLESSING_ID_TO_IDX[first_bid]] == 1.0
    assert int(np.sum(s_one[_STATE_OFF_BLESSINGS : _STATE_OFF_BLESSINGS + 55])) == 1

    # 4. 验证变化卡 SELECT_CARD 高 deck_idx 解析、同屏 4 效果联合编码、二阶段带回目标牌、绑定花色与商店货架上下文
    big_deck = [
        Card("2", Suit.SPADES),
        Card("3", Suit.SPADES),
        Card("4", Suit.HEARTS),
        Card("5", Suit.HEARTS),
        Card("6", Suit.DIAMONDS),
        Card("7", Suit.DIAMONDS),
        Card("8", Suit.CLUBS),
        Card("9", Suit.CLUBS),
        Card("10", Suit.SPADES),
        Card("K", Suit.HEARTS, "gold"),
    ]
    pc_target = PendingChoice(
        kind="SHOP_TARGET",
        cards=[big_deck[0], big_deck[5], big_deck[9]],
        meta={
            "change_title": "随机变化",
            "deck_indices": [0, 5, 9],
            "effects": [
                ("rank", "7", "点数变为 7"),
                ("delete", "", "删除该卡牌"),
            ],
        },
    )
    obs_target = _make_sample_obs(phase="SHOP", pending_choice=pc_target, shop_items=shop_items)
    obs_target.deck_cards = big_deck
    obs_target.blessing_params = {"grow_strong_suit": "hearts"}

    s_t = encode_state(obs_target, db)
    assert s_t[_STATE_OFF_BOUND_SUITS + 1] == 1.0  # hearts index = 1
    assert s_t[_STATE_OFF_SHOP_CTX + 0] == 1.0     # 5/5 non-empty
    assert abs(float(s_t[_STATE_OFF_SHOP_CTX + 1]) - 0.2) < 1e-6  # 1/5 locked

    v_sel_0 = encode_action(obs_target, Action(ActionType.SELECT_CARD, 0), db)
    v_sel_9 = encode_action(obs_target, Action(ActionType.SELECT_CARD, 9), db)
    assert np.sum(v_sel_9[_ACT_OFF_CARD : _ACT_OFF_CARD + CARD_BLOCK_DIM]) > 0.0
    assert not np.allclose(
        v_sel_0[_ACT_OFF_CARD : _ACT_OFF_CARD + CARD_BLOCK_DIM],
        v_sel_9[_ACT_OFF_CARD : _ACT_OFF_CARD + CARD_BLOCK_DIM],
    )
    assert np.sum(v_sel_9[_ACT_OFF_CHANGE_EFF : _ACT_OFF_CHANGE_EFF + CHANGE_EFFECT_BLOCK_DIM]) > 0.0

    # 二阶段 CHANGE_EFFECT_PICK / SKIP 必须同时携带已选目标牌特征
    v_eff_0 = encode_action(obs_eff, Action(ActionType.CHANGE_EFFECT_PICK, 0), db)
    v_eff_skip = encode_action(obs_eff, Action(ActionType.CHANGE_EFFECT_SKIP), db)
    assert np.sum(v_eff_0[_ACT_OFF_CARD : _ACT_OFF_CARD + CARD_BLOCK_DIM]) > 0.0
    assert np.allclose(
        v_eff_0[_ACT_OFF_CARD : _ACT_OFF_CARD + CARD_BLOCK_DIM],
        v_eff_skip[_ACT_OFF_CARD : _ACT_OFF_CARD + CARD_BLOCK_DIM],
    )

    # 5. 验证全流派客观尾维（剩余牌库、顶背条件分布、手牌多彩附术/软A、本轮防爆已用、对手祝福分布）
    obs_tbl = _make_sample_obs(phase="TABLE")
    obs_tbl.hand = [Card("A", Suit.HEARTS, "wild"), Card("5", Suit.SPADES)]
    obs_tbl.remaining_deck = [Card("7", Suit.HEARTS, "kingdom"), Card("9", Suit.CLUBS)]
    obs_tbl.next_card_enchantment = "kingdom"
    obs_tbl.once_per_round_used = ["revive_buff", "fate_knot"]
    s_tbl = encode_state(obs_tbl, db)
    assert np.sum(s_tbl[_STATE_OFF_REM_DECK : _STATE_OFF_REM_DECK + REMAINING_DECK_DIM]) > 0.0
    assert np.sum(s_tbl[_STATE_OFF_TOP_COND : _STATE_OFF_TOP_COND + TOP_BACK_COND_DIM]) > 0.0
    # 手牌 wild 附术与软 A=1/4 必须点亮
    assert s_tbl[_STATE_OFF_HAND_EXTRA + 2] > 0.0  # wild index = 2
    assert abs(float(s_tbl[_STATE_OFF_HAND_EXTRA + 4]) - 0.25) < 1e-6
    assert s_tbl[_STATE_OFF_SELF_ONCE_USED + 0] == 1.0  # revive_buff
    assert s_tbl[_STATE_OFF_SELF_ONCE_USED + 3] == 1.0  # fate_knot
    assert s_tbl[_STATE_OFF_OPP_BLESSINGS + BLESSING_ID_TO_IDX["cluster_flush"]] > 0.0


def test_set_ctx_grad_check_context_sensitivity_and_value_ismcts(tmp_path: Path) -> None:
    """验证 Set-Context Actor 精确反传(<1e-3)、同屏动作互感知、.npz 存取及 V(s) 驱动 ISMCTS。"""
    rng = np.random.default_rng(77)
    net = ActorCriticNet(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        h1=16,
        h2=12,
        seed=5,
        scope="full",
        arch_type="set_ctx",
    )

    # 1. 同屏上下文感知：改动动作 1 的特征应影响动作 0 的输出 logit
    s = rng.standard_normal(STATE_DIM) * 0.4
    a1 = rng.standard_normal((3, ACTION_DIM)) * 0.4
    a2 = a1.copy()
    a2[1] += 1.5
    l1 = net.action_logits(s, a1)
    l2 = net.action_logits(s, a2)
    assert abs(float(l1[0] - l2[0])) > 1e-5

    # 2. Set-Context 数值梯度检验 < 1e-3
    samples: list[RolloutSample] = []
    for k, adv, ret in [(2, 1.1, 0.7), (4, -0.8, -0.5)]:
        sv = rng.standard_normal(STATE_DIM) * 0.4
        av = rng.standard_normal((k, ACTION_DIM)) * 0.4
        _p, lp, _lg, _v = net.policy_and_value(sv, av)
        samples.append(
            RolloutSample(
                state_vec=sv,
                legal_action_vecs=av,
                chosen_idx=k - 1,
                old_logp=float(lp[k - 1]),
                advantage=adv,
                return_val=ret,
            )
        )
    max_err = net.numerical_grad_check(
        samples, clip_eps=0.2, vf_coef=0.5, ent_coef=0.02, eps=1e-6, max_coords_per_tensor=8, seed=13
    )
    assert max_err < 1e-3, f"set_ctx grad check failed: {max_err}"

    # 3. .npz 持久化与加载一致
    p = tmp_path / "set_ctx_full.npz"
    net.save(p)
    loaded = ActorCriticNet.load(p)
    assert loaded.arch_type == "set_ctx" and loaded.scope == "full"
    assert float(np.max(np.abs(net.action_logits(s, a1) - loaded.action_logits(s, a1)))) < 1e-6

    # 4. scope="full" + table_backend="ismcts" 启用 V(s) 叶节点评估并完局
    db = BlessingDB(DB_PATH)
    cfg = SimRulesConfig(blessing_pool_mode="full51", table_turn_mode="turn_sync")
    env = WitchcraftBrawlEnv(cfg, db)
    policies = {
        0: RLBot(loaded, db, scope="full", table_backend="ismcts", env=env, ismcts_sims=8, deterministic=True),
        1: HeuristicBot(db, env=env),
        2: HeuristicBot(db, env=env),
        3: HeuristicBot(db, env=env),
    }
    res = run_match(env, policies, seed=2026)
    assert len(res["winner_seats"]) >= 1


def test_actor_critic_numerical_gradient_check() -> None:
    """用中心有限差分验证 Actor 与 Critic 解析反向传播最大相对误差 < 1e-3。"""
    rng = np.random.default_rng(123)
    net = ActorCriticNet(state_dim=STATE_DIM, action_dim=ACTION_DIM, h1=16, h2=12, seed=7)

    samples: list[RolloutSample] = []
    for k, adv, ret, lp_bias in [(2, 1.2, 0.8, 0.0), (3, -0.9, -0.4, 0.05), (5, 0.6, 0.3, -0.35)]:
        s = rng.standard_normal(STATE_DIM) * 0.5
        a = rng.standard_normal((k, ACTION_DIM)) * 0.5
        _probs, logp, _logits, _v = net.policy_and_value(s, a)
        c_idx = 0 if k == 2 else (k - 1)
        samples.append(
            RolloutSample(
                state_vec=s,
                legal_action_vecs=a,
                chosen_idx=c_idx,
                old_logp=float(logp[c_idx]) + lp_bias,
                advantage=adv,
                return_val=ret,
            )
        )

    max_err = net.numerical_grad_check(
        samples,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.02,
        eps=1e-6,
        max_coords_per_tensor=10,
        seed=99,
    )
    assert max_err < 1e-3, f"Numerical gradient check failed: max_rel_err={max_err}"


def test_masked_ppo_update_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """验证 Masked PPO 更新提升高优势动作概率且 .npz 存档加载误差 < 1e-6。"""
    rng = np.random.default_rng(2026)
    net = ActorCriticNet(state_dim=STATE_DIM, action_dim=ACTION_DIM, h1=32, h2=16, seed=11)

    s_pos = rng.standard_normal(STATE_DIM) * 0.3
    a_pair = np.zeros((2, ACTION_DIM), dtype=np.float64)
    a_pair[0, 0] = 1.0
    a_pair[1, 1] = 1.0

    probs_before, logp_before, _logits_before, _v_before = net.policy_and_value(s_pos, a_pair)
    batch = [
        RolloutSample(
            state_vec=s_pos,
            legal_action_vecs=a_pair,
            chosen_idx=0,
            old_logp=float(logp_before[0]),
            advantage=1.0,
            return_val=1.0,
        ),
        RolloutSample(
            state_vec=s_pos,
            legal_action_vecs=a_pair,
            chosen_idx=1,
            old_logp=float(logp_before[1]),
            advantage=-1.0,
            return_val=-0.9,
        ),
    ]

    metrics = net.ppo_update(
        batch,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.005,
        epochs=6,
        minibatch_size=2,
        lr=5e-3,
        seed=1,
    )
    for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac"):
        assert key in metrics
        assert np.isfinite(metrics[key]), f"Non-finite metric {key}={metrics[key]}"

    probs_after, _lp_after, logits_after, val_after = net.policy_and_value(s_pos, a_pair)
    assert probs_after[0] > probs_before[0]

    net.scope = "shop"
    net.step_count = 42
    net.iters = 3
    net.extra_meta["note"] = "roundtrip"
    ckpt = tmp_path / "m3b_ckpt.npz"
    net.save(ckpt)
    loaded = ActorCriticNet.load(ckpt)
    assert loaded.scope == "shop"
    assert loaded.step_count == 42
    assert loaded.iters == 3
    assert loaded.extra_meta.get("note") == "roundtrip"

    logits_loaded = loaded.action_logits(s_pos, a_pair)
    val_loaded = loaded.value(s_pos)
    assert float(np.max(np.abs(logits_after - logits_loaded))) < 1e-6
    assert abs(val_after - val_loaded) < 1e-6


def test_end_to_end_self_play_and_rlbot_matches(tmp_path: Path) -> None:
    """端到端小型自博弈闭环 + RLBot (shop/full, heuristic/ismcts, casual/hardcore) 对局与确定性校验。"""
    db = BlessingDB(DB_PATH)
    ckpt = tmp_path / "m3b_test.npz"

    res_shop = train_self_play(
        iters=2,
        episodes_per_iter=4,
        workers=1,
        scope="shop",
        table_backend="fast",
        blessing_pool_mode="full51",
        table_turn_mode="turn_sync",
        shop_time_limit_enabled=True,
        seed=7,
        h1=32,
        h2=16,
        epochs=2,
        minibatch_size=64,
        eval_matches=0,
        out_path=ckpt,
        verbose=False,
    )
    assert ckpt.exists()
    assert res_shop["total_steps"] > 0
    assert len(res_shop["history"]) == 2
    for rec in res_shop["history"]:
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac"):
            assert np.isfinite(rec[key])

    loaded_net = ActorCriticNet.load(ckpt)
    cfg = SimRulesConfig(
        blessing_pool_mode="full51",
        table_turn_mode="turn_sync",
        shop_time_limit_enabled=True,
    )

    # 同 seed 确定性复现（table_backend="heuristic"）
    def _play_with_backend(backend: str, casual: bool, match_seed: int) -> dict:
        env = WitchcraftBrawlEnv(cfg, db)
        policies = {
            0: RLBot(
                loaded_net,
                db,
                scope="shop",
                table_backend=backend,
                env=env,
                ismcts_sims=8,
                deterministic=True,
                casual_mode=casual,
            ),
            1: HeuristicBot(db, env=env),
            2: HeuristicBot(db, env=env),
            3: HeuristicBot(db, env=env),
        }
        return run_match(env, policies, seed=match_seed)

    r1 = _play_with_backend("heuristic", casual=False, match_seed=321)
    r2 = _play_with_backend("heuristic", casual=False, match_seed=321)
    assert r1["rankings"] == r2["rankings"]
    assert r1["winner_seats"] == r2["winner_seats"]
    assert r1["rounds"] == r2["rounds"]

    # casual_mode=True + heuristic 与 ismcts 后端均可无报错完局
    r_cas = _play_with_backend("heuristic", casual=True, match_seed=322)
    assert len(r_cas["winner_seats"]) >= 1
    r_ismcts = _play_with_backend("ismcts", casual=True, match_seed=323)
    assert len(r_ismcts["winner_seats"]) >= 1

    # scope="full" 全自主模式端到端 1 轮自博弈 + 整局对战
    res_full = train_self_play(
        iters=1,
        episodes_per_iter=2,
        workers=1,
        scope="full",
        blessing_pool_mode="full51",
        table_turn_mode="turn_sync",
        shop_time_limit_enabled=True,
        seed=19,
        h1=32,
        h2=16,
        epochs=1,
        minibatch_size=64,
        eval_matches=0,
        out_path=None,
        verbose=False,
    )
    assert res_full["total_steps"] > 0
    full_net = res_full["net"]
    env_full = WitchcraftBrawlEnv(cfg, db)
    policies_full = {
        s: RLBot(
            full_net,
            db,
            scope="full",
            deterministic=True,
            casual_mode=(s % 2 == 1),
        )
        for s in range(4)
    }
    r_full = run_match(env_full, policies_full, seed=555)
    assert len(r_full["winner_seats"]) >= 1
    assert set(r_full["rankings"].keys()) == {0, 1, 2, 3}
