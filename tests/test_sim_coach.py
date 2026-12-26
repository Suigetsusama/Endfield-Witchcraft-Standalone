from __future__ import annotations

import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import random
import subprocess
import sys

from PyQt6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import Card, ShopItem, Suit
from core.shop_advisor import BlessingDB
from sim import (
    Action,
    ActionType,
    ActorCriticNet,
    CoachActionOption,
    CoachAdvice,
    PendingChoice,
    SimRulesConfig,
    WitchcraftBrawlEnv,
    WitchcraftGoCoach,
    format_action_cn,
)
from ui.sim_playground import SimPlaygroundWindow

BLESSINGS_PATH = ROOT / "data" / "blessings.json"


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_env(seed: int = 2026, pool: str = "full51") -> tuple[WitchcraftBrawlEnv, BlessingDB]:
    db = BlessingDB(BLESSINGS_PATH)
    cfg = SimRulesConfig(table_turn_mode="sequential", blessing_pool_mode=pool)
    env = WitchcraftBrawlEnv(cfg, db)
    env.reset(seed)
    return env, db


def _advance_to_shop(env: WitchcraftBrawlEnv) -> None:
    rng = random.Random(1234)
    guard = 0
    while env.state.phase == "TABLE" and not env.state.done and guard < 200:
        guard += 1
        actor = env.current_actor()
        assert actor is not None
        legal = env.legal_actions(actor)
        if Action(ActionType.REWIND_DISCARD) in legal:
            act = Action(ActionType.REWIND_DISCARD)
        elif Action(ActionType.STAND) in legal:
            act = Action(ActionType.STAND)
        else:
            act = legal[0]
        env.step(actor, act)
    assert env.state.phase == "SHOP"


def test_coach_zero_gui_ocr_isolation() -> None:
    """1. 子进程导入 sim.coach 确认零 PyQt6/cv2/rapidocr/vision/ui 依赖。"""
    code = (
        "import sys; "
        "import sim; "
        "import sim.coach; "
        "from sim import WitchcraftGoCoach, CoachAdvice, CoachActionOption, format_action_cn; "
        "forbidden = ['PyQt6', 'cv2', 'rapidocr', 'rapidocr_onnxruntime', 'vision', 'ui']; "
        "hits = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not hits, f'Forbidden modules imported: {hits}'; "
        "print('COACH_ISOLATION_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "COACH_ISOLATION_OK" in proc.stdout


def test_coach_all_seven_stages_and_fallback() -> None:
    """2. 覆盖全部 7 种操作/子选择场景与空动作/无权重回退。"""
    env, db = _make_env(seed=2026)
    net = ActorCriticNet(h1=16, h2=8, seed=42, scope="shop")
    coach = WitchcraftGoCoach(
        db=db,
        config=env.config,
        net=net,
        model_name="tmp_test_shop.npz",
        ismcts_sims=24,
    )
    rng = random.Random(99)

    # (0) 空动作安全返回
    obs0 = env.observe(0)
    empty_adv = coach.advise(obs0, [], rng=rng)
    assert isinstance(empty_adv, CoachAdvice)
    assert empty_adv.options == []
    assert "无可操作" in empty_adv.headline

    # (1) TABLE 主决策 (DRAW / STAND)
    legal_main = env.legal_actions(0)
    assert Action(ActionType.DRAW) in legal_main and Action(ActionType.STAND) in legal_main
    adv_table = coach.advise(obs0, legal_main, rng=rng)
    assert adv_table.stage_label == "牌桌决断"
    assert "tmp_test_shop" in adv_table.engine_label
    assert len(adv_table.options) == 2
    assert all(isinstance(o, CoachActionOption) for o in adv_table.options)
    assert all(o.win_rate is not None and 0.0 <= o.win_rate <= 1.0 for o in adv_table.options)
    assert all(o.bust_rate is not None and 0.0 <= o.bust_rate <= 1.0 for o in adv_table.options)
    assert sum(o.visits for o in adv_table.options) > 0
    assert abs(sum(o.prob for o in adv_table.options) - 1.0) <= 1e-4
    assert adv_table.elapsed_ms >= 0.0

    # (2) TABLE_REWIND（必爆回溯牌 -> 推荐 REWIND_DISCARD）
    p0 = env.state.players[0]
    p0.hand = [Card("10", Suit.SPADES), Card("8", Suit.CLUBS)]  # 18 点
    p0.round_limit = 21
    p0.pending_choice = PendingChoice(
        kind="TABLE_REWIND",
        cards=[Card("10", Suit.HEARTS, enchantment="rewind")],  # 保留必爆 28 > 21
        meta={},
    )
    obs_rewind = env.observe(0)
    legal_rewind = env.legal_actions(0)
    assert set(legal_rewind) == {Action(ActionType.REWIND_KEEP), Action(ActionType.REWIND_DISCARD)}
    adv_rewind = coach.advise(obs_rewind, legal_rewind, rng=random.Random(7))
    assert adv_rewind.stage_label == "回溯抉择"
    assert adv_rewind.options[0].action == Action(ActionType.REWIND_DISCARD)
    assert adv_rewind.options[0].label == "弃置回溯牌"
    assert adv_rewind.options[0].win_rate is not None
    assert adv_rewind.options[0].bust_rate is not None
    assert adv_rewind.options[0].visits > 0

    # (3) TABLE_ENLIST（入伍检查 3 选 1）
    p0.hand = [Card("5", Suit.SPADES)]
    enlist_cards = [
        Card("10", Suit.HEARTS, enchantment="gold"),
        Card("6", Suit.DIAMONDS),
        Card("A", Suit.CLUBS),
    ]
    p0.pending_choice = PendingChoice(kind="TABLE_ENLIST", cards=enlist_cards, meta={})
    obs_enlist = env.observe(0)
    legal_enlist = env.legal_actions(0)
    assert len(legal_enlist) == 3
    adv_enlist = coach.advise(obs_enlist, legal_enlist, rng=random.Random(13))
    assert adv_enlist.stage_label == "入伍检查"
    assert len(adv_enlist.options) == 3
    labels_enlist = {o.label for o in adv_enlist.options}
    assert "选牌 ♥10[黄金]" in labels_enlist
    assert "选牌 ♦6" in labels_enlist
    assert "选牌 ♣A" in labels_enlist
    assert all(o.win_rate is not None and o.bust_rate is not None for o in adv_enlist.options)
    assert sum(o.visits for o in adv_enlist.options) > 0

    # 清除临时 pending 并推进到 SHOP
    p0.pending_choice = None
    _advance_to_shop(env)
    p0 = env.state.players[0]
    p0.gold = 30

    # (4) SHOP 主货架（RL 权重）
    obs_shop = env.observe(0)
    legal_shop = env.legal_actions(0)
    assert len(legal_shop) >= 2
    adv_shop = coach.advise(obs_shop, legal_shop, rng=rng)
    assert adv_shop.stage_label == "巫术商店"
    assert adv_shop.state_value is not None and math.isfinite(adv_shop.state_value)
    assert len(adv_shop.options) == len(legal_shop)
    assert abs(sum(o.prob for o in adv_shop.options) - 1.0) <= 1e-4
    assert all(o.label.strip() for o in adv_shop.options)
    assert any("V(s)=" in line for line in adv_shop.detail_lines)

    # 无 RL 权重回退 HeuristicBot
    coach_no_rl = WitchcraftGoCoach(db=db, config=env.config, net=None, ismcts_sims=16)
    adv_fb = coach_no_rl.advise(obs_shop, legal_shop, rng=rng)
    assert adv_fb.engine_label == "巫术乱斗Go (ISMCTS)"
    assert adv_fb.state_value is None
    assert "未加载 RL 权重，已回退规则建议" in adv_fb.compact_bar_text
    assert any("未加载 RL 权重，已回退规则建议" in line for line in adv_fb.detail_lines)

    # (5) SHOP_PACK（开卡包 3 选 1 + 跳过）
    pack_cards = [
        Card("K", Suit.SPADES, enchantment="kingdom"),
        Card("9", Suit.HEARTS),
        Card("7", Suit.CLUBS, enchantment="gold"),
    ]
    p0.pending_choice = PendingChoice(
        kind="SHOP_PACK",
        cards=pack_cards,
        meta={"pack_title": "大牌牌包"},
    )
    obs_pack = env.observe(0)
    legal_pack = env.legal_actions(0)
    assert len(legal_pack) == 4
    adv_pack = coach.advise(obs_pack, legal_pack, rng=rng)
    assert adv_pack.stage_label == "开卡包 3选1"
    assert len(adv_pack.options) == 4
    assert abs(sum(o.prob for o in adv_pack.options) - 1.0) <= 1e-4
    pack_labels = {o.label for o in adv_pack.options}
    assert pack_labels == {"收入 ♠K[王国]", "收入 ♥9", "收入 ♣7[黄金]", "跳过卡包"}

    # (6a) SHOP_TARGET（变化卡 7 选 1 + 放弃）
    sample_indices = list(range(min(7, len(p0.deck_cards))))
    sample_cards = [p0.deck_cards[i] for i in sample_indices]
    p0.pending_choice = PendingChoice(
        kind="SHOP_TARGET",
        cards=sample_cards,
        meta={
            "change_title": "花色变化",
            "deck_indices": sample_indices,
            "effects": [
                ("suit", "spades", "变♠黑桃"),
                ("suit", "hearts", "变♥红桃"),
                ("suit", "diamonds", "变♦方块"),
                ("suit", "clubs", "变♣梅花"),
            ],
        },
    )
    obs_target = env.observe(0)
    legal_target = env.legal_actions(0)
    assert len(legal_target) == len(sample_indices) + 1
    adv_target = coach.advise(obs_target, legal_target, rng=rng)
    assert adv_target.stage_label == "变化卡·选牌"
    assert len(adv_target.options) == len(legal_target)
    assert abs(sum(o.prob for o in adv_target.options) - 1.0) <= 1e-4
    assert any(o.label == "放弃变化" for o in adv_target.options)
    assert sum(1 for o in adv_target.options if o.label.startswith("选目标牌 ")) == len(sample_indices)

    # (6b) SHOP_CHANGE_EFFECT（4 选 1 + 放弃）
    p0.pending_choice = PendingChoice(
        kind="SHOP_CHANGE_EFFECT",
        cards=[p0.deck_cards[0]],
        meta={
            "change_title": "花色变化",
            "deck_index": 0,
            "effects": [
                ("suit", "spades", "变♠黑桃"),
                ("suit", "hearts", "变♥红桃"),
                ("suit", "diamonds", "变♦方块"),
                ("suit", "clubs", "变♣梅花"),
            ],
        },
    )
    obs_eff = env.observe(0)
    legal_eff = env.legal_actions(0)
    assert len(legal_eff) == 5
    adv_eff = coach.advise(obs_eff, legal_eff, rng=rng)
    assert adv_eff.stage_label == "变化卡·选效果"
    assert len(adv_eff.options) == 5
    assert abs(sum(o.prob for o in adv_eff.options) - 1.0) <= 1e-4
    eff_labels = {o.label for o in adv_eff.options}
    assert eff_labels == {
        "应用效果：变♠黑桃",
        "应用效果：变♥红桃",
        "应用效果：变♦方块",
        "应用效果：变♣梅花",
        "放弃变化",
    }

    # (7) SHOP_CHOOSE_SUIT（选花色 4 选 1）
    p0.pending_choice = PendingChoice(
        kind="SHOP_CHOOSE_SUIT",
        cards=[],
        meta={"blessing_id": "morph_suit", "blessing_name": "变形"},
    )
    obs_suit = env.observe(0)
    legal_suit = env.legal_actions(0)
    assert len(legal_suit) == 4
    adv_suit = coach.advise(obs_suit, legal_suit, rng=rng)
    assert adv_suit.stage_label == "选主花色"
    assert len(adv_suit.options) == 4
    assert abs(sum(o.prob for o in adv_suit.options) - 1.0) <= 1e-4
    suit_labels = {o.label for o in adv_suit.options}
    assert suit_labels == {
        "选花色：♠黑桃",
        "选花色：♥红桃",
        "选花色：♦方块",
        "选花色：♣梅花",
    }
    # 校验 format_action_cn 兜底不会抛异常
    assert "选目标牌" in format_action_cn(obs_suit, Action(ActionType.SELECT_CARD, 999), db)


def test_playground_coach_ui_integration_and_all_popups(tmp_path: Path) -> None:
    """3. PyQt6 offscreen 集成测试：开关、权重联动与全部商店子选择弹窗实时刷新。"""
    _app = _get_app()

    models_dir = tmp_path / "coach_models"
    models_dir.mkdir()
    ckpt_a = models_dir / "coach_v1.npz"
    ckpt_b = models_dir / "coach_v2.npz"
    ActorCriticNet(h1=16, h2=8, seed=101, scope="shop").save(ckpt_a)
    ActorCriticNet(h1=16, h2=8, seed=202, scope="shop").save(ckpt_b)
    os.utime(ckpt_a, (1_700_000_000, 1_700_000_000))
    os.utime(ckpt_b, (1_700_002_000, 1_700_002_000))

    # (a) 默认无参构造（旧开发模式）：chk_coach 默认关闭、横幅隐藏，不拖慢旧测试
    win_dev = SimPlaygroundWindow(models_dir=models_dir)
    try:
        assert win_dev.chk_coach.isChecked() is False
        assert win_dev.coach_banner.isHidden() is True
    finally:
        win_dev.close()

    # (b) standalone_mode=True：默认开启 chk_coach，右侧折叠时横幅依然可见
    win = SimPlaygroundWindow(standalone_mode=True, models_dir=models_dir)
    try:
        assert win.chk_coach.isChecked() is True
        assert win.right_panel.isHidden() is True
        assert win.coach_banner.isHidden() is False
        assert "巫术乱斗Go" in win.lbl_coach_headline.text()
        assert "牌桌决断" in win.lbl_coach_headline.text()
        assert "coach_v2" in win.lbl_coach_detail.text()
        assert "ISMCTS" in win.ai_advice_box.toPlainText()

        # 取消勾选 chk_coach -> 横幅立即隐藏；再次勾选 -> 恢复显示
        win.chk_coach.setChecked(False)
        assert win.coach_banner.isHidden() is True
        win.chk_coach.setChecked(True)
        assert win.coach_banner.isHidden() is False

        # 热切换权重 -> 教练模型同步更新为 coach_v1
        assert win.combo_rl_model.count() == 2
        win.combo_rl_model.setCurrentIndex(1)
        assert "coach_v1" in win.lbl_coach_detail.text()
        assert "coach_v1" in win.ai_advice_box.toPlainText()

        # 切顺序模式停牌进入商店
        seq_idx = win.combo_mode.findData("sequential")
        assert seq_idx >= 0
        win.combo_mode.setCurrentIndex(seq_idx)
        win.new_game(seed=1024)
        guard = 0
        while win.env.state.phase == "TABLE" and not win.env.state.done and guard < 60:
            guard += 1
            p0 = win.env.state.players[0]
            if p0.pending_choice is not None:
                if p0.pending_choice.kind == "TABLE_REWIND":
                    win.btn_rewind_discard.click()
                elif p0.pending_choice.kind == "TABLE_ENLIST":
                    win.enlist_buttons[0].click()
            elif win.btn_stand.isEnabled():
                win.btn_stand.click()
            else:
                break
        assert win.env.state.phase == "SHOP"

        # 注入 3 个精准触发不同子选择弹窗的商品：卡包、花色变化卡、变形祝福
        p0 = win.env.state.players[0]
        morph_info = win.db.by_id["morph_suit"]
        p0.shop_items = [
            ShopItem(0, "大牌牌包", "开卡包测试", price=1, discount_pct=0),
            ShopItem(1, "花色变化", "变化卡测试", price=2, discount_pct=0),
            ShopItem(2, morph_info["name"], morph_info.get("description", ""), price=3, discount_pct=50),
        ]
        p0.shop_locked = [False, False, False]
        p0.gold = 30
        p0.shop_done = False
        p0.shop_actions_taken = 0
        win.refresh_ui()

        assert "巫术商店" in win.lbl_coach_headline.text()
        assert "Top-3" in win.lbl_coach_detail.text()

        # 1) 买卡包 -> SHOP_PACK
        assert win.shop_buy_buttons[0].isEnabled()
        win.shop_buy_buttons[0].click()
        assert p0.pending_choice is not None and p0.pending_choice.kind == "SHOP_PACK"
        assert win.coach_banner.isHidden() is False
        assert "巫术乱斗Go" in win.lbl_coach_headline.text()
        assert "开卡包 3选1" in win.lbl_coach_headline.text()
        assert win.lbl_coach_detail.text().strip() != ""
        pack_box_txt = win.ai_advice_box.toPlainText()
        assert "开卡包 3选1" in pack_box_txt
        assert "收入 " in pack_box_txt or "跳过卡包" in pack_box_txt
        assert "结束购买" not in pack_box_txt
        win.btn_pack_skip.click()
        assert p0.pending_choice is None

        # 2) 买变化卡 -> SHOP_TARGET -> 选牌 -> SHOP_CHANGE_EFFECT
        assert win.shop_buy_buttons[1].isEnabled()
        win.shop_buy_buttons[1].click()
        assert p0.pending_choice is not None and p0.pending_choice.kind == "SHOP_TARGET"
        assert "巫术乱斗Go" in win.lbl_coach_headline.text()
        assert "变化卡·选牌" in win.lbl_coach_headline.text()
        assert win.lbl_coach_detail.text().strip() != ""
        target_box_txt = win.ai_advice_box.toPlainText()
        assert "变化卡·选牌" in target_box_txt
        assert "选目标牌 " in target_box_txt or "放弃变化" in target_box_txt
        assert "结束购买" not in target_box_txt

        assert win._target_card_buttons and win._target_card_buttons[0].isEnabled()
        win._target_card_buttons[0].click()
        assert p0.pending_choice is not None and p0.pending_choice.kind == "SHOP_CHANGE_EFFECT"
        assert "巫术乱斗Go" in win.lbl_coach_headline.text()
        assert "变化卡·选效果" in win.lbl_coach_headline.text()
        assert win.lbl_coach_detail.text().strip() != ""
        eff_box_txt = win.ai_advice_box.toPlainText()
        assert "变化卡·选效果" in eff_box_txt
        assert "应用效果：" in eff_box_txt or "放弃变化" in eff_box_txt
        assert "选目标牌 " not in eff_box_txt
        win.btn_effect_skip.click()
        assert p0.pending_choice is None

        # 3) 买变形祝福 -> SHOP_CHOOSE_SUIT
        assert win.shop_buy_buttons[2].isEnabled()
        win.shop_buy_buttons[2].click()
        assert p0.pending_choice is not None and p0.pending_choice.kind == "SHOP_CHOOSE_SUIT"
        assert "巫术乱斗Go" in win.lbl_coach_headline.text()
        assert "选主花色" in win.lbl_coach_headline.text()
        assert win.lbl_coach_detail.text().strip() != ""
        suit_box_txt = win.ai_advice_box.toPlainText()
        assert "选主花色" in suit_box_txt
        assert "选花色：" in suit_box_txt
        assert "结束购买" not in suit_box_txt
        win.suit_choice_buttons[0].click()
        assert p0.pending_choice is None
    finally:
        win.close()

    # 4) 单机版仓库不产生外部采集文件
    assert not (ROOT / "data" / "discovered_blessings.json").exists()
