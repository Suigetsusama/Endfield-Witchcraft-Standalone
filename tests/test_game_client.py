from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import json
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
    HeuristicBot,
    ISMCTSBot,
    OFFICIAL_R1_SLOT0_BLESSINGS,
    OFFICIAL_R1_SLOT1_BLESSINGS,
    OFFICIAL_R1_SLOT2_BLESSINGS,
    OFFICIAL_R1_STARTER_BLESSINGS,
    RLBot,
    RandomBot,
    SimRulesConfig,
    WitchcraftBrawlEnv,
)
from sim.state import PendingChoice
from ui.game_client import (
    APP_TITLE,
    CoachReasonCard,
    SHOP_TIMER_PRESETS,
    OpponentSeatWidget,
    ShopCardWidget,
    WitchcraftGoWindow,
    _parse_cli_args,
)


_APP: QApplication | None = None


def _get_app() -> QApplication:
    global _APP
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    _APP = app
    return app


def _make_models_dir(tmp_path: Path, names: tuple[str, ...] = ("tiny_shop.npz",)) -> Path:
    models = tmp_path / "models"
    models.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        ActorCriticNet(h1=16, h2=8, seed=7 + i, scope="shop").save(models / name)
    return models


def _make_assets_dir(tmp_path: Path) -> Path:
    assets = tmp_path / "assets_empty"
    assets.mkdir(parents=True, exist_ok=True)
    return assets


def _make_window(
    tmp_path: Path,
    *,
    difficulty: str = "random",
    use_model: bool = True,
    sims: int = 6,
    **kwargs,
) -> WitchcraftGoWindow:
    _get_app()
    if use_model:
        models_dir = _make_models_dir(tmp_path)
    else:
        models_dir = tmp_path / "models_empty"
        models_dir.mkdir(parents=True, exist_ok=True)
    return WitchcraftGoWindow(
        asset_root=_make_assets_dir(tmp_path),
        models_dir=models_dir,
        initial_difficulty=difficulty,
        coach_ismcts_sims=sims,
        **kwargs,
    )


def _enter_shop(win: WitchcraftGoWindow, seed: int = 1024) -> object:
    win.new_game(seed=seed)
    p0 = win.env.state.players[0]
    if win.env.state.phase == "TABLE" and win.btn_draw.isEnabled():
        win.btn_draw.click()
        p0 = win.env.state.players[0]
        if p0.pending_choice is not None:
            if p0.pending_choice.kind == "TABLE_REWIND":
                win.btn_rewind_discard.click()
            elif p0.pending_choice.kind == "TABLE_ENLIST":
                win.enlist_buttons[0].click()
    p0 = win.env.state.players[0]
    if win.env.state.phase == "TABLE" and not p0.decision_done:
        assert win.btn_stand.isEnabled()
        win.btn_stand.click()
    assert win.env.state.phase == "SHOP"
    return win.env.state.players[0]


def test_window_launch_defaults_seats_and_coach_capsule(tmp_path: Path) -> None:
    _get_app()
    models = _make_models_dir(tmp_path)
    win = WitchcraftGoWindow(
        asset_root=_make_assets_dir(tmp_path),
        models_dir=models,
        coach_ismcts_sims=6,
    )
    try:
        # 1) 标题 / 尺寸 / 最小尺寸
        assert win.windowTitle() == APP_TITLE == "《终末地 · 巫数乱斗》巫术乱斗Go 单机版"
        assert (win.width(), win.height()) == (1380, 840)
        assert (win.minimumWidth(), win.minimumHeight()) == (1180, 740)

        # 2) 默认规则预设：full51 + turn_sync + strict60 + 教练开启 + rl_ismcts 自动加载
        cfg = win.env.config
        assert cfg.blessing_pool_mode == "full51"
        assert cfg.table_turn_mode == "turn_sync"
        assert cfg.shop_time_limit_enabled is True
        assert cfg.shop_time_budget_sec == 60.0
        assert cfg.max_shop_actions_per_round == 18
        assert cfg.shop_action_time_costs == {
            "lock": 0.5,
            "refresh": 1.8,
            "buy_blessing": 2.0,
            "buy_suit_blessing": 3.0,
            "buy_pack": 4.5,
            "buy_change": 6.5,
        }
        from sim import GodBot

        assert win.difficulty == "god"
        assert win.effective_difficulty == "god"
        assert isinstance(win._bots[1], GodBot)
        assert isinstance(win._bots[2], GodBot)
        assert isinstance(win._bots[3], GodBot)
        assert "神" in win.opponent_seats[1].lbl_diff_badge.text()
        assert win.selected_model_path.endswith("tiny_shop.npz")
        assert win._coach is not None and win._coach.net is not None
        assert win.chk_coach.isChecked() is True
        assert win.coach_capsule_active is True
        assert win.coach_capsule.isHidden() is False
        assert "🧠 Go 推荐" in win.lbl_coach_capsule.text()
        assert win.chk_coach.isCheckable() is True

        # 3) 4 方牌桌：3 个对手席位 + 中央圆盘 + 底部操作区
        assert win.center_stack.currentIndex() == 0
        assert set(win.opponent_seats.keys()) == {1, 2, 3}
        assert win.opponent_cards is win.opponent_seats
        for seat in (1, 2, 3):
            widget = win.opponent_seats[seat]
            assert isinstance(widget, OpponentSeatWidget)
            assert widget.isHidden() is False
            assert widget.lbl_name.text() == f"P{seat}"
            assert "%" not in widget.lbl_status.text()  # 状态胶囊文本
            assert any(s in widget.lbl_status.text() for s in ("⏳", "✓", "💥", "☠"))
            assert "/" in widget.lbl_score.text()
            assert widget.hp_pips.value() == win.env.state.players[seat].hp_carrot
            assert widget.skin_chip.text() in (
                "牌库空",
                "下张:普通背",
                "下张:黄金背",
                "下张:王国背",
                "下张:多彩背",
                "下张:回溯背",
            )
            assert "对手牌库顶下一张待抽牌的卡背皮肤" in widget.skin_chip.toolTip()
            assert widget.skin_chip.minimumWidth() >= 72
            assert widget.skin_chip.height() == 22
            assert widget.btn_inspect.text() == "🔍 查牌"
            assert widget.btn_inspect.isEnabled()

        assert win.center_disc.lbl_score_big.text() == f"{win.env.state.players[0].current_raw_score()} / {win.env.state.players[0].round_limit}"
        assert "软A" in win.center_disc.lbl_soft_ace.text()
        assert win.table_action_stack.currentIndex() == 0
        assert len(win.hand_cards) == len(win.env.state.players[0].hand)
        assert win.lbl_topdeck_count.text().endswith("张")
        assert win.lbl_topdeck_reason.text()
        assert win.lbl_carrot.text() == "🥕 萝卜点 10/10"
        assert win.carrot_pips.value() == 10
        assert win.lbl_blessings.text() == "✨ 巫术祝福 0/4"
        assert len(win.blessing_slot_buttons) == 4
        assert win.btn_deck.text() == "🃏 牌库 10 张"
        assert win.battle_report_dialog.isHidden() is True

        # 4) 教练按钮高光（主操作按钮只高亮主推的一个，并带角标）
        assert win.btn_draw.isEnabled() and win.btn_stand.isEnabled()
        draw_rec = bool(win.btn_draw.property("coachRec"))
        stand_rec = bool(win.btn_stand.property("coachRec"))
        assert int(draw_rec) + int(stand_rec) == 1
        rec_btn = win.btn_draw if draw_rec else win.btn_stand
        assert "★ Go推荐" in rec_btn.coach_badge.text()
        assert "%" in rec_btn.coach_badge.text()
        assert win.btn_draw.minimumHeight() >= 74 or win.btn_draw.height() >= 74
        assert win.btn_draw.width() >= 132 and win.btn_stand.width() >= 132
        assert win.btn_stand.height() >= 74
        assert rec_btn.coach_badge.isHidden() is False
        other_btn = win.btn_stand if draw_rec else win.btn_draw
        assert other_btn.coach_badge.isHidden() is True

        # 4.5) 牌桌右上角常驻中文建议理由卡（开启可见 / 关闭自动隐藏）
        table_card = win.table_coach_card
        assert isinstance(table_card, CoachReasonCard)
        assert table_card.isHidden() is False
        assert 260 <= table_card.width() <= 310
        assert table_card.maximumHeight() <= 220
        assert table_card.lbl_headline.text().startswith("★ 主推：")
        assert "%" in table_card.lbl_headline.text()
        assert table_card.lbl_reason.text()
        assert any(k in table_card.lbl_reason.text() for k in ("胜率", "爆牌", "点数", "牌桌"))
        assert "①" in table_card.lbl_options.text()
        assert "%" in table_card.lbl_options.text()
        assert table_card.btn_detail.text() == "详情"
        win.set_coach_enabled(False)
        assert table_card.isHidden() is True
        win.set_coach_enabled(True)
        assert table_card.isHidden() is False

        # 5) 牌桌内联覆盖层：回溯抉择 / 入伍检查 3 选 1
        p0 = win.env.state.players[0]
        orig_pending = p0.pending_choice
        p0.pending_choice = PendingChoice(
            kind="TABLE_REWIND",
            cards=[Card("10", Suit.HEARTS, enchantment="rewind")],
            meta={},
        )
        win.refresh_ui()
        assert win.table_action_stack.currentIndex() == 1
        assert len(win.rewind_cards) == 1
        assert "保留此牌" in win.btn_rewind_keep.text()
        assert "弃置回溯" in win.btn_rewind_discard.text()
        assert "Go 胜率" in win.btn_rewind_keep.text()
        assert "Go 胜率" in win.btn_rewind_discard.text()
        assert (
            bool(win.btn_rewind_keep.property("coachRec"))
            != bool(win.btn_rewind_discard.property("coachRec"))
        )
        rec_rw = (
            win.btn_rewind_keep
            if win.btn_rewind_keep.property("coachRec")
            else win.btn_rewind_discard
        )
        assert "★ Go推荐" in rec_rw.coach_badge.text()

        p0.pending_choice = PendingChoice(
            kind="TABLE_ENLIST",
            cards=[
                Card("10", Suit.HEARTS, enchantment="gold"),
                Card("6", Suit.DIAMONDS),
                Card("A", Suit.CLUBS),
            ],
            meta={},
        )
        win.refresh_ui()
        assert win.table_action_stack.currentIndex() == 2
        assert len(win.enlist_buttons) == 3
        assert all(b.isEnabled() for b in win.enlist_buttons)
        assert all("Go 胜率" in b.text() and "%" in b.text() for b in win.enlist_badges)
        assert sum(1 for b in win.enlist_buttons if b.property("coachRec")) == 1
        p0.pending_choice = orig_pending
        win.refresh_ui()
        assert win.table_action_stack.currentIndex() == 0
    finally:
        win.close()


def test_shop_five_slots_subpanels_and_live_coach(tmp_path: Path) -> None:
    win = _make_window(tmp_path, difficulty="random")
    try:
        p0 = _enter_shop(win, seed=1024)
        assert win.center_stack.currentIndex() == 1
        assert win.shop_stack.currentIndex() == 0
        assert len(p0.shop_items) == 3
        assert sum(1 for c in win.shop_card_widgets if not c.isHidden()) == 3
        assert all(isinstance(c, ShopCardWidget) for c in win.shop_card_widgets)
        assert win.shop_sidebar.width() == 185
        assert win.lbl_shop_timer.text().startswith("⏱ 60.0")
        assert "剩余动作 18" == win.lbl_shop_actions.text()
        assert win.lbl_shop_first_buy.isHidden() is False
        assert "-50%" in win.lbl_shop_first_buy.text()
        assert win.lbl_shop_limit.text() == str(win.env.config.init_point_limit)
        assert win.lbl_shop_extra.text() == "0"

        # 教练横幅 & 按钮高亮实时生效
        assert win.coach_capsule_active is True
        assert "🧠 Go 推荐" in win.lbl_coach_capsule.text()
        assert win._last_coach_advice is not None

        # 商店顶部常驻中文建议理由横向卡（覆盖全部子页）
        shop_card = win.shop_coach_card
        assert isinstance(shop_card, CoachReasonCard)
        assert shop_card.isHidden() is False
        assert 72 <= shop_card.height() <= 92
        assert shop_card.lbl_headline.text().startswith("★ 主推：")
        assert "%" in shop_card.lbl_headline.text()
        assert shop_card.lbl_reason.text()
        assert "商店" in shop_card.lbl_reason.text()
        assert "①" in shop_card.lbl_options.text()
        assert "%" in shop_card.lbl_options.text()
        win.set_coach_enabled(False)
        assert shop_card.isHidden() is True
        win.set_coach_enabled(True)
        assert shop_card.isHidden() is False
        assert win._last_coach_advice is not None

        def _any_shelf_rec() -> bool:
            return any(
                bool(c.property("coachRec")) for c in win.shop_card_widgets[:3]
            ) or bool(
                win.btn_shop_refresh.property("coachRec")
                or win.btn_shop_finish.property("coachRec")
            )

        assert _any_shelf_rec()

        # 锁定 / 刷新 / 解锁
        p0.gold = 30
        win.refresh_ui()
        locked_title = p0.shop_items[0].title
        win.shop_card_widgets[0].btn_lock.click()
        assert p0.shop_locked[0] is True
        assert win.shop_card_widgets[0].btn_lock.text() == "已锁定"
        assert "#FACC15" in win.shop_card_widgets[0].btn_lock.styleSheet()
        assert win.btn_shop_refresh.text() == "刷新 (¥0)"
        win.btn_shop_refresh.click()
        assert p0.shop_refresh_count == 1
        assert p0.shop_items[0].title == locked_title
        assert win.btn_shop_refresh.text() == "刷新 (¥1)"
        win.shop_card_widgets[0].btn_lock.click()
        assert p0.shop_locked[0] is False
        assert win.coach_capsule_active is True
        assert _any_shelf_rec()

        # 注入确定性商品：卡包 / 花色变化卡 / 变形（选主花色）
        morph_info = win.db.by_id["morph_suit"]
        p0.shop_items = [
            ShopItem(0, "大牌牌包", "开卡包测试", price=1, discount_pct=0),
            ShopItem(1, "花色变化", "变化卡测试", price=2, discount_pct=0),
            ShopItem(
                2,
                morph_info["name"],
                morph_info.get("description", ""),
                price=3,
                discount_pct=50,
            ),
        ]
        p0.shop_locked = [False, False, False]
        p0.gold = 30
        p0.shop_done = False
        p0.shop_actions_taken = 0
        win.refresh_ui()
        assert win.lbl_shop_first_buy.isHidden() is False
        card0 = win.shop_card_widgets[0]
        assert card0.lbl_title.text() == "大牌牌包"
        assert card0.btn_buy.lbl_price.text() == "🪙 1"
        card2 = win.shop_card_widgets[2]
        assert card2.btn_buy.lbl_price.text() == "🪙 3"
        assert card2.btn_buy.lbl_orig.text() == "6"
        assert card2.btn_buy.lbl_orig.isHidden() is False

        # 1) 开卡包 SHOP_PACK：3 张大牌 + 跳过
        deck_before = len(p0.deck_cards)
        card0.btn_buy.click()
        assert p0.pending_choice is not None
        assert p0.pending_choice.kind == "SHOP_PACK"
        assert win.shop_stack.currentIndex() == 1
        assert len(win.pack_card_buttons) == 3
        assert all(b.isEnabled() for b in win.pack_card_buttons)
        assert all(
            "🧠 Go 推荐" in b.text() and "%" in b.text() for b in win.pack_badges
        )
        assert sum(1 for b in win.pack_card_buttons if b.property("coachRec")) == 1
        assert win.btn_pack_skip.isEnabled()
        assert win.btn_pack_skip.text() == "跳过"
        assert win.pack_card_buttons[0].width() == 130
        assert win.pack_card_buttons[0].height() == 185
        win.pack_card_buttons[0].click()
        assert p0.pending_choice is None
        assert win.shop_stack.currentIndex() == 0
        assert len(p0.deck_cards) == deck_before + 1
        assert win.coach_capsule_active is True

        # 2) 变化卡同屏界面：SHOP_TARGET（7牌+4效果预览）→ 自由换目标 → 原子提交效果
        p0.shop_items[1] = ShopItem(1, "花色变化", "变化卡测试", price=2)
        p0.gold = 30
        win.refresh_ui()
        win.shop_card_widgets[1].btn_buy.click()
        assert p0.pending_choice is not None
        assert p0.pending_choice.kind == "SHOP_TARGET"
        assert win.shop_stack.currentIndex() == 2
        assert len(win.target_card_buttons) == min(7, len(p0.deck_cards)) == 7
        assert all(b.isEnabled() for b in win.target_card_buttons)
        assert all(
            "🧠 Go 推荐" in b.text() and "%" in b.text()
            for b in win.target_badges
        )
        assert len(win.effect_buttons) == 4
        assert all(not b.isHidden() for b in win.effect_buttons)
        assert all(not b.isEnabled() for b in win.effect_buttons)
        assert any("花色" in t or "♠" in t or "♥" in t for t in [b.text() for b in win.effect_buttons])
        assert win.btn_change_skip.isEnabled()
        assert win.btn_change_skip.text() == "放弃"
        assert win.btn_target_skip is win.btn_change_skip
        assert win.btn_effect_skip is win.btn_change_skip
        # 上排 4 张、下排 3 张
        assert win.change_top_layout.count() == 4
        assert win.change_bottom_layout.count() == 3

        deck_snapshot = [
            (c.rank, c.suit, c.enchantment) for c in p0.deck_cards
        ]
        win.target_card_buttons[0].click()
        # 点目标牌不再立即提交 env：仍停在 SHOP_TARGET，可随时改选
        assert p0.pending_choice is not None
        assert p0.pending_choice.kind == "SHOP_TARGET"
        assert win.shop_stack.currentIndex() == 2
        assert len(win.target_card_buttons) == 7
        assert all(b.isEnabled() for b in win.target_card_buttons)
        assert all(b.isEnabled() for b in win.effect_buttons)
        assert all(
            "🧠 Go 推荐" in b.text() and "%" in b.text()
            for b in win.effect_buttons
        )
        assert sum(
            1 for b in win.effect_buttons if bool(b.property("coachRec"))
        ) == 1
        assert (
            win._selected_change_deck_idx
            == win._last_change_candidates[0][0]
        )
        selected_badges = [
            i
            for i, b in enumerate(win.target_badges)
            if "✓ 已选目标" in b.text()
        ]
        assert selected_badges == [0]
        assert any("✓ 已选目标" in b.text() for b in win.target_badges)
        assert all(
            "🧠 Go 推荐" in b.text() and "%" in b.text()
            for i, b in enumerate(win.target_badges)
            if i != 0
        )
        assert "变化卡" in win.shop_coach_card.lbl_reason.text()
        assert "%" in win.shop_coach_card.lbl_options.text()
        assert [
            (c.rank, c.suit, c.enchantment) for c in p0.deck_cards
        ] == deck_snapshot

        # 点击另一张候选牌：高亮目标 0 → 2，仍不提交 env
        win.target_card_buttons[2].click()
        assert p0.pending_choice is not None
        assert p0.pending_choice.kind == "SHOP_TARGET"
        assert all(b.isEnabled() for b in win.target_card_buttons)
        assert all(b.isEnabled() for b in win.effect_buttons)
        selected_badges = [
            i
            for i, b in enumerate(win.target_badges)
            if "✓ 已选目标" in b.text()
        ]
        assert selected_badges == [2]
        assert (
            win._selected_change_deck_idx
            == win._last_change_candidates[2][0]
        )
        assert win.target_card_buttons[0].property("changeSelected") is False
        assert win.target_card_buttons[2].property("changeSelected") is True
        assert all(
            "🧠 Go 推荐" in b.text() and "%" in b.text()
            for i, b in enumerate(win.target_badges)
            if i != 2
        )
        assert [
            (c.rank, c.suit, c.enchantment) for c in p0.deck_cards
        ] == deck_snapshot
        assert "已选中" in win.lbl_change_title.text()

        dlg_coach = win._last_coach_advice
        assert dlg_coach is not None
        win.effect_buttons[0].click()
        assert p0.pending_choice is None
        assert win.shop_stack.currentIndex() == 0
        assert win._selected_change_deck_idx is None
        assert win.coach_capsule_active is True
        assert win._last_coach_advice is not None
        assert win._last_coach_advice is not dlg_coach

        # 3) 选主花色 SHOP_CHOOSE_SUIT
        base_before = p0.base_point_limit
        p0.shop_items[2] = ShopItem(
            2,
            morph_info["name"],
            morph_info.get("description", ""),
            price=3,
            discount_pct=50,
        )
        p0.gold = 30
        win.refresh_ui()
        win.shop_card_widgets[2].btn_buy.click()
        assert p0.pending_choice is not None
        assert p0.pending_choice.kind == "SHOP_CHOOSE_SUIT"
        assert win.shop_stack.currentIndex() == 3
        assert len(win.suit_choice_buttons) == 4
        for btn, symbol, name in zip(
            win.suit_choice_buttons, ("♠", "♥", "♦", "♣"), ("黑桃", "红桃", "方片", "梅花")
        ):
            txt = btn.text()
            assert symbol in txt and name in txt
            assert "牌库" in txt and "张" in txt
            assert "🧠 Go 推荐" in txt and "%" in txt
            assert btn.isEnabled()
        assert sum(1 for b in win.suit_choice_buttons if b.property("coachRec")) == 1
        win.suit_choice_buttons[0].click()
        assert p0.pending_choice is None
        assert win.shop_stack.currentIndex() == 0
        assert "morph_suit" in p0.blessing_ids
        assert p0.base_point_limit >= base_before
        assert win.lbl_blessings.text().startswith("✨ 巫术祝福 1/")

        # 4) 结束 R1 商店 → R2 牌桌 → R2 5 槽商店
        assert win.btn_shop_finish.isEnabled()
        win.btn_shop_finish.click()
        guard = 0
        while win.env.state.phase == "TABLE" and guard < 180:
            guard += 1
            if win.env.current_actor() != 0:
                win.advance_until_human_turn()
                win.refresh_ui()
                continue
            p0 = win.env.state.players[0]
            if p0.pending_choice is not None:
                if p0.pending_choice.kind == "TABLE_REWIND":
                    win.btn_rewind_discard.click()
                elif p0.pending_choice.kind == "TABLE_ENLIST":
                    win.enlist_buttons[0].click()
                else:
                    break
            elif win.btn_stand.isEnabled():
                win.btn_stand.click()
            else:
                break
        assert win.env.state.phase == "SHOP"
        assert win.env.state.round_num == 2
        p0 = win.env.state.players[0]
        assert len(p0.shop_items) == 5
        assert sum(1 for c in win.shop_card_widgets if not c.isHidden()) == 5
        assert all(
            c.isHidden() is False and c.item is not None
            for c in win.shop_card_widgets
        )
        assert win.shop_stack.currentIndex() == 0
        assert win.coach_capsule_active is True
        assert win._last_coach_advice is not None
        assert any(
            bool(c.property("coachRec")) for c in win.shop_card_widgets[:5]
        ) or bool(
            win.btn_shop_refresh.property("coachRec")
            or win.btn_shop_finish.property("coachRec")
        )
        assert len(win.battle_entries) >= 1
        assert any("第 1 轮结算" in e for e in win.battle_entries)
    finally:
        win.close()


def test_settings_dialog_difficulty_timer_pool_turn_god_seed(tmp_path: Path) -> None:
    from sim import CatBot, GodBot, MasterBot, MortalBot

    models = _make_models_dir(tmp_path)
    win = WitchcraftGoWindow(
        asset_root=_make_assets_dir(tmp_path),
        models_dir=models,
        initial_difficulty="god",
        coach_ismcts_sims=4,
    )
    try:
        assert isinstance(win._bots[1], GodBot)
        win.btn_settings.click()
        dlg = win.settings_dialog
        assert dlg.isHidden() is False
        assert dlg.windowTitle() == "⚙ 对局设置"
        assert dlg.combo_difficulty.count() == 4
        assert dlg.combo_shop_timer.count() == 3
        assert dlg.combo_pool.count() == 2
        assert dlg.combo_turn_mode.count() == 2
        assert dlg.combo_rl_model.count() >= 1
        assert dlg.combo_difficulty.currentData() == "god"
        assert dlg.chk_mixed_seats.isChecked() is False
        assert dlg.combo_shop_timer.currentData() == "strict60"
        assert dlg.combo_pool.currentData() == "full51"
        assert dlg.combo_turn_mode.currentData() == "turn_sync"
        assert dlg.chk_god_view.isChecked() is False
        assert 1 <= dlg.seed_spin.value() <= 9_999_999
        assert dlg.chk_lock_seed.isChecked() is False

        # 4 档拟人 AI 难度切换即时生效（神 / 大师 / 凡人 / 小能猫）
        for key, cls in (
            ("cat", CatBot),
            ("mortal", MortalBot),
            ("master", MasterBot),
            ("god", GodBot),
        ):
            idx = dlg.combo_difficulty.findData(key)
            assert idx >= 0
            dlg.combo_difficulty.setCurrentIndex(idx)
            assert win.difficulty == key
            assert win.effective_difficulty == key
            assert isinstance(win._bots[1], cls)
            assert dlg.combo_difficulty.currentData() == key

        # 旧 4 档兼容键通过 set_difficulty 仍完全向后兼容
        for key, cls in (
            ("random", RandomBot),
            ("heuristic", HeuristicBot),
            ("ismcts", ISMCTSBot),
            ("rl_ismcts", RLBot),
        ):
            win.set_difficulty(key)
            assert win.difficulty == key
            assert win.effective_difficulty == key
            assert isinstance(win._bots[1], cls)
        win.set_difficulty("god")

        # 逐席混编桌一键预设与单席独立切换
        dlg.btn_preset_mixed.click()
        assert win.mixed_seats is True
        assert win.effective_difficulty == "mixed"
        assert isinstance(win._bots[1], GodBot)
        assert isinstance(win._bots[2], MasterBot)
        assert isinstance(win._bots[3], MortalBot)
        dlg.btn_preset_fun.click()
        assert isinstance(win._bots[1], MasterBot)
        assert isinstance(win._bots[2], MortalBot)
        assert isinstance(win._bots[3], CatBot)
        dlg.chk_mixed_seats.setChecked(False)
        assert win.mixed_seats is False
        assert isinstance(win._bots[1], GodBot)

        # 商店限时三档预设切换即时生效，且不改动 sim/config.py 默认值
        for preset in ("strict60", "normal90", "off"):
            idx = dlg.combo_shop_timer.findData(preset)
            assert idx >= 0
            dlg.combo_shop_timer.setCurrentIndex(idx)
            cfg = win.env.config
            assert win.shop_timer_preset == preset
            spec = SHOP_TIMER_PRESETS[preset]
            assert cfg.shop_time_limit_enabled is spec["shop_time_limit_enabled"]
            assert cfg.shop_time_budget_sec == spec["shop_time_budget_sec"]
            assert cfg.max_shop_actions_per_round == spec["max_shop_actions_per_round"]
            assert cfg.shop_action_time_costs == spec["shop_action_time_costs"]
        dlg.combo_shop_timer.setCurrentIndex(dlg.combo_shop_timer.findData("strict60"))
        assert win.env.config.shop_time_budget_sec == 60.0
        default_cfg = SimRulesConfig()
        assert default_cfg.shop_time_budget_sec == 90.0
        assert default_cfg.max_shop_actions_per_round == 30
        assert default_cfg.blessing_pool_mode == "m2"
        assert default_cfg.table_turn_mode == "sequential"

        # 祝福池 / 回合模式切换触发新局配置生效
        dlg.combo_pool.setCurrentIndex(dlg.combo_pool.findData("m2"))
        assert win.pool_mode == "m2"
        assert win.env.config.blessing_pool_mode == "m2"
        dlg.combo_pool.setCurrentIndex(dlg.combo_pool.findData("full51"))
        assert win.env.config.blessing_pool_mode == "full51"
        dlg.combo_turn_mode.setCurrentIndex(
            dlg.combo_turn_mode.findData("sequential")
        )
        assert win.turn_mode == "sequential"
        assert win.env.config.table_turn_mode == "sequential"
        dlg.combo_turn_mode.setCurrentIndex(dlg.combo_turn_mode.findData("turn_sync"))
        assert win.env.config.table_turn_mode == "turn_sync"

        # 上帝视角开关
        dlg.chk_god_view.setChecked(True)
        assert win.god_view is True
        assert win.opponent_seats[1].lbl_god.isHidden() is False
        assert "上帝视角手牌" in win.opponent_seats[1].lbl_god.text()
        dlg.chk_god_view.setChecked(False)
        assert win.god_view is False
        assert win.opponent_seats[1].lbl_god.isHidden() is True

        # 随机种子 + 应用并新开一局
        dlg.seed_spin.setValue(777)
        assert win.seed_value == 777
        dlg.btn_new_game.click()
        assert dlg.isHidden() is True
        assert win.env.state.seed == 777
        assert win.env.state.round_num == 1

        # 打开后点击完成关闭
        win.btn_settings.click()
        assert dlg.isHidden() is False
        dlg.btn_apply.click()
        assert dlg.isHidden() is True
    finally:
        win.close()

    # 空 models 目录：god / rl_ismcts 自动降级，并在设置内显示降级提示
    empty_models = tmp_path / "models_none"
    empty_models.mkdir()
    win_fb = WitchcraftGoWindow(
        asset_root=_make_assets_dir(tmp_path),
        models_dir=empty_models,
        initial_difficulty="rl_ismcts",
        coach_ismcts_sims=4,
    )
    try:
        assert win_fb.difficulty == "rl_ismcts"
        assert win_fb.effective_difficulty == "ismcts"
        assert isinstance(win_fb._bots[1], ISMCTSBot)
        assert any("降级" in note for note in win_fb.runtime_notes)
        win_fb.btn_settings.click()
        assert "降级" in win_fb.settings_dialog.lbl_model_note.text()
        win_fb.settings_dialog.combo_difficulty.setCurrentIndex(
            win_fb.settings_dialog.combo_difficulty.findData("cat")
        )
        assert isinstance(win_fb._bots[1], CatBot)
        win_fb.settings_dialog.close()
    finally:
        win_fb.close()


def test_deck_and_opponent_dialogs_and_full_match_to_terminal(tmp_path: Path) -> None:
    win = _make_window(tmp_path, difficulty="random", sims=4)
    try:
        win.set_coach_enabled(False)
        assert win.chk_coach.isChecked() is False
        win.new_game(seed=2026)
        assert win.env.state.round_num == 1
        assert win.env.state.phase == "TABLE"
        assert len(win.battle_entries) == 0

        # 牌库一览弹窗（4 花色横排平铺）
        win.btn_deck.click()
        assert win.deck_dialog.isHidden() is False
        assert win.deck_dialog.card_count == len(win.env.state.players[0].deck_cards)
        assert len(win.deck_dialog.suit_headers) >= 4
        headers = " | ".join(win.deck_dialog.suit_headers)
        assert "♠ 黑桃" in headers and "♥ 红桃" in headers
        assert "♦ 方片" in headers and "♣ 梅花" in headers
        assert "共" in win.deck_dialog.lbl_summary.text()
        win.deck_dialog.close()
        assert win.deck_dialog.isHidden() is True

        # 对手查牌弹窗：4 花色牌库 + 完整原版祝福词条
        p1 = win.env.state.players[1]
        if "scavenger" not in p1.blessing_ids:
            p1.blessing_ids.append("scavenger")
        win.refresh_ui()
        win.opponent_seats[1].btn_inspect.click()
        assert win.opponent_dialog.isHidden() is False
        assert "P1" in win.opponent_dialog.lbl_title.text()
        assert "牌库" in win.opponent_dialog.lbl_title.text()
        opp_headers = " | ".join(win.opponent_dialog.suit_headers)
        assert "♠ 黑桃" in opp_headers and "♥ 红桃" in opp_headers
        assert "♦ 方片" in opp_headers and "♣ 梅花" in opp_headers
        bless_txt = win.opponent_dialog.txt_blessings.toPlainText()
        assert "食腐者" in bless_txt
        assert "点数上限+2" in bless_txt
        assert "大牌流核心" not in bless_txt
        win.opponent_dialog.close()
        assert win.opponent_dialog.isHidden() is True

        # 战报弹窗初始为空记录（隐藏不占主画布）
        win.btn_battle_report.click()
        assert win.battle_report_dialog.isHidden() is False
        assert "暂无结算记录" in win.battle_report_dialog.txt_report.toPlainText()
        win.battle_report_dialog.close()
        assert win.battle_report_dialog.isHidden() is True

        # 完整对局打到终局（只用公开 UI 按钮 + advance_until_human_turn）
        guard = 0
        while not win.env.state.done and guard < 1500:
            guard += 1
            if win.env.current_actor() != 0:
                win.advance_until_human_turn()
                win.refresh_ui()
                continue
            p0 = win.env.state.players[0]
            if win.env.state.phase == "TABLE":
                if p0.pending_choice is not None:
                    if p0.pending_choice.kind == "TABLE_REWIND":
                        win.btn_rewind_discard.click()
                    elif p0.pending_choice.kind == "TABLE_ENLIST":
                        win.enlist_buttons[0].click()
                    else:
                        break
                elif win.btn_stand.isEnabled():
                    win.btn_stand.click()
                else:
                    break
            elif win.env.state.phase == "SHOP":
                if p0.pending_choice is not None:
                    if p0.pending_choice.kind == "SHOP_PACK":
                        win.btn_pack_skip.click()
                    elif p0.pending_choice.kind in ("SHOP_TARGET", "SHOP_CHANGE_EFFECT"):
                        win.btn_change_skip.click()
                    elif p0.pending_choice.kind == "SHOP_CHOOSE_SUIT":
                        win.suit_choice_buttons[0].click()
                    else:
                        break
                elif win.btn_shop_finish.isEnabled():
                    win.btn_shop_finish.click()
                else:
                    break
            else:
                break

        assert win.env.state.done is True
        assert win.env.state.phase == "DONE"
        assert win.center_stack.currentIndex() == 2
        assert "冠军" in win.lbl_done_banner.text()
        assert win.done_table.rowCount() == 4
        assert win.done_table.item(0, 0).text() == "第 1 名"
        assert win._illegal_action_count == 0
        assert win._illegal_actions == []
        assert win.coach_capsule_active is False
        assert (
            "对局已结束" in win.lbl_coach_capsule.text()
            or "教练已关闭" in win.lbl_coach_capsule.text()
        )
        assert len(win.battle_entries) >= 1
        for p in win.env.state.players:
            pending_n = 0
            if p.pending_choice is not None and p.pending_choice.kind in (
                "TABLE_REWIND",
                "TABLE_ENLIST",
            ):
                pending_n = len(p.pending_choice.cards)
            total = len(p.hand) + len(p.remaining_deck) + len(p.discarded) + pending_n
            assert total == len(p.deck_cards)

        # 终局后可打开战报查看最近结算记录
        win.btn_battle_report.click()
        assert win.battle_report_dialog.isHidden() is False
        report_txt = win.battle_report_dialog.txt_report.toPlainText()
        assert "结算" in report_txt
        assert "P0" in report_txt
        win.battle_report_dialog.close()
        assert win.battle_report_dialog.isHidden() is True
    finally:
        win.close()


def test_isolation_discovered_blessings_cli_and_launchers(tmp_path: Path) -> None:
    # 1) sim/ 零 GUI/OCR 依赖隔离完好（含 sim.coach）
    sim_code = (
        "import sys; "
        "import sim, sim.config, sim.state, sim.blessings_engine, sim.shop_engine, "
        "sim.env, sim.agents, sim.ismcts, sim.rl_features, sim.rl_agent, sim.coach, sim.personas; "
        "forbidden = ['PyQt6', 'cv2', 'rapidocr', 'rapidocr_onnxruntime', 'torch', 'vision', 'ui']; "
        "hits = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not hits, f'Forbidden modules imported: {hits}'; "
        "print('SIM_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", sim_code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SIM_OK" in proc.stdout

    # 2) 单机版仓库不生成任何采集文件
    assert not (ROOT / "data" / "discovered_blessings.json").exists()

    # 3) CLI 默认与显式参数
    parsed_default = _parse_cli_args([])
    assert parsed_default.difficulty == "god"
    assert parsed_default.pool == "full51"
    assert parsed_default.shop_timer == "strict60"
    parsed = _parse_cli_args(
        ["--difficulty", "heuristic", "--pool", "m2", "--shop-timer", "off"]
    )
    assert parsed.difficulty == "heuristic"
    assert parsed.pool == "m2"
    assert parsed.shop_timer == "off"

    # 4) 启动脚本：单机版通过 main.py 启动 ui.game_client
    bat_new = (ROOT / "启动单机版.bat").read_text(encoding="utf-8", errors="ignore")
    assert "main.py" in bat_new
    assert "sim_playground" not in bat_new
    entry_src = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "ui.game_client" in entry_src

    # 5) 旧模拟器调试台未受影响：可正常导入
    old_code = (
        "from ui.sim_playground import SimPlaygroundWindow; "
        "from ui.game_client import WitchcraftGoWindow; "
        "print('IMPORT_OK')"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", old_code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "IMPORT_OK" in proc2.stdout


def test_all_51_blessings_verbatim_official_descriptions() -> None:
    data = json.loads(
        (ROOT / "data" / "blessings.json").read_text(encoding="utf-8")
    )
    blessings = data["blessings"]
    assert len(blessings) == 55
    expected = {
        "fate_knot": "附加祝福，不占用槽位。点数上限+3。抽牌导致爆牌时，阻止爆牌，并将超出上限的部分变为你的当前点数（每轮限1次）。",
        "consumerism": "附加祝福，不占用槽位。每次购买商品时，有50%概率使额外点数+1。",
        "all_in": "附加祝福，不占用槽位。点数上限+6，额外点数+6，但你无法再获得巫术金块。",
        "disarmament": "附加祝福，不占用槽位。你的手牌上限始终为3张，当你抽取第4张牌时，会丢弃第1张牌。",
        "scavenger": "点数上限+2，并获得1张点数为10，且带有随机附术的牌。进入巫术商店时，再次发动。",
        "siege_city": "抽牌时，若这张牌是数字牌，且点数≥8，本轮点数上限+4。",
        "all_souls": "结算时，若你的手牌数≥4，为每张手牌随机赋予一种附术。",
        "perpetual_check": "赋予1张牌附术·黄金。进入巫术商店时，重复该效果。",
        "crimson_form": "抽牌时，若这张牌为红桃，本轮点数上限+1。若这张牌为方片，本轮点数上限+1。",
        "dark_humor": "抽牌时，若这张牌为黑桃，本轮点数上限+1。若这张牌为梅花，本轮点数上限+1。",
        "parade_float": "结算时，手牌中每有1种花色，本轮额外点数+1。进入巫术商店时，赋予1张牌附术·多彩。",
        "grow_strong": "选择一个花色，每当你抽到该花色的牌，本轮点数上限+1，巫术金块+1。",
        "converge_suit": "选择一个花色，每当你获得该花色的牌，点数上限+1，巫术金块+1。",
        "morph_suit": "首次获得该祝福时，选择一个花色。随机将牌库中1张变为该花色，并使点数上限+1。进入巫术商店时，重复该效果。",
        "cluster_flush": "结算时，若你手牌中所有牌花色相同，本轮额外点数+6，巫术金块+4。",
        "accumulate_suit": "抽牌时，若你连续抽到相同花色的牌，本轮额外点数+1，巫术金块+1。",
        "branch_suit": "选择一个花色，每轮开始时，你牌库中每有2张该花色的牌，本轮点数上限+1，本轮额外点数+1。",
        "assimilate_suit": "每轮开始时，若你牌库中所有牌花色相同，本轮额外点数+8。",
        "expand_army": "每当你获得1张卡牌，额外获得1张它的复制品。立刻获得1张带有附术·回溯的A。",
        "full_roster": "每轮开始时，你的牌库每有5张牌，本轮点数上限+2。",
        "attrition": "结算时，牌库中每有3张未抽出的牌，本轮额外点数+1。",
        "recruit_training": "点数上限-4。每当你获得1张牌，有50%概率使点数上限+1。",
        "enlist_check": "抽牌时，若你的牌库有≥12张牌，你可以查看3张牌，并从中选择1张作为本轮要抽的牌。",
        "one_is_three": "抽牌时，向你的牌库中洗入1张点数为3并带有随机附术的临时牌。",
        "dread_limit": "点数上限-5。抽牌时，所有玩家本轮点数上限+2。",
        "blood_exchange": "抽牌时，若这张牌是点数<5的数字牌，获得1巫术金块。若这张牌是点数≥5的数字牌，使这张牌点数-1。",
        "goliath": "点数上限+5。抽牌时，若这张牌是数字牌，你的点数+10。",
        "bluff_high": "点数上限+25。抽牌时，本轮点数上限-5。",
        "ill_gotten_gold": "每轮开始时，获得9巫术金块。抽牌时，失去2巫术金块。",
        "twins": "抽牌时，若抽到手牌中已有的点数，本轮额外点数+1。若未抽到手牌中已有的点数，本轮点数上限+1。",
        "crowd_gather": "额外点数+2。结算时，你的手牌每有5张牌，本轮额外点数+2，获得2巫术金块。",
        "revive_buff": "抽牌导致爆牌时，恢复1萝卜点，点数上限+2，获得3巫术金块（每轮限1次）。",
        "last_place_gold": "结算时，若你的手牌达到上限（15张），本轮额外点数+10。",
        "kings_portrait": "抽牌时，若你的手牌中只有肖像牌，本轮点数上限+3，获得1巫术金块（每轮限3次）。",
        "award_medal": "每轮开始时，若你的牌库中只有肖像牌，每有1张，本轮额外点数+1。获得该祝福时，删除2张非肖像牌。",
        "royal_marriage": "结算时，若你的手牌有≥2张肖像牌，本轮额外点数+3，获得3巫术金块。若没有，将你牌库中随机1张牌变为随机肖像牌。",
        "inheritance": "抽牌时，若你连续抽到肖像牌，本轮额外点数+3。若它无附术，额外赋予这张牌附术·黄金。",
        "kings_gift": "结算时，你的手牌每有1张肖像牌，获得2巫术金块。获得该祝福时，获得2张带有随机附术的肖像牌。",
        "three_demon_kings": "结算时，若你的手牌恰好为一张J、一张Q和一张K，将你的点数变为66，并恢复2萝卜点。",
        "gravity_of_7": "将你所有<7的数字牌点数+1，所有>7的数字牌点数-1。进入巫术商店时，再次发动。",
        "obsession_of_7": "结算时，若你的手牌中有7，赋予牌库随机1张牌附术·回溯。进入巫术商店时，你牌库中随机1张牌的点数变为7。",
        "liberation_of_7": "结算时，若你的点数恰好为21，将其翻倍，额外获得3巫术金块。",
        "expansion_of_7": "结算时，若你的手牌中只有7，获得2张带有随机附术的7。否则，将点数不为7的牌删除。",
        "elegy_of_7": "抽牌导致爆牌时，若点数≤24，阻止爆牌，将点数设置为21，并将牌库中随机1张牌的点数变为7。（每轮限1次）",
        "gift_of_7": "结算时，若你的手牌中有7，获得2巫术金块。若有≥2张7，赋予手牌中所有7附术·黄金。",
        "limit_expand": "点数上限+4。",
        "value_inflation": "额外点数+3。",
        "gold_proliferation": "结算时，巫术金块+3。",
        "rose_interfere": "点数上限+3。每轮开始时，将你牌库中最大的数字牌复制到所有其他玩家的牌库。",
        "tyrant": "抽牌导致爆牌时，若点数超出点数上限≥9点，本轮点数上限+10（每轮限1次）。",
        "elitism": "获得该祝福时，若你的牌库有≥12张牌，删除3张牌，获得3张带有随机附术的A。",
        "omen_mourning": "抽牌时，若这张牌为黑桃，本轮额外点数+1。结算时，若你的手牌中有≥3张黑桃牌，使你牌库中随机2张数字牌的点数-1。",
        "omen_unbridled": "抽牌时，若这张牌为梅花，本轮额外点数+1。结算时，若你的手牌中有≥3张梅花牌，获得1张带有附术·多彩的A。",
        "omen_order": "抽牌时，若这张牌为方片，本轮额外点数+1。结算时，若你的手牌中有≥3张方片牌，点数上限+1。",
        "omen_sincerity": "抽牌时，若这张牌为红桃，本轮额外点数+1。结算时，若你的手牌中有≥3张红桃牌，赋予你牌库中随机1张牌附术·多彩。",
    }
    assert {b["id"] for b in blessings} == set(expected)
    by_id = {b["id"]: b for b in blessings}
    for bid, exp_desc in expected.items():
        b = by_id[bid]
        assert b["description"] == exp_desc, (bid, b["description"])
        for forbidden in ("大牌流核心", "过渡与经济组件", "待下次", "慎拿", "流派"):
            assert forbidden not in b["description"], (bid, forbidden)
    # 未验证字段保持原样（tests/test_sim_m1.py 依赖）
    assert by_id["value_inflation"]["verified_ingame"] is False
    assert by_id["gold_proliferation"]["verified_ingame"] is False


def test_max_table_turns_19_and_official_r1_r2_tiering() -> None:
    default_cfg = SimRulesConfig()
    assert default_cfg.max_table_turns_per_round == 19
    assert default_cfg.blessing_pool_tiering == "uniform"

    db = BlessingDB(ROOT / "data" / "blessings.json")
    assert len(OFFICIAL_R1_STARTER_BLESSINGS) == 25

    # 1) 第 19 次出牌轮次结束后强制进入轮次结算与商店（turn_sync / sequential）
    for mode in ("turn_sync", "sequential"):
        cfg = SimRulesConfig(
            table_turn_mode=mode,
            max_table_turns_per_round=19,
            init_deck_size=30,
            shared_starter_deck_52=False,
            init_point_limit=100_000,
            regular_hand_limit=100,
            max_rounds=10,
            shop_time_limit_enabled=False,
        )
        env = WitchcraftBrawlEnv(cfg, db)
        env.reset(2026)
        steps = 0
        settled_at = None
        while env.state.phase == "TABLE" and steps < 200:
            actor = env.current_actor()
            assert actor is not None
            draw = Action(ActionType.DRAW)
            legal = env.legal_actions(actor)
            act = draw if draw in legal else Action(ActionType.STAND)
            _, _, _, info = env.step(actor, act)
            steps += 1
            if info.get("round_settled"):
                settled_at = steps
                break
        assert settled_at == 19 * 4, mode
        assert env.state.phase == "SHOP", mode
        assert env.state.round_num == 1, mode

    # 2) official_r1_r2：R1 仅刷出 25 条起始池，R2+ 可刷出非 R1 池祝福
    tier_cfg = SimRulesConfig(
        blessing_pool_mode="full51",
        blessing_pool_tiering="official_r1_r2",
    )

    def collect_ids(round_num: int, seeds: int = 60) -> set[str]:
        found: set[str] = set()
        for seed in range(seeds):
            env = WitchcraftBrawlEnv(tier_cfg, db)
            p0 = env.reset(10_000 + seed).players[0]
            items = env.shop_engine.generate_shop(
                p0, random.Random(seed), preserve_locked=False, round_num=round_num
            )
            for it in items:
                if it is None:
                    continue
                matched = db.match_name(it.title)
                if matched is not None:
                    found.add(matched["id"])
        return found

    r1_ids = collect_ids(round_num=1)
    r2_ids = collect_ids(round_num=2)
    assert r1_ids
    assert r1_ids <= set(OFFICIAL_R1_STARTER_BLESSINGS)
    assert r2_ids - set(OFFICIAL_R1_STARTER_BLESSINGS)


def test_official_r1_three_slot_pools_disjoint_and_slot_bound() -> None:
    slot0 = set(OFFICIAL_R1_SLOT0_BLESSINGS)
    slot1 = set(OFFICIAL_R1_SLOT1_BLESSINGS)
    slot2 = set(OFFICIAL_R1_SLOT2_BLESSINGS)
    assert len(slot0) == 9
    assert len(slot1) == 12
    assert len(slot2) == 4
    assert not (slot0 & slot1)
    assert not (slot0 & slot2)
    assert not (slot1 & slot2)
    assert len(slot0 | slot1 | slot2) == 25
    assert (slot0 | slot1 | slot2) == set(OFFICIAL_R1_STARTER_BLESSINGS)
    assert SimRulesConfig().blessing_pool_tiering == "uniform"

    db = BlessingDB(ROOT / "data" / "blessings.json")
    cfg = SimRulesConfig(
        blessing_pool_mode="full51",
        blessing_pool_tiering="official_r1_r2",
    )
    expected = (slot0, slot1, slot2)
    seen: list[set[str]] = [set(), set(), set()]
    for seed in range(40):
        env = WitchcraftBrawlEnv(cfg, db)
        p0 = env.reset(10_000 + seed).players[0]
        items = env.shop_engine.generate_shop(
            p0,
            random.Random(seed),
            preserve_locked=False,
            round_num=1,
        )
        assert len(items) == 3
        for slot_idx, item in enumerate(items):
            assert item is not None
            matched = db.match_name(item.title)
            assert matched is not None, (seed, slot_idx, item.title)
            bid = str(matched["id"])
            assert bid in expected[slot_idx], (seed, slot_idx, bid)
            seen[slot_idx].add(bid)
    assert all(seen)

    # 3) R2 slot 0 锁定 4 张基础经济祝福（18/18 实机确认），R3+ 解锁全池；变化卡权重 (0.20, 0.30, 0.50)
    r2_s0_seen: set[str] = set()
    r3_s0_seen: set[str] = set()
    for seed in range(40):
        env = WitchcraftBrawlEnv(cfg, db)
        p0 = env.reset(20_000 + seed).players[0]
        it2 = env.shop_engine.generate_shop(p0, random.Random(seed), preserve_locked=False, round_num=2)[0]
        assert it2 is not None
        m2 = db.match_name(it2.title)
        assert m2 is not None and m2["id"] in slot2
        r2_s0_seen.add(str(m2["id"]))
        it3 = env.shop_engine.generate_shop(p0, random.Random(seed + 999), preserve_locked=False, round_num=3)[0]
        assert it3 is not None
        m3 = db.match_name(it3.title)
        assert m3 is not None
        r3_s0_seen.add(str(m3["id"]))
    assert r2_s0_seen <= slot2
    assert r3_s0_seen - slot2

    from collections import Counter as _Counter
    from ui.game_client import build_rules_config as _build_rules_config

    w_cfg = _build_rules_config(pool_tiering="official_r1_r2")
    assert w_cfg.official_shop_weights_v2 is True
    assert w_cfg.change_card_weights is None
    se_w = WitchcraftBrawlEnv(w_cfg, db).shop_engine
    ch_rng = random.Random(12345)
    # 77 局实锤：槽 4 永远不出附术变化（50/50 花色/随机），满槽槽 2 为 3 种变化卡 1/3 等权
    ch_s4 = _Counter(se_w._make_change_item(4, ch_rng).title for _ in range(1000))
    assert ch_s4["附术变化"] == 0
    assert 430 <= ch_s4["随机变化"] <= 570
    assert 430 <= ch_s4["花色变化"] <= 570
    ch_s2 = _Counter(se_w._make_change_item(2, ch_rng).title for _ in range(1500))
    for k in ("附术变化", "花色变化", "随机变化"):
        assert 430 <= ch_s2[k] <= 570, f"slot2 {k}={ch_s2[k]}"


def test_auto_random_seed_and_lock_seed_toggle(tmp_path: Path) -> None:
    win = _make_window(tmp_path, difficulty="random", sims=4)
    try:
        dlg = win.settings_dialog
        assert 1 <= win.seed_value <= 9_999_999
        assert win.lock_seed is False
        assert dlg.chk_lock_seed.isChecked() is False
        assert win.chk_lock_seed is dlg.chk_lock_seed

        win.new_game()
        first = win.seed_value
        assert 1 <= first <= 9_999_999
        assert win.env.state.seed == first
        assert dlg.seed_spin.value() == first

        win.new_game()
        second = win.seed_value
        assert 1 <= second <= 9_999_999
        assert second != first
        assert win.env.state.seed == second
        assert dlg.seed_spin.value() == second

        dlg.chk_lock_seed.setChecked(True)
        assert win.lock_seed is True
        win.new_game()
        locked = win.seed_value
        assert locked == second
        win.new_game()
        assert win.seed_value == locked
        assert win.env.state.seed == locked

        dlg.chk_lock_seed.setChecked(False)
        assert win.lock_seed is False
        win.new_game()
        assert win.seed_value != locked
        assert win.env.state.seed == win.seed_value
    finally:
        win.close()


def test_table_ux_upgrades_and_shop_refresh_no_repeat(tmp_path: Path) -> None:
    # 1) 刷新不重复规则开关：默认 False 兼容旧单测；开启 True 后连续刷新 20 次 0 重复
    assert SimRulesConfig().shop_refresh_no_repeat is False
    db = BlessingDB(ROOT / "data" / "blessings.json")
    cfg = SimRulesConfig(
        blessing_pool_mode="full51",
        blessing_pool_tiering="official_r1_r2",
        shop_refresh_no_repeat=True,
    )
    env = WitchcraftBrawlEnv(cfg, db)
    p0 = env.reset(20261223).players[0]
    rng = random.Random(20261223)
    prev_items = env.shop_engine.generate_shop(p0, rng, preserve_locked=False, round_num=1)
    p0.shop_items = list(prev_items)
    p0.shop_locked = [False, False, False]
    for _ in range(20):
        prev_ids = {db.match_name(it.title)["id"] for it in p0.shop_items if it is not None}
        nxt_items = env.shop_engine.generate_shop(p0, rng, preserve_locked=True, round_num=1)
        nxt_ids = {db.match_name(it.title)["id"] for it in nxt_items if it is not None}
        assert not (prev_ids & nxt_ids), f"Refresh repeated unlocked blessing: {prev_ids & nxt_ids}"
        p0.shop_items = list(nxt_items)

    # 2) 单机版 9 项牌桌 UI/UX 升级全校验
    win = _make_window(tmp_path, difficulty="random", sims=4)
    try:
        assert win.env.config.shop_refresh_no_repeat is True
        win.new_game(seed=4096)

        # 中央无「轮到你了」与重复祝福标签，软A 位于底部，抽牌旁有爆牌率与候选列表
        assert "轮到你" not in win.center_disc.lbl_turn_hint.text()
        assert win.center_disc.lbl_turn_hint.isHidden() is True
        assert win.center_disc.lbl_tags is None
        assert "软A" in win.lbl_soft_ace.text()
        assert win.lbl_soft_ace.parent() is win.table_bottom
        assert "%" in win.lbl_draw_bust_rate.text()
        assert "可能：" in win.lbl_topdeck_reason.text() or "必抽：" in win.lbl_topdeck_reason.text()
        assert len(win.table_coach_card.lbl_reason.text().strip()) >= 12

        # 对手席位：竖向血条 + 4 圆角祝福格 + 教练开启显示简略牌型/关闭隐藏
        p1 = win.env.state.players[1]
        p1.blessing_ids.append("scavenger")
        win.refresh_ui()
        for seat in (1, 2, 3):
            w = win.opponent_seats[seat]
            assert w.hp_pips.orientation == "vertical"
            assert len(w.blessing_chips) == 4
            assert w.lbl_coach_brief.isHidden() is False
        assert win.opponent_seats[1].blessing_chips[0].text() == "食腐者"
        assert "点数上限+2" in win.opponent_seats[1].blessing_chips[0].toolTip()

        win.set_coach_enabled(False)
        for seat in (1, 2, 3):
            assert win.opponent_seats[seat].lbl_coach_brief.isHidden() is True
        win.set_coach_enabled(True)

        # 左上角上轮结算卡：R1 隐藏 -> 进 R2 后默认展开且每人一行(4行) -> 首次抽牌后自动收缩 -> 手点展开
        assert win.settlement_card.isHidden() is True
        win.btn_stand.click()
        assert win.env.state.phase == "SHOP"
        win.btn_shop_finish.click()
        assert win.env.state.phase == "TABLE"
        assert win.env.state.round_num == 2
        assert win.settlement_card.isHidden() is False
        assert win.settlement_card.is_expanded() is True
        assert len(win.settlement_card.row_lines()) == 4

        if win.btn_draw.isEnabled():
            win.btn_draw.click()
        else:
            win.btn_stand.click()
        assert win.settlement_card.is_expanded() is False
        win.settlement_card.btn_toggle_settlement.click()
        assert win.settlement_card.is_expanded() is True
    finally:
        win.close()


def test_r2_archetype_synergy_slot_and_standalone_default(tmp_path: Path) -> None:
    """校验 R2+ 第 2 槽(slot_index=1)流派定向联动保底机制及单机版默认开启。"""
    from sim import OFFICIAL_ARCHETYPE_POOLS

    db = BlessingDB(ROOT / "data" / "blessings.json")
    cfg = SimRulesConfig(
        blessing_pool_mode="full51",
        blessing_pool_tiering="official_r1_r2",
        shop_refresh_no_repeat=True,
        shop_archetype_synergy_slot=True,
    )
    env = WitchcraftBrawlEnv(cfg)
    env.reset(seed=2026)
    p0 = env.state.players[0]
    rng = random.Random(2026)

    # 1) 同花系：持有「变形」后，R2+ 每次进店/刷新，Slot 1 必出同花系剩余组件（且不重复上一手）
    p0.blessing_ids = ["morph_suit"]
    p0.shop_items = [None] * 5
    p0.shop_locked = [False] * 5
    seen_flush_slot1 = set()
    for _ in range(30):
        prev_s1 = (
            db.match_name(p0.shop_items[1].title)["id"]
            if p0.shop_items[1] is not None and db.match_name(p0.shop_items[1].title) is not None
            else None
        )
        items = env.shop_engine.generate_shop(p0, rng, preserve_locked=True, round_num=2)
        assert len(items) == 5
        s1 = items[1]
        assert s1 is not None
        matched = db.match_name(s1.title)
        assert matched is not None
        bid = matched["id"]
        assert bid in OFFICIAL_ARCHETYPE_POOLS["flush"]
        assert bid != "morph_suit"
        if prev_s1 is not None:
            assert bid != prev_s1
        seen_flush_slot1.add(bid)
        p0.shop_items = list(items)
    assert len(seen_flush_slot1) >= 4  # 能稳定刷出多种同花组件（集群/壮大/分支/汇聚/积累/同化）

    # 2) 777 系：持有「7的膨胀」后，R2+ Slot 1 必出 777 剩余组件
    p0.blessing_ids = ["expansion_of_7"]
    p0.shop_items = [None] * 5
    p0.shop_locked = [False] * 5
    for _ in range(15):
        items = env.shop_engine.generate_shop(p0, rng, preserve_locked=True, round_num=2)
        matched = db.match_name(items[1].title)
        assert matched is not None
        assert matched["id"] in OFFICIAL_ARCHETYPE_POOLS["seven"]
        assert matched["id"] != "expansion_of_7"
        p0.shop_items = list(items)

    # 3) 流派耗尽平滑回退：持有全部 3 张花色触发祝福时，不报错且平滑回退全池常规祝福
    p0.blessing_ids = ["crimson_form", "dark_humor", "parade_float"]
    p0.shop_items = [None] * 5
    p0.shop_locked = [False] * 5
    items = env.shop_engine.generate_shop(p0, rng, preserve_locked=True, round_num=2)
    assert items[1] is not None
    matched = db.match_name(items[1].title)
    assert matched is not None and matched["id"] not in set(p0.blessing_ids)

    # 4) 默认 SimRulesConfig 关闭（向后兼容旧单测与权重），单机版默认开启
    assert SimRulesConfig().shop_archetype_synergy_slot is False
    win = _make_window(tmp_path, difficulty="random", sims=4)
    try:
        assert win.env.config.shop_archetype_synergy_slot is True
        assert win.env.config.shop_archetype_synergy_slot_index == 1
    finally:
        win.close()


def test_revive_buff_and_tyrant_official_save_and_heal_order() -> None:
    """校验复生(+2包住点不算爆牌/每轮限1次/先回血再扣血)与暴君(+10包住点/与复生联动+12)全路径。"""
    from core.solver import solve_turn
    from sim.blessings_engine import add_card_to_hand

    db = BlessingDB(ROOT / "data" / "blessings.json")
    cfg = SimRulesConfig(blessing_pool_mode="full51")
    rng = random.Random(2026)

    # 1) 复生：上限21抽到23 -> +2变23包住点，不算爆牌、立刻回1血(8->9)+3金，且仍可继续操作
    env = WitchcraftBrawlEnv(cfg, db)
    st = env.reset(101)
    p0 = st.players[0]
    p0.blessing_ids = ["revive_buff"]
    p0.hp_carrot = 8
    p0.gold = 1
    p0.base_point_limit = 21
    p0.round_limit = 21
    p0.hand = [Card("10", Suit.SPADES), Card("7", Suit.HEARTS)]
    p0.remaining_deck = [Card("6", Suit.CLUBS)]

    # 抽前算牌器应识别 17+6=23<=21+2 不爆牌（0%爆牌率）
    sr_before = solve_turn(env.to_game_state(0))
    assert sr_before.immediate_bust_prob == 0.0

    res = add_card_to_hand(p0, Card("6", Suit.CLUBS), cfg, rng)
    assert res == {"busted": False, "saved_by": "revive_buff"}
    assert p0.is_busted is False and p0.decision_done is False
    assert p0.base_point_limit == 23 and p0.round_limit == 23
    assert p0.hp_carrot == 9 and p0.gold == 4

    # 同一轮已触发过复生：算牌器立即可见 revive_used_this_round=True -> 23+2=25 为 100% 爆牌
    p0.remaining_deck = [Card("2", Suit.DIAMONDS)]
    sr_after = solve_turn(env.to_game_state(0))
    assert sr_after.immediate_bust_prob == 1.0

    # 同一轮再次爆牌：不再重复触发复生，彻底爆牌
    res2 = add_card_to_hand(p0, Card("2", Suit.DIAMONDS), cfg, rng)
    assert res2 == {"busted": True, "saved_by": None}
    assert p0.is_busted is True and p0.decision_done is True
    assert p0.base_point_limit == 23 and p0.gold == 4 and p0.hp_carrot == 9

    # 残血 8->9 触发复生后输掉 R4（扣3）-> 剩 6 血
    for pl in st.players[1:]:
        pl.decision_done = True
        pl.is_busted = False
        pl.hand = [Card("10", Suit.DIAMONDS), Card("10", Suit.CLUBS)]
    st.round_num = 4
    env._settle_round()
    assert p0.hp_carrot == 6

    # 2) 暴君单独：21上限抽到30（超9>=9）-> +10变31包住点不算爆牌；仅超8(29)不触发
    env2 = WitchcraftBrawlEnv(cfg, db)
    st2 = env2.reset(102)
    pt = st2.players[0]
    pt.blessing_ids = ["tyrant"]
    pt.base_point_limit = 21
    pt.round_limit = 21
    pt.hand = [Card("10", Suit.SPADES), Card("10", Suit.HEARTS)]
    rt = add_card_to_hand(pt, Card("K", Suit.CLUBS), cfg, rng)
    assert rt == {"busted": False, "saved_by": "tyrant"}
    assert pt.is_busted is False and pt.round_limit == 31

    # 3) 暴君 + 复生联动：21上限抽到32（超11>=9）-> 暴君+10变31仍超1 -> 复生+2变33包住点救活！
    env3 = WitchcraftBrawlEnv(cfg, db)
    st3 = env3.reset(103)
    pc = st3.players[0]
    pc.blessing_ids = ["tyrant", "revive_buff"]
    pc.hp_carrot = 7
    pc.gold = 0
    pc.base_point_limit = 21
    pc.round_limit = 21
    pc.hand = [Card("10", Suit.SPADES), Card("10", Suit.HEARTS), Card("2", Suit.DIAMONDS)]
    rc = add_card_to_hand(pc, Card("K", Suit.CLUBS), cfg, rng)
    assert rc == {"busted": False, "saved_by": "revive_buff"}
    assert pc.is_busted is False and pc.round_limit == 33 and pc.base_point_limit == 23
    assert pc.hp_carrot == 8 and pc.gold == 3


def test_omen_four_blessings_small_pack_post_full_and_legacy_51_projection(tmp_path: Path) -> None:
    """校验 4 张昭示花色祝福、小牌牌包仅 2~6、满槽额外祝福槽 0/1，以及 51->55 旧权重零损失投影。"""
    from sim import OFFICIAL_ARCHETYPE_POOLS, OMEN_NEW_BLESSINGS
    from sim.blessings_engine import (
        DEFAULT_REGISTRY,
        add_card_to_hand,
        settle_player_post_effects,
    )
    from sim.rl_features import ACTION_DIM, STATE_DIM

    assert len(OMEN_NEW_BLESSINGS) == 4
    assert OMEN_NEW_BLESSINGS <= OFFICIAL_ARCHETYPE_POOLS["suit_trigger"]
    assert len(OFFICIAL_ARCHETYPE_POOLS["suit_trigger"]) == 7

    db = BlessingDB(ROOT / "data" / "blessings.json")
    cfg = SimRulesConfig(
        blessing_pool_mode="full51",
        blessing_pool_tiering="official_r1_r2",
        shop_archetype_synergy_slot=True,
    )
    rng = random.Random(20261223)

    # 1) 4 张昭示抽牌 +1 额外点 & 结算 ≥3 同花色效果（含多彩牌通用触发）
    # 昭示哀悼（黑桃）：抽黑桃 +1 额外点，结算 ≥3 黑桃 -> 牌库随机 2 张数字牌点数 -1
    env = WitchcraftBrawlEnv(cfg, db)
    p = env.reset(201).players[0]
    p.blessing_ids = ["omen_mourning"]
    p.hand = []
    p.deck_cards = [Card("8", Suit.HEARTS), Card("5", Suit.DIAMONDS), Card("K", Suit.CLUBS)]
    p.remaining_deck = list(p.deck_cards)
    p.round_extra_points = 0
    for c in (Card("2", Suit.SPADES), Card("3", Suit.SPADES), Card("4", Suit.CLUBS, enchantment="wild")):
        add_card_to_hand(p, c, cfg, rng)
    assert p.round_extra_points == 3
    settle_player_post_effects(p, cfg, rng, DEFAULT_REGISTRY)
    assert sorted(c.rank for c in p.deck_cards) == ["4", "7", "K"]

    # 昭示奔放（梅花）：结算 ≥3 梅花 -> 获得 1 张附术·多彩的 A
    p2 = env.reset(202).players[0]
    p2.blessing_ids = ["omen_unbridled"]
    p2.hand = []
    p2.deck_cards = [Card("5", Suit.HEARTS)]
    p2.remaining_deck = list(p2.deck_cards)
    p2.round_extra_points = 0
    for c in (Card("2", Suit.CLUBS), Card("3", Suit.CLUBS), Card("4", Suit.CLUBS)):
        add_card_to_hand(p2, c, cfg, rng)
    assert p2.round_extra_points == 3
    settle_player_post_effects(p2, cfg, rng, DEFAULT_REGISTRY)
    assert len(p2.deck_cards) == 2
    assert any(c.rank == "A" and c.enchantment == "wild" for c in p2.deck_cards)

    # 昭示规则（方片）：结算 ≥3 方片 -> 永久点数上限 +1
    p3 = env.reset(203).players[0]
    p3.blessing_ids = ["omen_order"]
    p3.hand = []
    p3.base_point_limit = 21
    p3.round_limit = 21
    p3.round_extra_points = 0
    for c in (Card("2", Suit.DIAMONDS), Card("3", Suit.DIAMONDS), Card("4", Suit.DIAMONDS)):
        add_card_to_hand(p3, c, cfg, rng)
    assert p3.round_extra_points == 3
    settle_player_post_effects(p3, cfg, rng, DEFAULT_REGISTRY)
    assert p3.base_point_limit == 22

    # 昭示赤诚（红桃）：结算 ≥3 红桃 -> 牌库随机 1 张赋予附术·多彩
    p4 = env.reset(204).players[0]
    p4.blessing_ids = ["omen_sincerity"]
    p4.hand = []
    p4.deck_cards = [Card("6", Suit.SPADES)]
    p4.remaining_deck = list(p4.deck_cards)
    p4.round_extra_points = 0
    for c in (Card("2", Suit.HEARTS), Card("3", Suit.HEARTS), Card("4", Suit.HEARTS)):
        add_card_to_hand(p4, c, cfg, rng)
    assert p4.round_extra_points == 3
    settle_player_post_effects(p4, cfg, rng, DEFAULT_REGISTRY)
    assert p4.deck_cards[0].enchantment == "wild"

    # 2) 小牌牌包严格仅含 2~6（不含 A）
    for _ in range(40):
        cands = env.shop_engine.generate_pack_candidates("小牌牌包", rng)
        assert len(cands) == 3
        assert all(c.rank in ("2", "3", "4", "5", "6") for c in cands)

    # 3) 满 4/4 槽后 5 槽模板：额外祝福仅出现在槽 0 或槽 1，槽 2/4 固定变化卡，槽 3 固定牌包
    for tmpl, _w in cfg.post_full_shelf_templates_5:
        assert tmpl[2] == "change" and tmpl[3] == "pack" and tmpl[4] == "change"
        assert tmpl[0] in ("pack", "extra_blessing")
        assert tmpl[1] in ("pack", "extra_blessing")

    # 4) 旧版 51 祝福权重 (177/136) 与旧特征 (181/140, 189/140) 加载均自动无损投影到当前 (STATE_DIM/ACTION_DIM)
    assert STATE_DIM == 297 and ACTION_DIM == 140
    legacy_net = ActorCriticNet(state_dim=177, action_dim=136, h1=16, h2=8, seed=9, scope="shop")
    legacy_path = tmp_path / "legacy_51.npz"
    legacy_net.save(legacy_path)
    upgraded = ActorCriticNet.load(legacy_path)
    assert upgraded.state_dim == STATE_DIM and upgraded.action_dim == ACTION_DIM
    assert upgraded.extra_meta.get("upgraded_from_51") is True

    legacy_181 = ActorCriticNet(state_dim=181, action_dim=140, h1=16, h2=8, seed=10, scope="shop")
    legacy_181_path = tmp_path / "legacy_181.npz"
    legacy_181.save(legacy_181_path)
    upgraded_181 = ActorCriticNet.load(legacy_181_path)
    assert upgraded_181.state_dim == STATE_DIM and upgraded_181.action_dim == ACTION_DIM
    import numpy as np

    rng_chk = np.random.default_rng(123)
    s_old = rng_chk.standard_normal(181)
    s_new = np.concatenate([s_old, rng_chk.standard_normal(STATE_DIM - 181)])
    a_chk = rng_chk.standard_normal((4, ACTION_DIM))
    assert np.allclose(legacy_181.action_logits(s_old, a_chk), upgraded_181.action_logits(s_new, a_chk), atol=1e-12)
    assert abs(legacy_181.value(s_old) - upgraded_181.value(s_new)) < 1e-12

    # 如果真实 v4 权重存在，也一并校验可直接无报错加载
    v4_path = ROOT / "models" / "m3b_shop_v4_r2syn_256.npz"
    if v4_path.exists():
        v4_up = ActorCriticNet.load(v4_path)
        assert v4_up.state_dim == STATE_DIM and v4_up.action_dim == ACTION_DIM


def test_busted_flat_3_gold_ismcts_once_used_soft_ace_and_replay(tmp_path: Path) -> None:
    """校验 4 项实机/UI 修正：
    1) 只要场上有人没爆，所有爆牌者一律只拿 3 金（不再顺延拿 4~5 金）；
    2) ISMCTS 完整继承 once_per_round_used，已用完防爆祝福时不再把必爆抽牌误判为 100% 赢；
    3) 软A 精确区分几张仍按 11 点、几张已降为 1 点；
    4) 顶栏 📜 复盘按钮与逐手记录/复制功能。
    """
    from sim.ismcts import ISMCTSConfig, TableISMCTSSolver

    db = BlessingDB(ROOT / "data" / "blessings.json")

    # 1) 爆牌固定 3 金：1 人未爆 + 3 人爆 -> [6, 3, 3, 3]；2 人未爆 + 2 人爆 -> [6, 5, 3, 3]
    for case_specs, expected in [
        (
            [(21, False), (0, True), (0, True), (0, True)],
            [6, 3, 3, 3],
        ),
        (
            [(21, False), (18, False), (0, True), (0, True)],
            [6, 5, 3, 3],
        ),
        (
            [(21, False), (21, False), (0, True), (0, True)],
            [6, 6, 3, 3],
        ),
    ]:
        env = WitchcraftBrawlEnv(SimRulesConfig(loser_gold_mode="rank_gradient"), db)
        st = env.reset(77)
        for idx, (sc, is_b) in enumerate(case_specs):
            pl = st.players[idx]
            pl.gold = 0
            pl.decision_done = True
            pl.is_busted = is_b
            pl.hand = []
            pl.score_override = sc if not is_b else 0
            pl.score_override_hand_len = 0
        env._settle_round()
        got = [st.last_round_summary["gold_gains"][i] for i in range(4)]
        assert got == expected, f"Expected {expected}, got {got}"

    # 2) ISMCTS 继承 once_per_round_used：本轮命结已用完 + 停牌 20 稳赢 18 + 余牌全 10 必爆
    cfg = SimRulesConfig(blessing_pool_mode="full51", table_turn_mode="turn_sync")
    env2 = WitchcraftBrawlEnv(cfg, db)
    st2 = env2.reset(88)
    p0 = st2.players[0]
    p0.blessing_ids = ["fate_knot"]
    p0.once_per_round_used = {"fate_knot"}
    p0.round_limit = 21
    p0.base_point_limit = 21
    p0.hand = [Card("10", Suit.SPADES), Card("10", Suit.HEARTS)]
    p0.remaining_deck = [Card("10", Suit.CLUBS), Card("10", Suit.DIAMONDS)]
    p0.decision_done = False
    p0.is_busted = False
    for opp in st2.players[1:]:
        opp.blessing_ids = []
        opp.hand = [Card("10", Suit.SPADES), Card("8", Suit.CLUBS)]
        opp.decision_done = True
        opp.is_busted = False
    env2._capture_turn_visible_snapshot()
    obs = env2.observe(0, mode="public")
    assert "fate_knot" in obs.once_per_round_used
    solver = TableISMCTSSolver(db, cfg, ISMCTSConfig(num_simulations=40))
    res = solver.search(obs, [Action(ActionType.DRAW), Action(ActionType.STAND)], random.Random(42))
    assert res.best_action == Action(ActionType.STAND)
    assert res.action_stats[Action(ActionType.STAND)].win_rate == 1.0
    assert res.action_stats[Action(ActionType.DRAW)].bust_rate == 1.0
    assert res.action_stats[Action(ActionType.DRAW)].win_rate == 0.0

    # 3) 软A 精确分层显示 + 4) 顶栏 📜 复盘与逐手记录
    win = _make_window(tmp_path, difficulty="random", sims=4)
    try:
        win.new_game(seed=5150)
        p0_ui = win.env.state.players[0]
        p0_ui.round_limit = 21
        p0_ui.round_score_bonus = 0
        # 两张 A + 5 -> 1 张=11 点，1 张已降 1 点（总计 17，还可再降 1 张防爆）
        p0_ui.hand = [Card("A", Suit.SPADES), Card("A", Suit.HEARTS), Card("5", Suit.CLUBS)]
        win.refresh_ui()
        txt_mix = win.lbl_soft_ace.text()
        assert "共 2 张" in txt_mix and "1 张=11点" in txt_mix and "1 张已降1点" in txt_mix

        # 两张 A + 10 -> 0 张=11 点，全部 2 张已降 1 点（总计 12，已无软A兜底）
        p0_ui.hand = [Card("A", Suit.SPADES), Card("A", Suit.HEARTS), Card("10", Suit.CLUBS)]
        win.refresh_ui()
        txt_all1 = win.lbl_soft_ace.text()
        assert "共 2 张" in txt_all1 and "0 张=11点" in txt_all1 and "全部 2 张已降1点" in txt_all1

        # 提交一步操作并打开 📜 复盘弹窗，验证有逐手记录
        assert win.btn_replay.text() == "📜 复盘"
        legal = win.env.legal_actions(0)
        assert legal
        win.submit_human_action(legal[0])
        assert any("你执行:" in e for e in win.battle_entries)
        win.open_battle_report()
        assert win.battle_report_dialog.isVisible()
        assert "你执行:" in win.battle_report_dialog.txt_report.toPlainText()
        win.battle_report_dialog.hide()
    finally:
        win.close()


def test_busted_settlement_post_effects_expansion_of_7_and_demon_heal() -> None:
    """校验官服爆牌照常触发结算祝福、7的膨胀删非7后按剩牌算分/爆牌不复活、三位魔王回2血与加牌不翻倍。"""
    db = BlessingDB(ROOT / "data" / "blessings.json")
    cfg = SimRulesConfig(blessing_pool_mode="full51")

    # 1) 爆牌仍触发众魂(>=4手牌全贴附术)、集群同花(+4金)、7的赠物(+2金/贴黄金)、昭示规则(+1永久上限)
    env = WitchcraftBrawlEnv(cfg, db)
    st = env.reset(2026)
    p0 = st.players[0]
    p0.blessing_ids = ["all_souls", "cluster_flush", "gift_of_7", "omen_order"]
    p0.gold = 0
    p0.base_point_limit = 21
    p0.round_limit = 21
    p0.is_busted = True
    p0.decision_done = True
    p0.hand = [
        Card("7", Suit.DIAMONDS),
        Card("7", Suit.DIAMONDS),
        Card("5", Suit.DIAMONDS),
        Card("8", Suit.DIAMONDS),
    ]
    p0.remaining_deck = [Card("2", Suit.SPADES)]
    p0.discarded = []
    p0.deck_cards = list(p0.hand) + list(p0.remaining_deck)
    for opp in st.players[1:]:
        opp.decision_done = True
        opp.is_busted = False
        opp.hand = [Card("10", Suit.SPADES), Card("9", Suit.HEARTS)]
    env._settle_round()
    # 爆牌得分仍为 0、仍判爆牌且只拿保底 3 金 + 集群 4 金 + 7的赠物 2 金 = 9 金
    assert st.last_round_summary["scores"][0] == 0
    assert st.last_round_summary["busted"][0] is True
    assert st.last_round_summary["gold_gains"][0] == 3
    assert p0.gold == 3 + 4 + 2
    assert p0.base_point_limit == 22  # 昭示规则 >=3 方片永久上限 +1
    # 众魂给原本 4 张手牌全部贴上附术（其中两张 7 被 7的赠物贴成黄金），且回笼牌库总张数守恒为 5 张
    assert len(p0.deck_cards) == 5
    sevens = [c for c in p0.deck_cards if c.rank == "7"]
    assert len(sevens) == 2 and all(c.enchantment == "gold" for c in sevens)
    assert sum(1 for c in p0.deck_cards if c.enchantment is not None) == 4

    # 2) 7的膨胀：未爆牌但手牌全非7 -> 先删掉非7牌，结算点数按删后剩牌归 0 变倒数！
    env2 = WitchcraftBrawlEnv(cfg, db)
    st2 = env2.reset(2027)
    q0 = st2.players[0]
    q0.blessing_ids = ["expansion_of_7"]
    q0.is_busted = False
    q0.decision_done = True
    q0.round_extra_points = 0
    q0.hand = [Card("10", Suit.SPADES), Card("9", Suit.HEARTS)]
    q0.remaining_deck = [Card("7", Suit.CLUBS), Card("3", Suit.DIAMONDS)]
    q0.discarded = []
    q0.deck_cards = list(q0.hand) + list(q0.remaining_deck)
    for opp in st2.players[1:]:
        opp.decision_done = True
        opp.is_busted = False
        opp.hand = [Card("5", Suit.SPADES), Card("5", Suit.CLUBS)]
    env2._settle_round()
    assert st2.last_round_summary["busted"][0] is False
    assert st2.last_round_summary["scores"][0] == 0  # 19分非7被删光 -> 0分倒数扣血
    assert st2.last_round_summary["damages"][0] > 0
    assert len(q0.deck_cards) == 2  # 删掉两张手牌，只剩原 remaining_deck 的 7 和 3

    # 3) 7的膨胀：爆牌时照常删非7，但绝不会复活（依然爆牌、0分、扣血、拿3金）
    env3 = WitchcraftBrawlEnv(cfg, db)
    st3 = env3.reset(2028)
    r0 = st3.players[0]
    r0.blessing_ids = ["expansion_of_7"]
    r0.is_busted = True
    r0.decision_done = True
    r0.hand = [Card("7", Suit.SPADES), Card("10", Suit.HEARTS), Card("8", Suit.CLUBS)]
    r0.remaining_deck = [Card("2", Suit.DIAMONDS)]
    r0.discarded = []
    r0.deck_cards = list(r0.hand) + list(r0.remaining_deck)
    for opp in st3.players[1:]:
        opp.decision_done = True
        opp.is_busted = False
        opp.hand = [Card("5", Suit.SPADES)]
    env3._settle_round()
    assert st3.last_round_summary["busted"][0] is True
    assert st3.last_round_summary["scores"][0] == 0
    assert st3.last_round_summary["gold_gains"][0] == 3
    assert sorted(c.rank for c in r0.deck_cards) == ["2", "7"]

    # 4) 三位魔王 J/Q/K 恢复 2 萝卜点 + 昭示奔放/7的膨胀加牌回笼不双倍复制手牌
    env4 = WitchcraftBrawlEnv(cfg, db)
    st4 = env4.reset(2029)
    s0 = st4.players[0]
    s0.blessing_ids = ["three_demon_kings", "omen_unbridled"]
    s0.hp_carrot = 6
    s0.hp_max = 10
    s0.round_limit = 35
    s0.is_busted = False
    s0.decision_done = True
    s0.hand = [Card("J", Suit.CLUBS), Card("Q", Suit.CLUBS), Card("K", Suit.CLUBS)]
    s0.remaining_deck = [Card("2", Suit.SPADES)]
    s0.discarded = []
    s0.deck_cards = list(s0.hand) + list(s0.remaining_deck)
    for opp in st4.players[1:]:
        opp.decision_done = True
        opp.is_busted = False
        opp.hand = [Card("10", Suit.SPADES), Card("10", Suit.HEARTS)]
    env4._settle_round()
    assert st4.last_round_summary["scores"][0] >= 66
    assert s0.hp_carrot == 8  # 6 + 2 = 8（赢轮无扣血）
    # 原 4 张 + 昭示奔放 1 张多彩 A = 精准 5 张（绝不重复复制手牌！）
    assert len(s0.deck_cards) == 5


def test_four_personas_legacy_pool_and_mixed_seat_table(tmp_path: Path) -> None:
    """校验四档拟人难度（神/大师/凡人[含旧规速攻池]/小能猫）+ 逐席混编桌 + sim/personas 零 GUI 隔离。"""
    import subprocess
    from sim import (
        ACTION_DIM,
        STATE_DIM,
        CatBot,
        GodBot,
        MasterBot,
        MortalBot,
        run_match,
    )
    from ui.asset_loader import discover_legacy_ai_pool

    # 1) sim/personas.py 零 GUI/OCR/Torch 导入隔离
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import sim.personas as sp; "
            "bad=[m for m in ('PyQt6','cv2','rapidocr','torch') if m in sys.modules]; "
            "assert not bad, bad; print('PERSONA_ISO_OK')",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PERSONA_ISO_OK" in proc.stdout

    # 2) 构建临时主模型 + legacy_pool 历史池并验证扫描与四档全流程打满终局
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    legacy_dir = models_dir / "legacy_pool"
    legacy_dir.mkdir()
    main_net = ActorCriticNet(state_dim=STATE_DIM, action_dim=ACTION_DIM, h1=16, h2=8, seed=1, scope="shop")
    main_path = models_dir / "m3b_full_v8_az_384.npz"
    main_net.save(main_path)
    v4_net = ActorCriticNet(state_dim=STATE_DIM, action_dim=ACTION_DIM, h1=16, h2=8, seed=2, scope="shop")
    v4_path = legacy_dir / "m3b_shop_v4_r2syn_256.npz"
    v4_net.save(v4_path)

    pool_entries = discover_legacy_ai_pool(models_dir, exclude_path=str(main_path))
    assert any(tag == "v4" for tag, _p in pool_entries)

    db = BlessingDB(ROOT / "data" / "blessings.json")
    cfg = SimRulesConfig(blessing_pool_mode="full51", table_turn_mode="turn_sync")
    env = WitchcraftBrawlEnv(cfg, db)
    # 强制测出 MortalBot 两种子风格（legacy_aggro 与 casual）
    m_legacy = MortalBot(db, cfg, legacy_pool=[("v4", v4_net)], env=env, persona_seed=10, legacy_prob=1.0)
    m_casual = MortalBot(db, cfg, legacy_pool=[("v4", v4_net)], env=env, persona_seed=10, legacy_prob=0.0)
    assert m_legacy.sub_style == "legacy_aggro" and "v4" in m_legacy.persona_label
    assert m_casual.sub_style == "casual" and m_casual.persona_label == "🧑 凡人"

    policies = {
        0: GodBot(db, cfg, main_net, env=env, ismcts_sims=6),
        1: MasterBot(db, cfg, main_net, env=env, ismcts_sims=4),
        2: m_legacy,
        3: CatBot(db),
    }
    summary = run_match(env, policies, seed=20261225)
    assert env.state.done is True
    assert len(summary["winner_seats"]) >= 1

    # 3) UI 逐席混编桌：P1=神 / P2=大师 / P3=小能猫，检查牌桌席位徽章与 CLI --mixed
    win = WitchcraftGoWindow(
        asset_root=_make_assets_dir(tmp_path),
        models_dir=models_dir,
        initial_seat_difficulties={1: "god", 2: "master", 3: "cat"},
        coach_ismcts_sims=4,
    )
    try:
        assert win.mixed_seats is True
        assert isinstance(win._bots[1], GodBot)
        assert isinstance(win._bots[2], MasterBot)
        assert isinstance(win._bots[3], CatBot)
        assert "神" in win.opponent_seats[1].lbl_diff_badge.text()
        assert "大师" in win.opponent_seats[2].lbl_diff_badge.text()
        assert "小能猫" in win.opponent_seats[3].lbl_diff_badge.text()
        # 切到凡人后成功加载 legacy_pool 提示
        win.set_difficulty("mortal")
        assert isinstance(win._bots[1], MortalBot)
        assert len(win._legacy_pool_entries) >= 1
    finally:
        win.close()

    parsed = _parse_cli_args(["--difficulty", "master", "--mixed"])
    assert parsed.difficulty == "master" and parsed.mixed is True
