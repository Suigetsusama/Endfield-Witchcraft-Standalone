from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import subprocess
import sys

import pytest
from PyQt6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import Card, ShopItem, Suit
from sim import Action, ActionType, M2_IMPLEMENTED_BLESSINGS
from ui.sim_playground import SimPlaygroundWindow


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _assert_card_conservation(win: SimPlaygroundWindow) -> None:
    for p in win.env.state.players:
        pending = 0
        if p.pending_choice is not None and p.pending_choice.kind in ("TABLE_REWIND", "TABLE_ENLIST"):
            pending = len(p.pending_choice.cards)
        total = len(p.hand) + len(p.remaining_deck) + len(p.discarded) + pending
        assert total == len(p.deck_cards), (
            f"Seat {p.seat} card conservation failed: {total} != {len(p.deck_cards)}"
        )


def _sync_button_matches_legal(win: SimPlaygroundWindow) -> None:
    legal = set(win.env.legal_actions(0)) if (not win.env.state.done and win.env.current_actor() == 0) else set()
    p0 = win.env.state.players[0]
    if win.env.state.phase == "TABLE":
        if p0.pending_choice is None:
            assert win.btn_draw.isEnabled() == (Action(ActionType.DRAW) in legal)
            assert win.btn_stand.isEnabled() == (Action(ActionType.STAND) in legal)
        elif p0.pending_choice.kind == "TABLE_REWIND":
            assert win.btn_rewind_keep.isEnabled() == (Action(ActionType.REWIND_KEEP) in legal)
            assert win.btn_rewind_discard.isEnabled() == (Action(ActionType.REWIND_DISCARD) in legal)
        elif p0.pending_choice.kind == "TABLE_ENLIST":
            for i in range(len(p0.pending_choice.cards)):
                assert win.enlist_buttons[i].isEnabled() == (Action(ActionType.ENLIST_PICK, i) in legal)


def test_playground_launches_and_renders_turn_sync_and_sequential():
    _app = _get_app()
    win = SimPlaygroundWindow()
    try:
        assert win.windowTitle() == "《巫术乱斗》Headless 模拟器 · 规则实测交互台"
        assert win.env.config.table_turn_mode == "turn_sync"
        assert win.combo_mode.currentData() == "turn_sync"
        assert win.env.state.phase == "TABLE"
        assert win.center_stack.currentIndex() == 0
        assert win.combo_sandbox_blessing.count() == len(M2_IMPLEMENTED_BLESSINGS) == 29

        p0 = win.env.state.players[0]
        assert len(p0.hand) == 1
        assert win.hand_flow.count() == 1
        assert "P0" in win.lbl_status.text()
        _sync_button_matches_legal(win)
        _assert_card_conservation(win)
        assert hasattr(win, "lbl_topdeck_candidates")
        assert "普通蓝背" in win.lbl_topdeck_candidates.text()

        # Toggle God View and check opponent secret cards render
        win.chk_god_view.setChecked(True)
        assert not win.opponent_cards[1].god_box.isHidden()
        win.chk_god_view.setChecked(False)
        assert win.opponent_cards[1].god_box.isHidden()

        # Switch to sequential mode
        seq_idx = win.combo_mode.findData("sequential")
        assert seq_idx >= 0
        win.combo_mode.setCurrentIndex(seq_idx)
        assert win.env.config.table_turn_mode == "sequential"
        assert win.env.state.phase == "TABLE"
        assert win.center_stack.currentIndex() == 0
        assert win.hand_flow.count() == len(win.env.state.players[0].hand)
        _sync_button_matches_legal(win)
        _assert_card_conservation(win)
    finally:
        win.close()


def test_playground_human_actions_table_to_shop_and_buy_refresh():
    _app = _get_app()
    win = SimPlaygroundWindow()
    try:
        win.new_game(seed=1024)
        _assert_card_conservation(win)

        # Draw once if legal, then stand to reach SHOP
        if win.btn_draw.isEnabled():
            win.btn_draw.click()
            _assert_card_conservation(win)
            p0 = win.env.state.players[0]
            if p0.pending_choice is not None and p0.pending_choice.kind == "TABLE_REWIND":
                win.btn_rewind_discard.click()
                _assert_card_conservation(win)
            elif p0.pending_choice is not None and p0.pending_choice.kind == "TABLE_ENLIST":
                win.enlist_buttons[0].click()
                _assert_card_conservation(win)

        if win.env.state.phase == "TABLE" and not win.env.state.players[0].decision_done:
            assert win.btn_stand.isEnabled()
            win.btn_stand.click()
            _assert_card_conservation(win)

        assert win.env.state.phase == "SHOP"
        assert win.center_stack.currentIndex() == 1
        assert win.shop_stack.currentIndex() == 0

        p0 = win.env.state.players[0]
        # R1 固定 3 槽纯常规祝福；界面预建 5 槽控件但仅显示 3 张。
        assert len(p0.shop_items) == 3
        assert all(it is not None for it in p0.shop_items)
        assert len(win.shop_slot_cards) == 5
        assert sum(1 for c in win.shop_slot_cards if not c.isHidden()) == 3
        assert all(
            win.env.db.match_name(it.title) is not None
            for it in p0.shop_items
            if it is not None
        )

        # Give extra gold so we can test lock, refresh escalation, and buying
        win.btn_sandbox_gold.click()
        assert p0.gold >= 10

        # Lock slot 0 and verify locked item is preserved across free refresh (0 -> 1)
        locked_title = p0.shop_items[0].title
        win.shop_lock_buttons[0].click()
        assert p0.shop_locked[0] is True
        assert "解锁" in win.shop_lock_buttons[0].text()
        assert "0" in win.btn_shop_refresh.text()

        win.btn_shop_refresh.click()
        assert p0.shop_refresh_count == 1
        assert p0.shop_items[0] is not None
        assert p0.shop_items[0].title == locked_title
        assert "1" in win.btn_shop_refresh.text()

        # Unlock slot 0 and refresh again (1 -> 2)
        win.shop_lock_buttons[0].click()
        assert p0.shop_locked[0] is False
        win.btn_shop_refresh.click()
        assert p0.shop_refresh_count == 2
        assert "2" in win.btn_shop_refresh.text()

        # Buy first buyable item (R1 regular blessing)
        bought = False
        for idx in range(len(p0.shop_items)):
            if win.shop_buy_buttons[idx].isEnabled():
                win.shop_buy_buttons[idx].click()
                bought = True
                break
        assert bought
        _assert_card_conservation(win)

        # Grant remaining regular blessings up to 4/4 via sandbox.
        for bid in ("scavenger", "siege_city", "perpetual_check", "limit_expand", "crimson_form"):
            if win.env.shop_engine.count_regular_slots(p0) >= 4:
                break
            if bid not in p0.blessing_ids:
                b_idx = win.combo_sandbox_blessing.findData(bid)
                if b_idx >= 0:
                    win.combo_sandbox_blessing.setCurrentIndex(b_idx)
                    win.btn_sandbox_grant_blessing.click()
        assert win.env.shop_engine.count_regular_slots(p0) == 4

        # 实机 R1 即使已满 4/4，刷新后仍固定 3 槽纯常规祝福。
        win.btn_sandbox_gold.click()
        assert win.btn_shop_refresh.isEnabled()
        win.btn_shop_refresh.click()
        assert len(p0.shop_items) == 3
        assert all(
            it is not None and win.env.db.match_name(it.title) is not None
            for it in p0.shop_items
        )
        assert sum(1 for c in win.shop_slot_cards if not c.isHidden()) == 3

        # Finish R1 shop -> R2 TABLE -> all stand -> R2 5 槽满槽商店。
        assert win.btn_shop_finish.isEnabled()
        win.btn_shop_finish.click()
        _assert_card_conservation(win)
        assert win.env.state.round_num == 2
        assert win.env.state.phase == "TABLE"
        assert win.center_stack.currentIndex() == 0

        guard = 0
        while win.env.state.phase == "TABLE" and guard < 120:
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
            elif win.btn_stand.isEnabled():
                win.btn_stand.click()
            else:
                break
            _assert_card_conservation(win)

        assert win.env.state.phase == "SHOP"
        assert win.env.state.round_num == 2
        p0 = win.env.state.players[0]
        assert len(p0.shop_items) == 5
        assert all(it is not None for it in p0.shop_items)
        assert sum(1 for c in win.shop_slot_cards if not c.isHidden()) == 5

        # 满 4/4 的 R2+ 5 槽不再出现常规祝福，只出现牌包/变化卡/额外祝福。
        titles = [it.title for it in p0.shop_items if it is not None]
        assert any(win.env._is_change_card(t) for t in titles)
        cats = []
        for it in p0.shop_items:
            assert it is not None
            matched = win.env._match_shop_blessing(it)
            if matched is not None:
                assert matched.get("occupies_slot", True) is False
                cats.append("extra")
            elif win.env._is_change_card(it.title):
                cats.append("change")
            else:
                assert "牌包" in it.title
                cats.append("pack")
        assert set(cats).issubset({"extra", "change", "pack"})
    finally:
        win.close()


def test_playground_sandbox_rewind_siege_city_live_verification():
    _app = _get_app()
    win = SimPlaygroundWindow()
    try:
        win.new_game(seed=777)
        p0 = win.env.state.players[0]

        # Grant siege_city via sandbox UI controls
        siege_idx = win.combo_sandbox_blessing.findData("siege_city")
        assert siege_idx >= 0
        win.combo_sandbox_blessing.setCurrentIndex(siege_idx)
        win.btn_sandbox_grant_blessing.click()
        assert "siege_city" in p0.blessing_ids

        # Topdeck ♥10(rewind) via sandbox UI controls
        r_idx = win.combo_sandbox_rank.findData("10")
        s_idx = win.combo_sandbox_suit.findData(Suit.HEARTS)
        e_idx = win.combo_sandbox_ench.findData("rewind")
        assert r_idx >= 0 and s_idx >= 0 and e_idx >= 0
        win.combo_sandbox_rank.setCurrentIndex(r_idx)
        win.combo_sandbox_suit.setCurrentIndex(s_idx)
        win.combo_sandbox_ench.setCurrentIndex(e_idx)
        win.btn_sandbox_topdeck.click()

        limit_before = p0.round_limit
        deck_total_before = len(p0.deck_cards)
        assert p0.remaining_deck[0].rank == "10"
        assert p0.remaining_deck[0].suit == Suit.HEARTS
        assert p0.remaining_deck[0].enchantment == "rewind"

        # Draw -> triggers TABLE_REWIND
        assert win.btn_draw.isEnabled()
        win.btn_draw.click()
        assert win.env.state.phase == "TABLE"
        assert p0.pending_choice is not None
        assert p0.pending_choice.kind == "TABLE_REWIND"
        assert win.action_stack.currentIndex() == 1
        assert win.btn_rewind_discard.isEnabled()

        # Discard via rewind -> +4 limit kept, not busted, 100% card conservation
        win.btn_rewind_discard.click()
        assert p0.pending_choice is None
        assert p0.is_busted is False
        assert p0.round_limit == limit_before + 4
        assert len(p0.deck_cards) == deck_total_before
        _assert_card_conservation(win)

        log_txt = win.log_view.toPlainText()
        assert "夺城" in log_txt
        assert "+4" in log_txt
        assert "回溯弃置" in log_txt
    finally:
        win.close()


def test_playground_can_finish_full_match_and_sim_remains_gui_free():
    _app = _get_app()
    win = SimPlaygroundWindow()
    try:
        win.new_game(seed=2026)
        guard = 0
        while not win.env.state.done and guard < 400:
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
                elif win.btn_stand.isEnabled():
                    win.btn_stand.click()
            elif win.env.state.phase == "SHOP":
                if p0.pending_choice is not None:
                    if p0.pending_choice.kind == "SHOP_PACK":
                        win.btn_pack_skip.click()
                    elif p0.pending_choice.kind == "SHOP_TARGET":
                        win.btn_target_skip.click()
                    elif p0.pending_choice.kind == "SHOP_CHANGE_EFFECT":
                        win.btn_effect_skip.click()
                else:
                    win.btn_shop_finish.click()
            _assert_card_conservation(win)

        assert win.env.state.done is True
        assert win.env.state.phase == "DONE"
        assert win.center_stack.currentIndex() == 2
        assert win.done_table.rowCount() == 4
        assert "第 1 名" in win.done_table.item(0, 0).text()
    finally:
        win.close()

    # Subprocess isolation check: importing sim must not import GUI or OCR modules
    code = (
        "import sys; "
        "import sim, sim.config, sim.state, sim.blessings_engine, sim.shop_engine, "
        "sim.env, sim.agents, sim.replay_calibrator; "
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

    assert not (ROOT / "data" / "discovered_blessings.json").exists()


def test_playground_topdeck_skin_preview_and_exact_lock():
    _app = _get_app()
    win = SimPlaygroundWindow()
    try:
        seq_idx = win.combo_mode.findData("sequential")
        assert seq_idx >= 0
        win.combo_mode.setCurrentIndex(seq_idx)
        win.new_game(seed=777)
        p0 = win.env.state.players[0]
        win.refresh_ui()

        # 普通蓝背牌堆顶：列出已排除附术牌数量与普通候选。
        txt_plain = win.lbl_topdeck_candidates.text()
        assert "普通蓝背" in txt_plain
        assert "已排除" in txt_plain
        assert "普通" in win.topdeck_back_label.text()

        # 牌库中存在 1 张非顶牌黄金附术 -> 普通蓝背反推必须排除它。
        gold = Card("7", Suit.HEARTS, enchantment="gold")
        p0.deck_cards.append(gold)
        p0.remaining_deck.append(gold)
        win.refresh_ui()
        assert "已排除 1 张附术牌" in win.lbl_topdeck_candidates.text()

        # 牌堆顶换成唯一一张 ♠K(王国) -> 醒目标注 100% 锁定下张牌。
        win.sandbox_topdeck_card("K", Suit.SPADES, "kingdom")
        txt_kingdom = win.lbl_topdeck_candidates.text()
        assert "100% 锁定下张牌" in txt_kingdom
        assert "♠K(王国)" in txt_kingdom
        assert "王国" in win.topdeck_back_label.text()

        # 抽到王国牌：右侧日志明确记录触发上限+3后立即消耗为普通牌。
        assert win.btn_draw.isEnabled()
        win.btn_draw.click()
        assert any(
            c.rank == "K" and c.suit == Suit.SPADES and c.enchantment is None
            for c in p0.hand
        )
        log_txt = win.log_view.toPlainText()
        assert "【王国附术】" in log_txt
        assert "消耗为普通牌" in log_txt
        _assert_card_conservation(win)
    finally:
        win.close()


def test_playground_change_card_two_stage_ui_and_skip():
    _app = _get_app()
    win = SimPlaygroundWindow()
    try:
        seq_idx = win.combo_mode.findData("sequential")
        assert seq_idx >= 0
        win.combo_mode.setCurrentIndex(seq_idx)
        win.new_game(seed=1024)
        if win.btn_draw.isEnabled():
            win.btn_draw.click()
            p0 = win.env.state.players[0]
            if p0.pending_choice is not None and p0.pending_choice.kind == "TABLE_REWIND":
                win.btn_rewind_discard.click()
            elif p0.pending_choice is not None and p0.pending_choice.kind == "TABLE_ENLIST":
                win.enlist_buttons[0].click()
        if win.env.state.phase == "TABLE" and not win.env.state.players[0].decision_done:
            win.btn_stand.click()
        assert win.env.state.phase == "SHOP"
        p0 = win.env.state.players[0]

        # 注入三种变化卡，确定性验证两阶段 UI。
        p0.shop_items = [
            ShopItem(0, "花色变化", "变化测试", price=2),
            ShopItem(1, "附术变化", "变化测试", price=2),
            ShopItem(2, "随机变化", "变化测试", price=2),
        ]
        p0.shop_locked = [False, False, False]
        p0.gold = 30
        p0.shop_done = False
        p0.shop_actions_taken = 0
        win.refresh_ui()
        assert win.shop_stack.currentIndex() == 0
        assert win.shop_buy_buttons[0].isEnabled()

        deck_before = list(p0.deck_cards)
        win.shop_buy_buttons[0].click()
        assert p0.pending_choice is not None
        assert p0.pending_choice.kind == "SHOP_TARGET"
        assert win.shop_stack.currentIndex() == 2
        assert len(p0.pending_choice.cards) == min(7, len(deck_before))
        assert len(win._target_card_buttons) == len(p0.pending_choice.cards) <= 7
        assert "阶段 A/2" in win.lbl_target_title.text()
        assert win.btn_target_skip.isEnabled()
        assert "变化卡阶段A" in win.log_view.toPlainText()

        pending = p0.pending_choice
        pick_pos = 0
        for pos, c in enumerate(pending.cards):
            if c.suit != Suit.SPADES:
                pick_pos = pos
                break
        target_card = pending.cards[pick_pos]
        target_idx = list(pending.meta["deck_indices"])[pick_pos]
        assert win._target_card_buttons[pick_pos].isEnabled()
        win._target_card_buttons[pick_pos].click()

        assert p0.pending_choice is not None
        assert p0.pending_choice.kind == "SHOP_CHANGE_EFFECT"
        assert win.shop_stack.currentIndex() == 3
        assert len(p0.pending_choice.meta["effects"]) == 4
        assert [b.isHidden() for b in win._effect_buttons] == [False] * 4
        eff_texts = [b.text() for b in win._effect_buttons]
        assert any("变♠黑桃" in t for t in eff_texts)
        assert any("变♥红桃" in t for t in eff_texts)
        assert any("变♦方块" in t for t in eff_texts)
        assert any("变♣梅花" in t for t in eff_texts)
        assert win.btn_effect_skip.isEnabled()
        assert "变化卡阶段B" in win.log_view.toPlainText()

        win._effect_buttons[0].click()
        assert p0.pending_choice is None
        assert win.shop_stack.currentIndex() == 0
        assert len(p0.deck_cards) == len(deck_before)
        assert any(
            c.rank == target_card.rank
            and c.suit == Suit.SPADES
            and c.enchantment == target_card.enchantment
            for c in p0.deck_cards
        )
        assert "变化卡阶段B：精准执行" in win.log_view.toPlainText()
        _assert_card_conservation(win)

        # 阶段 A 放弃选牌：牌库完全不变。
        deck_skip_a = list(p0.deck_cards)
        assert win.shop_buy_buttons[1].isEnabled()
        win.shop_buy_buttons[1].click()
        assert p0.pending_choice.kind == "SHOP_TARGET"
        assert win.btn_target_skip.isEnabled()
        win.btn_target_skip.click()
        assert p0.pending_choice is None
        assert win.shop_stack.currentIndex() == 0
        assert p0.deck_cards == deck_skip_a
        assert "放弃选牌" in win.log_view.toPlainText()
        _assert_card_conservation(win)

        # 阶段 B 放弃本次变化：目标牌保持原样。
        deck_skip_b = list(p0.deck_cards)
        assert win.shop_buy_buttons[2].isEnabled()
        win.shop_buy_buttons[2].click()
        assert p0.pending_choice.kind == "SHOP_TARGET"
        win._target_card_buttons[0].click()
        assert p0.pending_choice.kind == "SHOP_CHANGE_EFFECT"
        assert len(p0.pending_choice.meta["effects"]) == 4
        assert win.btn_effect_skip.isEnabled()
        win.btn_effect_skip.click()
        assert p0.pending_choice is None
        assert win.shop_stack.currentIndex() == 0
        assert p0.deck_cards == deck_skip_b
        assert "放弃本次变化" in win.log_view.toPlainText()
        _assert_card_conservation(win)
    finally:
        win.close()


def _enter_r1_shop_sequential(win: SimPlaygroundWindow, seed: int) -> None:
    seq_idx = win.combo_mode.findData("sequential")
    assert seq_idx >= 0
    win.combo_mode.setCurrentIndex(seq_idx)
    win.new_game(seed=seed)
    if win.btn_draw.isEnabled():
        win.btn_draw.click()
        p0 = win.env.state.players[0]
        if p0.pending_choice is not None and p0.pending_choice.kind == "TABLE_REWIND":
            win.btn_rewind_discard.click()
        elif p0.pending_choice is not None and p0.pending_choice.kind == "TABLE_ENLIST":
            win.enlist_buttons[0].click()
    if win.env.state.phase == "TABLE" and not win.env.state.players[0].decision_done:
        assert win.btn_stand.isEnabled()
        win.btn_stand.click()
    assert win.env.state.phase == "SHOP"
    assert win.env.state.round_num == 1
    assert win.center_stack.currentIndex() == 1


def test_playground_shop_shows_deck_and_suit_choice_for_morph():
    """M2-D 修复3：商店常驻牌库/已持祝福面板 + 变形 4 花色选色面板 + 绑定主色显示与日志。"""
    _app = _get_app()
    win = SimPlaygroundWindow()
    try:
        _enter_r1_shop_sequential(win, seed=1024)
        p0 = win.env.state.players[0]
        db = win.env.db

        # 1) 常驻牌库明细与 4 花色计数在商店中可见。
        assert not win.shop_self_tabs.isHidden()
        assert not win.shop_deck_text.isHidden()
        deck_tab = win.shop_self_tabs.tabText(0)
        assert "牌库明细" in deck_tab and "共" in deck_tab
        counts = {
            s: sum(1 for c in p0.deck_cards if c.suit == s) for s in Suit
        }
        assert f"♠{counts[Suit.SPADES]}" in deck_tab
        assert f"♥{counts[Suit.HEARTS]}" in deck_tab
        assert f"♦{counts[Suit.DIAMONDS]}" in deck_tab
        assert f"♣{counts[Suit.CLUBS]}" in deck_tab
        deck_txt = win.shop_deck_text.toPlainText()
        assert "己方牌库共" in deck_txt
        assert "♠ 黑桃" in deck_txt and "♥ 红桃" in deck_txt
        assert "♦ 方块" in deck_txt and "♣ 梅花" in deck_txt

        # 2) 注入确定性的「变形」商品并购买 -> 弹出 SHOP_CHOOSE_SUIT 4 花色按钮面板。
        binfo = db.by_id["morph_suit"]
        p0.shop_items = [
            ShopItem(0, binfo["name"], binfo.get("description", ""), price=3, discount_pct=50),
            ShopItem(1, "大牌牌包", "测试", price=1, discount_pct=0),
            ShopItem(2, "花色变化", "测试", price=2, discount_pct=0),
        ]
        p0.shop_locked = [False, False, False]
        p0.gold = 20
        p0.shop_done = False
        p0.shop_actions_taken = 0
        win.refresh_ui()
        assert win.lbl_shop_price_banner.text().find("首次购买常规祝福") >= 0
        assert "¥3" in win.lbl_shop_price_banner.text()
        base_before = p0.base_point_limit
        hearts_before = sum(1 for c in p0.deck_cards if c.suit == Suit.HEARTS)
        assert any(c.suit != Suit.HEARTS for c in p0.deck_cards)

        assert win.shop_buy_buttons[0].isEnabled()
        win.shop_buy_buttons[0].click()
        assert p0.pending_choice is not None
        assert p0.pending_choice.kind == "SHOP_CHOOSE_SUIT"
        assert win.shop_stack.currentIndex() == 4
        # 子选择状态下常驻牌库/祝福面板仍可见。
        assert not win.shop_self_tabs.isHidden()
        btn_texts = [b.text() for b in win.suit_choice_buttons]
        assert all(not b.isHidden() for b in win.suit_choice_buttons)
        assert any("♠ 黑桃" in t and "牌库" in t for t in btn_texts)
        assert any("♥ 红桃" in t and "牌库" in t for t in btn_texts)
        assert any("♦ 方块" in t and "牌库" in t for t in btn_texts)
        assert any("♣ 梅花" in t and "牌库" in t for t in btn_texts)
        assert "变形" in win.lbl_suit_title.text()
        assert "推荐花色" in win.lbl_suit_hint.text()

        # 3) 点击选择 ♥ 红桃 -> 精确绑定主花色并立即变形 +1 基础上限。
        assert win.suit_choice_buttons[1].isEnabled()
        win.suit_choice_buttons[1].click()
        assert p0.pending_choice is None
        assert p0.blessing_params["morph_suit"] == "hearts"
        assert p0.base_point_limit == base_before + 1
        hearts_after = sum(1 for c in p0.deck_cards if c.suit == Suit.HEARTS)
        assert hearts_after == hearts_before + 1
        assert win.shop_stack.currentIndex() == 0
        _assert_card_conservation(win)

        # 4) 商店常驻祝福页签显示绑定主花色徽标与完整描述。
        bless_txt = win.shop_blessings_text.toPlainText()
        assert "变形" in bless_txt
        assert "[主色: ♥红桃]" in bless_txt
        bless_tab = win.shop_self_tabs.tabText(1)
        assert "已持祝福" in bless_tab and "1/4" in bless_tab
        # 牌桌视图「已持祝福」页签同样显示绑定主花色徽标。
        win._refresh_self_tabs(p0, god_view=False)
        table_bless_txt = win.blessings_text.toPlainText()
        assert "变形" in table_bless_txt and "[主色: ♥红桃]" in table_bless_txt

        # 5) 右侧日志记录选花色与变形具体变了哪张牌。
        log_txt = win.log_view.toPlainText()
        assert "变形绑定主色 ♥红桃" in log_txt
        assert "已将" in log_txt and "变为" in log_txt
        assert "基础上限 +1" in log_txt
    finally:
        win.close()


def test_playground_shop_first_buy_price_bump_and_next_round_lock_reset():
    """M2-D 修复3：R1 常规全 ¥3 -> 买 1 个后其余立刻 ¥6 -> 锁 ¥6 常规 -> 过牌桌进 R2 商店恢复 ¥3 -50%。"""
    _app = _get_app()
    win = SimPlaygroundWindow()
    try:
        _enter_r1_shop_sequential(win, seed=1024)
        p0 = win.env.state.players[0]
        db = win.env.db
        suit_choice_ids = {"morph_suit", "converge_suit", "grow_strong"}

        def _item_id(item: ShopItem) -> str:
            m = db.match_name(item.title) or db.match_by_description(
                f"{item.title} {item.description}"
            )
            return str(m["id"]) if m is not None else ""

        # R1 进商店：常规祝福全为 ¥3 (-50%)。
        assert len(p0.shop_items) == 3
        for it in p0.shop_items:
            assert it is not None
            assert it.price == 3 and it.discount_pct == 50
        banner_before = win.lbl_shop_price_banner.text()
        assert "首次购买常规祝福" in banner_before and "¥3" in banner_before
        assert p0.bought_regular_blessing_this_round is False

        # 保证有一个非选花色常规祝福可购买（避免进入 SHOP_CHOOSE_SUIT 打断本测试）。
        buy_idx = next(
            (
                i
                for i, it in enumerate(p0.shop_items)
                if it is not None and _item_id(it) not in suit_choice_ids
            ),
            None,
        )
        if buy_idx is None:
            binfo = db.by_id["cluster_flush"]
            p0.shop_items[0] = ShopItem(
                0, binfo["name"], binfo.get("description", ""), price=3, discount_pct=50
            )
            buy_idx = 0
            win.refresh_ui()
        p0.gold = max(p0.gold, 10)
        win.refresh_ui()

        # 买下 1 个常规祝福：其余常规祝福立即涨价 ¥3 -> ¥6，横幅切到琥珀提示。
        assert win.shop_buy_buttons[buy_idx].isEnabled()
        win.shop_buy_buttons[buy_idx].click()
        assert p0.bought_regular_blessing_this_round is True
        assert p0.pending_choice is None
        remaining = [
            (i, it) for i, it in enumerate(p0.shop_items) if it is not None
        ]
        assert remaining
        for _i, it in remaining:
            assert it.price == 6 and it.discount_pct == 0
        banner_after = win.lbl_shop_price_banner.text()
        assert "已享首买半价" in banner_after and "¥6" in banner_after
        log_txt = win.log_view.toPlainText()
        assert "涨价" in log_txt and "¥3 → ¥6" in log_txt

        # 锁定其中 1 个 ¥6 常规祝福。
        lock_idx = remaining[0][0]
        locked_title = remaining[0][1].title
        assert win.shop_lock_buttons[lock_idx].isEnabled()
        win.shop_lock_buttons[lock_idx].click()
        assert p0.shop_locked[lock_idx] is True
        assert p0.shop_items[lock_idx].title == locked_title
        assert p0.shop_items[lock_idx].price == 6
        assert p0.shop_items[lock_idx].discount_pct == 0

        # 结束 R1 商店 -> 进入 R2 牌桌 -> 全部停牌 -> 进入 R2 商店。
        assert win.btn_shop_finish.isEnabled()
        win.btn_shop_finish.click()
        assert win.env.state.phase == "TABLE"
        assert win.env.state.round_num == 2

        guard = 0
        while win.env.state.phase == "TABLE" and guard < 200:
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
            elif win.btn_stand.isEnabled():
                win.btn_stand.click()
            else:
                break
            _assert_card_conservation(win)

        assert win.env.state.phase == "SHOP"
        assert win.env.state.round_num == 2
        assert p0.bought_regular_blessing_this_round is False

        # 已锁 ¥6 常规祝福跨轮自动变回 ¥3 (-50%)。
        kept = p0.shop_items[lock_idx]
        assert kept is not None
        assert kept.is_locked is True
        assert kept.title == locked_title
        assert kept.price == 3 and kept.discount_pct == 50
        assert "首次购买常规祝福" in win.lbl_shop_price_banner.text()
        assert "¥3" in win.lbl_shop_price_banner.text()
        full_log = win.log_view.toPlainText()
        assert "跨轮重置为 ¥3 -50%" in full_log
        assert "锁定常规祝福" in full_log
    finally:
        win.close()
