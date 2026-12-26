from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import subprocess
import sys

from PyQt6.QtGui import QColor, QImage
from PyQt6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import Card, ShopItem, Suit
from sim import (
    ActorCriticNet,
    FULL_IMPLEMENTED_BLESSINGS,
    HeuristicBot,
    ISMCTSBot,
    M2_IMPLEMENTED_BLESSINGS,
    RLBot,
    RandomBot,
)
from ui.asset_loader import (
    CapturedAssetLoader,
    discover_rl_checkpoints,
    safe_asset_slug,
)
from ui.sim_playground import (
    SimPlaygroundWindow,
    _make_poker_card_widget,
    _parse_cli_args,
)


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _save_png(path: Path, width: int = 80, height: int = 110, color: str = "#38BDF8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(QColor(color))
    assert img.save(str(path), "PNG"), f"Failed to save synthetic PNG: {path}"


def test_captured_asset_loader_fallback_and_cache(tmp_path: Path) -> None:
    _app = _get_app()

    # Empty / missing directory gracefully degrades to None
    missing_root = tmp_path / "不存在的素材目录"
    empty_loader = CapturedAssetLoader(asset_root=missing_root)
    card_plain = Card("A", Suit.SPADES)
    card_gold = Card("A", Suit.SPADES, enchantment="gold")
    assert empty_loader.get_card_pixmap(card_plain, 68, 70) is None
    assert empty_loader.get_card_pixmap(card_gold, 68, 70) is None
    assert empty_loader.get_enchant_back_pixmap("plain", 96, 98) is None
    assert empty_loader.get_enchant_back_pixmap("rewind", 96, 98) is None
    assert empty_loader.get_shop_art_pixmap("blessings", "scavenger", 120, 68) is None
    assert empty_loader.coverage_summary() == {
        "cards": 0,
        "enchant_backs": 0,
        "blessings": 0,
        "packs": 0,
        "changes": 0,
    }

    # Populate synthetic PNGs inside a Chinese-named directory
    cn_root = tmp_path / "官图素材测试" / "captured"
    _save_png(cn_root / "cards" / "spades_A_plain.png", 100, 140, "#E2E8F0")
    _save_png(cn_root / "cards" / "hearts_10_rewind.png", 100, 140, "#34D399")
    for kind, hex_color in (
        ("plain", "#1D4ED8"),
        ("gold", "#FACC15"),
        ("kingdom", "#38BDF8"),
        ("wild", "#E879F9"),
        ("rewind", "#34D399"),
    ):
        _save_png(cn_root / "enchant_backs" / f"{kind}.png", 120, 100, hex_color)
    _save_png(cn_root / "blessings" / "scavenger_art.png", 140, 80, "#F59E0B")

    loader = CapturedAssetLoader(asset_root=cn_root)
    assert loader.coverage_summary() == {
        "cards": 2,
        "enchant_backs": 5,
        "blessings": 1,
        "packs": 0,
        "changes": 0,
    }

    pm_plain_1 = loader.get_card_pixmap(card_plain, 68, 70)
    pm_plain_2 = loader.get_card_pixmap(card_plain, 68, 70)
    assert pm_plain_1 is not None and not pm_plain_1.isNull()
    assert pm_plain_1 is pm_plain_2  # scaled cache hit
    assert pm_plain_1.width() <= 68 and pm_plain_1.height() <= 70

    # Enchanted card without dedicated enchanted PNG must NOT silently reuse plain art
    assert loader.get_card_pixmap(card_gold, 68, 70) is None
    # Exact enchanted card hit
    pm_rw = loader.get_card_pixmap(Card("10", Suit.HEARTS, enchantment="rewind"), 68, 70)
    assert pm_rw is not None and not pm_rw.isNull()

    # All 5 card backs
    for kind in ("plain", "gold", "kingdom", "wild", "rewind"):
        bpm = loader.get_enchant_back_pixmap(kind, 96, 98)
        assert bpm is not None and not bpm.isNull()
        assert bpm is loader.get_enchant_back_pixmap(kind, 96, 98)
    # None maps to plain back
    assert loader.get_enchant_back_pixmap(None, 96, 98) is loader.get_enchant_back_pixmap("plain", 96, 98)

    # Blessing art hit + miss + category validation
    art_pm = loader.get_shop_art_pixmap("blessings", "scavenger", 144, 68)
    assert art_pm is not None and not art_pm.isNull()
    assert art_pm is loader.get_shop_art_pixmap("blessings", "scavenger", 144, 68)
    assert loader.get_shop_art_pixmap("blessings", "nonexistent", 144, 68) is None
    assert loader.get_shop_art_pixmap("invalid_cat", "scavenger", 144, 68) is None

    # Card widget renders both hit (official pixmap) and miss (vector fallback)
    w_hit = _make_poker_card_widget(card_plain, compact=False, asset_loader=loader)
    w_miss = _make_poker_card_widget(card_gold, compact=False, asset_loader=loader)
    assert w_hit.toolTip() == "♠A"
    assert w_miss.toolTip() == "♠A[黄金]"
    w_hit.deleteLater()
    w_miss.deleteLater()

    assert safe_asset_slug("花色变化") == "花色变化"


def test_discover_rl_checkpoints_ordering(tmp_path: Path) -> None:
    missing = tmp_path / "no_models_dir"
    assert discover_rl_checkpoints(missing) == []

    empty_dir = tmp_path / "empty_models"
    empty_dir.mkdir()
    assert discover_rl_checkpoints(empty_dir) == []

    older = empty_dir / "older_shop.npz"
    newer = empty_dir / "newer_shop.npz"
    ActorCriticNet(h1=16, h2=8, seed=1, scope="shop").save(older)
    ActorCriticNet(h1=16, h2=8, seed=2, scope="shop").save(newer)
    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_700_001_000, 1_700_001_000))
    # Non-npz file must be ignored
    (empty_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    found = discover_rl_checkpoints(empty_dir)
    assert found == [newer, older]


def test_difficulty_switching_rl_hot_swap_and_graceful_fallback(tmp_path: Path) -> None:
    _app = _get_app()

    # No-arg default compatibility check
    win_default = SimPlaygroundWindow()
    try:
        assert win_default.windowTitle() == "《巫术乱斗》Headless 模拟器 · 规则实测交互台"
        assert win_default.combo_difficulty.currentData() == "heuristic"
        assert win_default.combo_pool.currentData() == "m2"
        assert win_default.combo_sandbox_blessing.count() == len(M2_IMPLEMENTED_BLESSINGS) == 29
        assert isinstance(win_default._bots[1], HeuristicBot)
        assert not win_default.right_panel.isHidden()
    finally:
        win_default.close()

    # Isolated empty models dir -> rl_ismcts gracefully falls back to ISMCTSBot
    empty_models = tmp_path / "models_empty"
    empty_models.mkdir()
    empty_assets = tmp_path / "assets_empty"
    empty_assets.mkdir()

    win_fb = SimPlaygroundWindow(asset_root=empty_assets, models_dir=empty_models)
    try:
        assert win_fb.combo_difficulty.currentData() == "heuristic"
        assert isinstance(win_fb._bots[1], HeuristicBot)

        win_fb.combo_difficulty.setCurrentIndex(win_fb.combo_difficulty.findData("random"))
        assert isinstance(win_fb._bots[1], RandomBot)

        win_fb.combo_difficulty.setCurrentIndex(win_fb.combo_difficulty.findData("heuristic"))
        assert isinstance(win_fb._bots[1], HeuristicBot)

        win_fb.combo_difficulty.setCurrentIndex(win_fb.combo_difficulty.findData("ismcts"))
        assert isinstance(win_fb._bots[1], ISMCTSBot)

        win_fb.combo_difficulty.setCurrentIndex(win_fb.combo_difficulty.findData("rl_ismcts"))
        assert isinstance(win_fb._bots[1], ISMCTSBot)
        assert "降级" in win_fb.log_view.toPlainText()
    finally:
        win_fb.close()

    # With real temporary .npz weights -> loads RLBot and advances a real round
    models_dir = tmp_path / "models_real"
    models_dir.mkdir()
    ckpt_a = models_dir / "test_shop_a.npz"
    ckpt_b = models_dir / "test_shop_b.npz"
    ActorCriticNet(h1=16, h2=8, seed=11, scope="shop").save(ckpt_a)
    ActorCriticNet(h1=16, h2=8, seed=22, scope="shop").save(ckpt_b)
    os.utime(ckpt_a, (1_700_000_000, 1_700_000_000))
    os.utime(ckpt_b, (1_700_002_000, 1_700_002_000))

    assets_dir = tmp_path / "assets_real"
    _save_png(assets_dir / "enchant_backs" / "plain.png", 120, 100, "#1D4ED8")
    _save_png(assets_dir / "blessings" / "scavenger_art.png", 140, 80, "#F59E0B")

    win_rl = SimPlaygroundWindow(asset_root=assets_dir, models_dir=models_dir)
    try:
        assert win_rl.combo_rl_model.count() == 2
        # Latest checkpoint comes first
        assert win_rl.combo_rl_model.itemData(0) == str(ckpt_b)

        win_rl.combo_difficulty.setCurrentIndex(win_rl.combo_difficulty.findData("rl_ismcts"))
        bot_b = win_rl._bots[1]
        assert isinstance(bot_b, RLBot)
        assert bot_b.scope == "shop"
        assert bot_b.table_backend == "ismcts"
        assert not win_rl.topdeck_back_img_label.isHidden()
        assert "普通" in win_rl.topdeck_back_label.text()

        # Hot-swap to ckpt_a
        win_rl.combo_rl_model.setCurrentIndex(1)
        bot_a = win_rl._bots[1]
        assert isinstance(bot_a, RLBot)
        assert bot_a.net is not bot_b.net

        # Play through P0 standing -> bots complete TABLE -> reach SHOP cleanly
        win_rl.new_game(seed=2026)
        if win_rl.btn_stand.isEnabled():
            win_rl.btn_stand.click()
        assert win_rl.env.state.phase in ("SHOP", "DONE")

        # Verify shop blessing art renders when matching blessing is on shelf
        if win_rl.env.state.phase == "SHOP":
            p0 = win_rl.env.state.players[0]
            binfo = win_rl.db.by_id["scavenger"]
            p0.shop_items[0] = ShopItem(0, binfo["name"], binfo.get("description", ""), price=3, discount_pct=50)
            win_rl.refresh_ui()
            assert not win_rl.shop_slot_cards[0].lbl_art.isHidden()
    finally:
        win_rl.close()


def test_standalone_mode_and_debug_toggle_and_cli(tmp_path: Path) -> None:
    _app = _get_app()
    empty_models = tmp_path / "models_none"
    empty_models.mkdir()
    real_models = tmp_path / "models_one"
    real_models.mkdir()
    ActorCriticNet(h1=16, h2=8, seed=7, scope="shop").save(real_models / "solo.npz")

    # Standalone without model -> defaults to ismcts + full51 + collapsed debug panel
    win_no_rl = SimPlaygroundWindow(standalone_mode=True, models_dir=empty_models)
    try:
        assert win_no_rl.windowTitle() == "《终末地 · 巫数乱斗》离线单机客户端 v1"
        assert win_no_rl.combo_pool.currentData() == "full51"
        assert win_no_rl.combo_sandbox_blessing.count() == len(FULL_IMPLEMENTED_BLESSINGS) == 55
        assert win_no_rl.combo_difficulty.currentData() == "ismcts"
        assert isinstance(win_no_rl._bots[1], ISMCTSBot)
        assert win_no_rl.right_panel.isHidden() is True
        assert win_no_rl.btn_toggle_debug.text() == "调试栏"

        # Expand debug panel
        win_no_rl.btn_toggle_debug.click()
        assert win_no_rl.right_panel.isHidden() is False
        assert win_no_rl.btn_toggle_debug.text() == "隐藏调试栏"

        # Collapse debug panel again
        win_no_rl.btn_toggle_debug.click()
        assert win_no_rl.right_panel.isHidden() is True
        assert win_no_rl.btn_toggle_debug.text() == "调试栏"
    finally:
        win_no_rl.close()

    # Standalone with model -> defaults to rl_ismcts + full51 + collapsed debug panel
    win_with_rl = SimPlaygroundWindow(standalone_mode=True, models_dir=real_models)
    try:
        assert win_with_rl.windowTitle() == "《终末地 · 巫数乱斗》离线单机客户端 v1"
        assert win_with_rl.combo_pool.currentData() == "full51"
        assert win_with_rl.combo_sandbox_blessing.count() == 55
        assert win_with_rl.combo_difficulty.currentData() == "rl_ismcts"
        assert isinstance(win_with_rl._bots[1], RLBot)
        assert win_with_rl.right_panel.isHidden() is True
    finally:
        win_with_rl.close()

    parsed = _parse_cli_args(["--standalone", "--difficulty", "ismcts", "--pool", "full51"])
    assert parsed.standalone is True
    assert parsed.difficulty == "ismcts"
    assert parsed.pool == "full51"


def test_isolation_and_discovered_blessings_invariant() -> None:
    # 1. sim/ remains completely free of GUI/OCR imports
    sim_code = (
        "import sys; "
        "import sim, sim.config, sim.state, sim.blessings_engine, sim.shop_engine, "
        "sim.env, sim.agents, sim.ismcts, sim.rl_features, sim.rl_agent; "
        "forbidden = ['PyQt6', 'cv2', 'rapidocr', 'rapidocr_onnxruntime', 'vision', 'ui']; "
        "hits = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not hits, f'Forbidden modules imported: {hits}'; "
        "print('SIM_OK')"
    )
    proc_sim = subprocess.run(
        [sys.executable, "-c", sim_code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SIM_OK" in proc_sim.stdout

    # 2. ui.asset_loader does not import cv2 / rapidocr / vision
    loader_code = (
        "import sys; "
        "import ui.asset_loader; "
        "forbidden = ['cv2', 'rapidocr', 'rapidocr_onnxruntime', 'vision']; "
        "hits = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not hits, f'Forbidden modules imported: {hits}'; "
        "print('LOADER_OK')"
    )
    proc_loader = subprocess.run(
        [sys.executable, "-c", loader_code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LOADER_OK" in proc_loader.stdout

    # 3. Standalone repo creates no stray capture files
    assert not (ROOT / "data" / "discovered_blessings.json").exists()
