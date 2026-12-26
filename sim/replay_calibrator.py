from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import random
import statistics
from typing import Any, Dict, List, Optional, Tuple

from core.models import ShopItem
from core.shop_advisor import BlessingDB
from sim.agents import HeuristicBot, Policy, RandomBot
from sim.config import SimRulesConfig
from sim.env import WitchcraftBrawlEnv
from sim.state import ActionType

_ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_BLESSINGS_PATH = _ROOT_DIR / "data" / "blessings.json"

SHOP_CATEGORIES: Tuple[str, ...] = (
    "regular_blessing",
    "extra_blessing",
    "pack",
    "change",
)

STANDARD_PACK_NAMES: Tuple[str, ...] = (
    "大牌牌包",
    "小牌牌包",
    "肖像牌包",
    "黑桃牌包",
    "红桃牌包",
    "方块牌包",
    "梅花牌包",
)


@dataclass
class CalibrationMetrics:
    source: str  # "real" | "sim"
    matches_count: int
    total_settlements: int
    avg_match_rounds: float
    median_match_rounds: float
    loss_rate: float
    bust_rate: float
    penalty_by_round: Dict[int, float] = field(default_factory=dict)
    win_gold_by_round: Dict[int, float] = field(default_factory=dict)
    loss_gold_by_round: Dict[int, float] = field(default_factory=dict)
    total_shop_offers: int = 0
    overall_discount_rate: float = 0.0
    slot_discount_rates: Dict[int, float] = field(default_factory=dict)
    regular_blessing_slot_discount_rates: Dict[int, float] = field(default_factory=dict)
    pre_full_category_shares: Dict[str, float] = field(default_factory=dict)
    post_full_category_shares: Dict[str, float] = field(default_factory=dict)
    refresh_cost_counts: Dict[int, int] = field(default_factory=dict)
    max_refresh_cost_seen: int = 0
    pack_type_shares: Dict[str, float] = field(default_factory=dict)


@dataclass
class CalibrationReport:
    real: CalibrationMetrics
    sim: CalibrationMetrics
    avg_match_rounds_delta: float
    loss_rate_delta: float
    bust_rate_delta: float
    overall_discount_rate_delta: float
    slot_discount_deltas: Dict[int, float] = field(default_factory=dict)
    pre_full_l1_error: float = 0.0
    post_full_l1_error: float = 0.0
    win_gold_r1_5_delta: float = 0.0
    loss_gold_r1_5_delta: float = 0.0
    findings: List[str] = field(default_factory=list)


def _normalize_pack_name(title: str) -> Optional[str]:
    t = title.strip()
    if "大牌" in t:
        return "大牌牌包"
    if "小牌" in t:
        return "小牌牌包"
    if "肖像" in t:
        return "肖像牌包"
    if "黑桃" in t:
        return "黑桃牌包"
    if "红桃" in t:
        return "红桃牌包"
    if "方块" in t or "方片" in t:
        return "方块牌包"
    if "梅花" in t:
        return "梅花牌包"
    return None


def _classify_shop_item(
    title: str,
    description: str,
    db: BlessingDB,
    matched_blessing_id: Optional[str] = None,
    is_pack_flag: Optional[bool] = None,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    matched: Optional[Dict[str, Any]] = None
    if matched_blessing_id and matched_blessing_id in db.by_id:
        matched = db.by_id[matched_blessing_id]
    if matched is None:
        matched = db.match_name(title) or db.match_by_description(f"{title} {description}")
    if matched is not None:
        cat = "regular_blessing" if matched.get("occupies_slot", True) else "extra_blessing"
        return cat, matched

    if "变化" in title:
        return "change", None

    if (
        "牌包" in title
        or "卡包" in title
        or _normalize_pack_name(title) is not None
        or ("随机查看3张" in description)
        or (bool(is_pack_flag) and "牌库" not in description)
    ):
        return "pack", None

    return "regular_blessing", None


def _shares_from_counter(counts: Counter[str], keys: Tuple[str, ...]) -> Dict[str, float]:
    total = sum(counts.get(k, 0) for k in keys)
    if total <= 0:
        return {k: 0.0 for k in keys}
    return {k: round(counts.get(k, 0) / total, 4) for k in keys}


def extract_real_metrics(log_dir: Path, db: Optional[BlessingDB] = None) -> CalibrationMetrics:
    """从 data/match_logs/*.jsonl 纯标准库提取去重后的实机校准指标（零 GUI/OCR 依赖）。"""
    db = db or BlessingDB(_DEFAULT_BLESSINGS_PATH)
    log_path = Path(log_dir)
    if not log_path.exists():
        return CalibrationMetrics(
            source="real",
            matches_count=0,
            total_settlements=0,
            avg_match_rounds=0.0,
            median_match_rounds=0.0,
            loss_rate=0.0,
            bust_rate=0.0,
            pre_full_category_shares={k: 0.0 for k in SHOP_CATEGORIES},
            post_full_category_shares={k: 0.0 for k in SHOP_CATEGORIES},
            pack_type_shares={k: 0.0 for k in STANDARD_PACK_NAMES},
        )

    files = sorted(log_path.glob("*.jsonl"))
    session_max_round: Dict[str, int] = defaultdict(int)
    session_valid_settlements: Dict[str, int] = defaultdict(int)
    session_events: Dict[str, int] = defaultdict(int)

    seen_settlements: set[Tuple[str, int]] = set()
    loss_count = 0
    bust_count = 0
    total_settlements = 0
    penalties_by_r: Dict[int, List[float]] = defaultdict(list)
    win_gold_by_r: Dict[int, List[int]] = defaultdict(list)
    loss_gold_by_r: Dict[int, List[int]] = defaultdict(list)

    shop_prev_items: Dict[Tuple[str, int], Dict[int, Tuple[Any, ...]]] = {}
    shop_seen_items: Dict[Tuple[str, int], set[Tuple[Any, ...]]] = defaultdict(set)
    seen_refresh_cost_keys: Dict[Tuple[str, int], int] = {}
    refresh_cost_counts: Counter[int] = Counter()

    total_shop_offers = 0
    discounted_offers = 0
    slot_totals: Counter[int] = Counter()
    slot_discounts: Counter[int] = Counter()
    reg_slot_totals: Counter[int] = Counter()
    reg_slot_discounts: Counter[int] = Counter()
    pre_full_counts: Counter[str] = Counter()
    post_full_counts: Counter[str] = Counter()
    pack_counts: Counter[str] = Counter()

    for fp in files:
        file_session_max_round: Dict[str, int] = defaultdict(int)
        for raw_line in fp.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            sid = str(rec.get("session_id") or fp.stem)
            ev = str(rec.get("event") or "")
            rnd = rec.get("round")
            data = rec.get("data") or {}
            session_events[sid] += 1

            # 过滤非 match_end 帧的回合倒退（OCR 切换瞬间串读）
            if isinstance(rnd, int) and ev != "match_end":
                if rnd < file_session_max_round[sid]:
                    continue
                file_session_max_round[sid] = rnd
                if rnd > session_max_round[sid]:
                    session_max_round[sid] = rnd
            elif isinstance(rnd, int) and ev == "match_end":
                max_seen = data.get("max_round_seen")
                if isinstance(max_seen, int) and max_seen > session_max_round[sid]:
                    session_max_round[sid] = max_seen

            if ev == "round_settlement":
                sr = data.get("settled_round")
                if not isinstance(sr, int):
                    sr = rnd if isinstance(rnd, int) else None
                if sr is None:
                    continue
                key = (sid, sr)
                if key in seen_settlements:
                    continue
                seen_settlements.add(key)

                hp_delta = data.get("hp_delta")
                gold_delta = data.get("gold_delta")
                hp_before = data.get("hp_before")
                if not isinstance(hp_delta, (int, float)) or not isinstance(gold_delta, (int, float)):
                    continue
                if isinstance(hp_before, (int, float)) and hp_before <= 0:
                    continue
                if gold_delta < -5 or gold_delta > 30:
                    continue

                total_settlements += 1
                session_valid_settlements[sid] += 1
                if sr > session_max_round[sid]:
                    session_max_round[sid] = sr

                pen = data.get("failure_penalty")
                if isinstance(pen, (int, float)):
                    penalties_by_r[sr].append(float(pen))

                if hp_delta < 0:
                    loss_count += 1
                    loss_gold_by_r[sr].append(int(gold_delta))
                else:
                    win_gold_by_r[sr].append(int(gold_delta))

                my_score = data.get("my_score")
                my_limit = data.get("my_limit")
                self_busted = data.get("self_busted")
                is_bust = (self_busted is True) or (
                    isinstance(my_score, (int, float))
                    and isinstance(my_limit, (int, float))
                    and my_score > my_limit
                )
                if is_bust:
                    bust_count += 1

            elif ev == "shop_snapshot":
                if not isinstance(rnd, int):
                    continue
                items = data.get("items") or []
                if len(items) < 3:
                    continue

                rk = (sid, rnd)
                rc = data.get("shop_refresh_cost")
                if isinstance(rc, int) and 0 <= rc <= 5:
                    if seen_refresh_cost_keys.get(rk) != rc:
                        refresh_cost_counts[rc] += 1
                        seen_refresh_cost_keys[rk] = rc

                slots_used_raw = data.get("blessing_count_ocr")
                if isinstance(slots_used_raw, int):
                    slots_used = slots_used_raw
                else:
                    plan = data.get("plan") or {}
                    if isinstance(plan.get("slots_used"), int):
                        slots_used = int(plan["slots_used"])
                    else:
                        slots_used = sum(
                            1
                            for bid in (data.get("owned_blessing_ids") or [])
                            if db.by_id.get(bid, {}).get("occupies_slot", True)
                        )
                is_full = slots_used >= 4

                prev_items = shop_prev_items.get(rk, {})
                seen_items = shop_seen_items[rk]
                cur_items: Dict[int, Tuple[Any, ...]] = {}
                for it in items:
                    slot = it.get("slot_index")
                    if not isinstance(slot, int) or slot < 0 or slot > 4:
                        continue
                    title = str(it.get("title") or "").strip()
                    desc = str(it.get("description") or "").strip()
                    price = it.get("price")
                    disc = int(it.get("discount_pct") or 0)
                    sig = (slot, title, price, disc)
                    cur_items[slot] = sig

                    same_as_prev = prev_items.get(slot) == sig
                    already_seen_locked = bool(it.get("is_locked")) and (sig in seen_items)
                    if same_as_prev or already_seen_locked:
                        continue
                    seen_items.add(sig)

                    if isinstance(price, int) and price > 50:
                        continue

                    cat, matched = _classify_shop_item(
                        title=title,
                        description=desc,
                        db=db,
                        matched_blessing_id=it.get("matched_blessing_id"),
                        is_pack_flag=it.get("is_pack"),
                    )
                    if len(title) < 2 and matched is None and cat not in ("pack", "change"):
                        continue

                    total_shop_offers += 1
                    is_disc = disc > 0
                    if is_disc:
                        discounted_offers += 1

                    slot_totals[slot] += 1
                    if is_disc:
                        slot_discounts[slot] += 1

                    if cat == "regular_blessing":
                        reg_slot_totals[slot] += 1
                        if is_disc:
                            reg_slot_discounts[slot] += 1

                    if is_full:
                        post_full_counts[cat] += 1
                    else:
                        pre_full_counts[cat] += 1

                    if cat == "pack":
                        norm_pack = _normalize_pack_name(title)
                        if norm_pack is not None:
                            pack_counts[norm_pack] += 1

                shop_prev_items[rk] = cur_items

    # 有效对局筛选：优先 >=2 轮的完整对局；若无（如单轮合成夹具），回退到含有效结算的会话
    valid_rounds = [
        r for sid, r in session_max_round.items() if r >= 2 and session_events[sid] >= 3
    ]
    if not valid_rounds:
        valid_rounds = [
            max(1, session_max_round.get(sid, 1))
            for sid, cnt in session_valid_settlements.items()
            if cnt >= 1
        ]
    if not valid_rounds and session_max_round:
        valid_rounds = [max(1, r) for r in session_max_round.values()]

    matches_count = len(valid_rounds)
    avg_rounds = round(statistics.mean(valid_rounds), 3) if valid_rounds else 0.0
    med_rounds = round(float(statistics.median(valid_rounds)), 3) if valid_rounds else 0.0

    return CalibrationMetrics(
        source="real",
        matches_count=matches_count,
        total_settlements=total_settlements,
        avg_match_rounds=avg_rounds,
        median_match_rounds=med_rounds,
        loss_rate=round(loss_count / total_settlements, 4) if total_settlements > 0 else 0.0,
        bust_rate=round(bust_count / total_settlements, 4) if total_settlements > 0 else 0.0,
        penalty_by_round={
            r: round(statistics.mean(vals), 3) for r, vals in sorted(penalties_by_r.items())
        },
        win_gold_by_round={
            r: round(float(statistics.median(vals)), 3) for r, vals in sorted(win_gold_by_r.items())
        },
        loss_gold_by_round={
            r: round(float(statistics.median(vals)), 3) for r, vals in sorted(loss_gold_by_r.items())
        },
        total_shop_offers=total_shop_offers,
        overall_discount_rate=(
            round(discounted_offers / total_shop_offers, 4) if total_shop_offers > 0 else 0.0
        ),
        slot_discount_rates={
            s: round(slot_discounts[s] / slot_totals[s], 4) if slot_totals[s] > 0 else 0.0
            for s in range(5)
        },
        regular_blessing_slot_discount_rates={
            s: round(reg_slot_discounts[s] / reg_slot_totals[s], 4) if reg_slot_totals[s] > 0 else 0.0
            for s in range(5)
        },
        pre_full_category_shares=_shares_from_counter(pre_full_counts, SHOP_CATEGORIES),
        post_full_category_shares=_shares_from_counter(post_full_counts, SHOP_CATEGORIES),
        refresh_cost_counts=dict(sorted(refresh_cost_counts.items())),
        max_refresh_cost_seen=max(refresh_cost_counts.keys(), default=0),
        pack_type_shares=_shares_from_counter(pack_counts, STANDARD_PACK_NAMES),
    )


def collect_sim_metrics(
    config: Optional[SimRulesConfig] = None,
    db: Optional[BlessingDB] = None,
    n_matches: int = 32,
    seed: int = 42,
    bot: str = "heuristic",
    turn_mode: str = "sequential",
) -> CalibrationMetrics:
    """运行多局模拟器对局并按与实机严格对齐的去重语义收集校准指标。"""
    if turn_mode not in ("sequential", "turn_sync"):
        raise ValueError(f"Unsupported turn mode: {turn_mode!r}")
    cfg = replace(config or SimRulesConfig(), table_turn_mode=turn_mode)
    db = db or BlessingDB(_DEFAULT_BLESSINGS_PATH)
    env = WitchcraftBrawlEnv(cfg, db)

    bot_norm = bot.strip().lower()
    if bot_norm not in ("heuristic", "random"):
        raise ValueError(f"Unsupported bot type: {bot!r} (expected 'heuristic' or 'random')")

    if bot_norm == "heuristic":
        policies: List[Policy] = [HeuristicBot(db, env) for _ in range(cfg.num_players)]
    else:
        policies = [RandomBot() for _ in range(cfg.num_players)]

    match_rounds: List[int] = []
    total_settlements = 0
    loss_count = 0
    bust_count = 0
    penalties_by_r: Dict[int, List[float]] = defaultdict(list)
    win_gold_by_r: Dict[int, List[int]] = defaultdict(list)
    loss_gold_by_r: Dict[int, List[int]] = defaultdict(list)

    refresh_cost_counts: Counter[int] = Counter()
    total_shop_offers = 0
    discounted_offers = 0
    slot_totals: Counter[int] = Counter()
    slot_discounts: Counter[int] = Counter()
    reg_slot_totals: Counter[int] = Counter()
    reg_slot_discounts: Counter[int] = Counter()
    pre_full_counts: Counter[str] = Counter()
    post_full_counts: Counter[str] = Counter()
    pack_counts: Counter[str] = Counter()

    def _record_new_shelf(player_obj: Any) -> None:
        nonlocal total_shop_offers, discounted_offers
        is_full = env.shop_engine.count_regular_slots(player_obj) >= cfg.regular_blessing_slots
        for slot_idx in range(len(player_obj.shop_items)):
            if (
                slot_idx < len(player_obj.shop_locked)
                and player_obj.shop_locked[slot_idx]
            ):
                continue
            it: Optional[ShopItem] = player_obj.shop_items[slot_idx]
            if it is None:
                continue
            cat, _matched = _classify_shop_item(
                title=it.title,
                description=it.description,
                db=db,
            )
            total_shop_offers += 1
            is_disc = it.discount_pct > 0
            if is_disc:
                discounted_offers += 1
            slot_totals[slot_idx] += 1
            if is_disc:
                slot_discounts[slot_idx] += 1
            if cat == "regular_blessing":
                reg_slot_totals[slot_idx] += 1
                if is_disc:
                    reg_slot_discounts[slot_idx] += 1
            if is_full:
                post_full_counts[cat] += 1
            else:
                pre_full_counts[cat] += 1
            if cat == "pack":
                norm_pack = _normalize_pack_name(it.title)
                if norm_pack is not None:
                    pack_counts[norm_pack] += 1

    for i in range(n_matches):
        match_seed = seed + i
        state = env.reset(match_seed)
        action_rng = random.Random(match_seed ^ 0x5F3759DF)

        while not state.done:
            seat = env.current_actor()
            if seat is None:
                break
            legal = env.legal_actions(seat)
            obs = env.observe(seat, mode="public")
            action = policies[seat].select_action(obs, legal, action_rng)
            state, _rewards, done, info = env.step(seat, action)

            if info.get("round_settled"):
                summary = state.last_round_summary
                rnd = int(summary.get("round_num", state.round_num))
                pen = float(summary.get("penalty", cfg.failure_penalty(rnd)))
                scores = summary.get("scores", {})
                damages = summary.get("damages", {})
                busted_map = summary.get("busted", {})
                gold_gains = summary.get("gold_gains", {})
                for s_idx in scores:
                    total_settlements += 1
                    hp_loss = int(damages.get(s_idx, 0))
                    is_bust = bool(busted_map.get(s_idx, False))
                    g_gain = int(gold_gains.get(s_idx, 0))
                    penalties_by_r[rnd].append(pen)
                    if hp_loss > 0:
                        loss_count += 1
                        loss_gold_by_r[rnd].append(g_gain)
                    else:
                        win_gold_by_r[rnd].append(g_gain)
                    if is_bust:
                        bust_count += 1

                if not done and state.phase == "SHOP":
                    for pl in state.players:
                        if pl.alive:
                            rc = env.shop_engine.refresh_cost(pl)
                            refresh_cost_counts[rc] += 1
                            _record_new_shelf(pl)

            elif action.kind == ActionType.REFRESH and state.phase == "SHOP":
                pl = state.players[seat]
                rc = env.shop_engine.refresh_cost(pl)
                refresh_cost_counts[rc] += 1
                _record_new_shelf(pl)

            if done:
                break

        match_rounds.append(state.round_num)

    avg_rounds = round(statistics.mean(match_rounds), 3) if match_rounds else 0.0
    med_rounds = round(float(statistics.median(match_rounds)), 3) if match_rounds else 0.0

    return CalibrationMetrics(
        source="sim",
        matches_count=n_matches,
        total_settlements=total_settlements,
        avg_match_rounds=avg_rounds,
        median_match_rounds=med_rounds,
        loss_rate=round(loss_count / total_settlements, 4) if total_settlements > 0 else 0.0,
        bust_rate=round(bust_count / total_settlements, 4) if total_settlements > 0 else 0.0,
        penalty_by_round={
            r: round(statistics.mean(vals), 3) for r, vals in sorted(penalties_by_r.items())
        },
        win_gold_by_round={
            r: round(float(statistics.median(vals)), 3) for r, vals in sorted(win_gold_by_r.items())
        },
        loss_gold_by_round={
            r: round(float(statistics.median(vals)), 3) for r, vals in sorted(loss_gold_by_r.items())
        },
        total_shop_offers=total_shop_offers,
        overall_discount_rate=(
            round(discounted_offers / total_shop_offers, 4) if total_shop_offers > 0 else 0.0
        ),
        slot_discount_rates={
            s: round(slot_discounts[s] / slot_totals[s], 4) if slot_totals[s] > 0 else 0.0
            for s in range(5)
        },
        regular_blessing_slot_discount_rates={
            s: round(reg_slot_discounts[s] / reg_slot_totals[s], 4) if reg_slot_totals[s] > 0 else 0.0
            for s in range(5)
        },
        pre_full_category_shares=_shares_from_counter(pre_full_counts, SHOP_CATEGORIES),
        post_full_category_shares=_shares_from_counter(post_full_counts, SHOP_CATEGORIES),
        refresh_cost_counts=dict(sorted(refresh_cost_counts.items())),
        max_refresh_cost_seen=max(refresh_cost_counts.keys(), default=0),
        pack_type_shares=_shares_from_counter(pack_counts, STANDARD_PACK_NAMES),
    )


def compare_metrics(real: CalibrationMetrics, sim: CalibrationMetrics) -> CalibrationReport:
    """对比实机指标与模拟器指标，输出各项误差与诊断结论。"""
    avg_match_rounds_delta = round(sim.avg_match_rounds - real.avg_match_rounds, 3)
    loss_rate_delta = round(sim.loss_rate - real.loss_rate, 4)
    bust_rate_delta = round(sim.bust_rate - real.bust_rate, 4)
    overall_discount_rate_delta = round(sim.overall_discount_rate - real.overall_discount_rate, 4)
    slot_discount_deltas = {
        s: round(sim.slot_discount_rates.get(s, 0.0) - real.slot_discount_rates.get(s, 0.0), 4)
        for s in range(5)
    }
    pre_full_l1_error = round(
        sum(
            abs(sim.pre_full_category_shares.get(k, 0.0) - real.pre_full_category_shares.get(k, 0.0))
            for k in SHOP_CATEGORIES
        ),
        4,
    )
    post_full_l1_error = round(
        sum(
            abs(sim.post_full_category_shares.get(k, 0.0) - real.post_full_category_shares.get(k, 0.0))
            for k in SHOP_CATEGORIES
        ),
        4,
    )

    win_diffs = [
        sim.win_gold_by_round[r] - real.win_gold_by_round[r]
        for r in range(1, 6)
        if r in sim.win_gold_by_round and r in real.win_gold_by_round
    ]
    loss_diffs = [
        sim.loss_gold_by_round[r] - real.loss_gold_by_round[r]
        for r in range(1, 6)
        if r in sim.loss_gold_by_round and r in real.loss_gold_by_round
    ]
    win_gold_r1_5_delta = round(statistics.mean(win_diffs), 3) if win_diffs else 0.0
    loss_gold_r1_5_delta = round(statistics.mean(loss_diffs), 3) if loss_diffs else 0.0

    findings: List[str] = []
    if real.max_refresh_cost_seen <= 3 and sim.max_refresh_cost_seen <= 3:
        findings.append(
            f"刷新费用封顶一致：real_max={real.max_refresh_cost_seen}, sim_max={sim.max_refresh_cost_seen}（与连续刷新封顶 3 金实测吻合）。"
        )
    else:
        findings.append(
            f"刷新费用上限差异：real_max={real.max_refresh_cost_seen}, sim_max={sim.max_refresh_cost_seen}。"
        )

    findings.append(
        f"局均轮数：real={real.avg_match_rounds:.2f} (median={real.median_match_rounds:.1f}), "
        f"sim={sim.avg_match_rounds:.2f} (median={sim.median_match_rounds:.1f}), "
        f"delta={avg_match_rounds_delta:+.2f}。"
    )
    findings.append(
        f"经济曲线 R1~R5 中位差：win_gold_delta={win_gold_r1_5_delta:+.2f}, loss_gold_delta={loss_gold_r1_5_delta:+.2f}。"
    )
    findings.append(
        f"折扣触发率：real={real.overall_discount_rate:.1%}, sim={sim.overall_discount_rate:.1%} "
        f"(delta={overall_discount_rate_delta:+.1%})；槽位差={slot_discount_deltas}。"
    )
    findings.append(
        f"货架结构 L1 误差：满4槽前={pre_full_l1_error:.3f}，满4槽后={post_full_l1_error:.3f}。"
    )
    if post_full_l1_error > 0.15:
        findings.append(
            "满4槽后货架存在一定误差，主因实机刚买满4槽当轮遗留旧货架/OCR槽位串读仍含少量常规祝福，后续可在实机侧进一步区分新旧货架。"
        )
    if abs(loss_rate_delta) > 0.12:
        findings.append(
            f"掉血率偏差 {loss_rate_delta:+.1%}（模拟器统计全部 4 席位，实机日志仅录制己方 1 席位，人工玩家保血率通常高于 Bot 平均）。"
        )

    return CalibrationReport(
        real=real,
        sim=sim,
        avg_match_rounds_delta=avg_match_rounds_delta,
        loss_rate_delta=loss_rate_delta,
        bust_rate_delta=bust_rate_delta,
        overall_discount_rate_delta=overall_discount_rate_delta,
        slot_discount_deltas=slot_discount_deltas,
        pre_full_l1_error=pre_full_l1_error,
        post_full_l1_error=post_full_l1_error,
        win_gold_r1_5_delta=win_gold_r1_5_delta,
        loss_gold_r1_5_delta=loss_gold_r1_5_delta,
        findings=findings,
    )


def format_calibration_report(report: CalibrationReport) -> str:
    r = report.real
    s = report.sim
    reg_rates_real = "/".join(
        f"{r.regular_blessing_slot_discount_rates.get(i, 0.0):.1%}" for i in range(5)
    )
    reg_rates_sim = "/".join(
        f"{s.regular_blessing_slot_discount_rates.get(i, 0.0):.1%}" for i in range(5)
    )
    reg_l1 = sum(
        abs(
            s.regular_blessing_slot_discount_rates.get(i, 0.0)
            - r.regular_blessing_slot_discount_rates.get(i, 0.0)
        )
        for i in range(5)
    )
    lines: List[str] = [
        "=== 《巫术乱斗》Sim-vs-Real 日志校准报告 ===",
        f"样本量: real={r.matches_count}局/{r.total_settlements}结算/{r.total_shop_offers}去重商品 | "
        f"sim={s.matches_count}局/{s.total_settlements}结算/{s.total_shop_offers}去重商品",
        "",
        "| 指标 | Real | Sim | Delta / Error |",
        "| :--- | ---: | ---: | ---: |",
        f"| 局均轮数 (avg) | {r.avg_match_rounds:.2f} | {s.avg_match_rounds:.2f} | {report.avg_match_rounds_delta:+.2f} |",
        f"| 轮数中位数 (median) | {r.median_match_rounds:.1f} | {s.median_match_rounds:.1f} | {s.median_match_rounds - r.median_match_rounds:+.1f} |",
        f"| 掉血轮占比 (loss_rate) | {r.loss_rate:.1%} | {s.loss_rate:.1%} | {report.loss_rate_delta:+.1%} |",
        f"| 爆牌轮占比 (bust_rate) | {r.bust_rate:.1%} | {s.bust_rate:.1%} | {report.bust_rate_delta:+.1%} |",
        f"| R1~5 胜/负金块均值差 | - | - | win={report.win_gold_r1_5_delta:+.2f}, loss={report.loss_gold_r1_5_delta:+.2f} |",
        f"| 整体 -50% 折扣率 | {r.overall_discount_rate:.1%} | {s.overall_discount_rate:.1%} | {report.overall_discount_rate_delta:+.1%} |",
        "| 槽位0/1/2/3/4 折扣率 | "
        + "/".join(f"{r.slot_discount_rates.get(i, 0):.1%}" for i in range(5))
        + " | "
        + "/".join(f"{s.slot_discount_rates.get(i, 0):.1%}" for i in range(5))
        + f" | L1={sum(abs(v) for v in report.slot_discount_deltas.values()):.3f} |",
        f"| 常规祝福条件折扣率 | {reg_rates_real} | {reg_rates_sim} | L1={reg_l1:.3f} |",
        f"| <4槽前 货架结构 L1 | - | - | {report.pre_full_l1_error:.3f} |",
        f"| 4/4槽后 货架结构 L1 | - | - | {report.post_full_l1_error:.3f} |",
        f"| 最大刷新费用 (max_rc) | {r.max_refresh_cost_seen} | {s.max_refresh_cost_seen} | {s.max_refresh_cost_seen - r.max_refresh_cost_seen:+d} |",
        "",
        f"胜轮金块曲线(Real): {r.win_gold_by_round}",
        f"胜轮金块曲线(Sim) : {s.win_gold_by_round}",
        f"负轮金块曲线(Real): {r.loss_gold_by_round}",
        f"负轮金块曲线(Sim) : {s.loss_gold_by_round}",
        f"扣血倍率曲线(Real): {r.penalty_by_round}",
        f"扣血倍率曲线(Sim) : {s.penalty_by_round}",
        f"刷新费分布(Real)  : {r.refresh_cost_counts}",
        f"刷新费分布(Sim)   : {s.refresh_cost_counts}",
        f"<4槽占比(Real)    : {r.pre_full_category_shares}",
        f"<4槽占比(Sim)     : {s.pre_full_category_shares}",
        f"4/4槽占比(Real)   : {r.post_full_category_shares}",
        f"4/4槽占比(Sim)    : {s.post_full_category_shares}",
        f"牌包分布(Real)    : {r.pack_type_shares}",
        f"牌包分布(Sim)     : {s.pack_type_shares}",
        "",
        "诊断结论:",
    ]
    for f in report.findings:
        lines.append(f"- {f}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="《巫术乱斗》Sim-to-Real 对局日志校准器")
    parser.add_argument("--logs", type=Path, default=_ROOT_DIR / "data" / "match_logs", help="实机日志目录")
    parser.add_argument("--matches", type=int, default=32, help="仿真对局数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--bot", type=str, default="heuristic", choices=["heuristic", "random"], help="仿真策略")
    parser.add_argument("--pool", type=str, default="m2", choices=["m1", "m2", "all"], help="祝福池模式")
    parser.add_argument(
        "--turn-mode",
        type=str,
        default="sequential",
        choices=["sequential", "turn_sync"],
        help="牌桌回合模式",
    )
    args = parser.parse_args(argv)

    db = BlessingDB(_DEFAULT_BLESSINGS_PATH)
    cfg = SimRulesConfig(blessing_pool_mode=args.pool, m1_implemented_only=(args.pool == "m1"))
    real = extract_real_metrics(args.logs, db=db)
    sim = collect_sim_metrics(
        config=cfg,
        db=db,
        n_matches=args.matches,
        seed=args.seed,
        bot=args.bot,
        turn_mode=args.turn_mode,
    )
    report = compare_metrics(real, sim)
    print(format_calibration_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
