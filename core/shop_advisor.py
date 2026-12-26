from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.models import GameState, OpponentScout, ShopItem, Suit


@dataclass
class OpponentIntel:
    player_name: str
    arch_id: Optional[str]
    archetype_label: str
    tier: str
    confidence: str  # "已锁定" | "疑似" | "待观察"
    threat_peak: str
    weakness: str
    key_facts: str


@dataclass
class BuildRoute:
    arch_id: str
    label: str
    tier: str
    fit_score: float
    progress_pct: int
    owned_cores: List[str]
    missing_cores: List[str]
    pack_priority: List[str]
    gameplan: str
    short_label: str = ""


@dataclass
class BuildDiagnosis:
    stage: str  # "early" | "mid" | "late"
    stage_cn: str
    stage_advice: str
    primary_route: BuildRoute
    secondary_route: Optional[BuildRoute]
    deck_stats_summary: str
    dominant_suit: Optional[str]
    slots_used: int
    slots_max: int
    is_committed: bool = False
    manual_override: bool = False

    @property
    def is_uncommitted(self) -> bool:
        return not self.is_committed


@dataclass
class ShopRecommendation:
    slot_index: int
    title: str
    score: float  # 0 ~ 10
    action: str  # "必买" | "买不起先锁定" | "强烈推荐" | "推荐" | "可考虑" | "慎占槽/跳过" | "冲突避坑"
    reason: str
    price: Optional[int] = None
    matched_blessing_id: Optional[str] = None
    occupies_slot: bool = True


@dataclass
class ShopPlan:
    headline: str
    refresh_advice: str
    diagnosis: BuildDiagnosis
    recommendations: List[ShopRecommendation] = field(default_factory=list)
    compact_action: str = ""


class BlessingDB:
    def __init__(self, json_path: Path) -> None:
        self.json_path = json_path
        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.blessings: List[Dict[str, Any]] = data.get("blessings", [])
        self.archetypes: Dict[str, Dict[str, Any]] = data.get("archetypes", {})
        self.enchantments: Dict[str, Dict[str, str]] = data.get("enchantments", {})
        self.desc_signatures: List[Dict[str, Any]] = data.get("desc_signatures", [])
        self.by_id: Dict[str, Dict[str, Any]] = {b["id"]: b for b in self.blessings}

    def match_name(self, raw_text: str) -> Optional[Dict[str, Any]]:
        clean = raw_text.replace("“", "").replace("”", "").replace('"', "").strip()
        if not clean:
            return None
        for b in self.blessings:
            aliases = [a.replace("“", "").replace("”", "") for a in b.get("aliases", [])]
            if b["name"] == clean or clean in aliases:
                return b
        for b in self.blessings:
            if len(b["name"]) >= 2 and (b["name"] in clean or clean in b["name"]):
                return b
        return None

    def match_by_description(self, desc_text: str) -> Optional[Dict[str, Any]]:
        """当标题被悬浮遮挡或上移时，通过词条关键句兜底反查已知祝福。"""
        txt = desc_text.replace(" ", "").strip()
        if len(txt) < 8:
            return None
        desc_hints = {
            "首次获得该祝福时，选择一个花色": "morph_suit",
            "随机将牌库中1张变为该花色": "morph_suit",
            "每当你获得该花色的牌，点数上限+1": "converge_suit",
            "若你手牌中所有牌花色相同": "cluster_flush",
            "若你的手牌中只有肖像牌": "kings_portrait",
            "若你的牌库中只有肖像牌": "award_medal",
            "所有<7的数字牌点数+1": "gravity_of_7",
            "赋予1张牌附术·黄金": "perpetual_check",
            "赋予1张牌附术·多彩": "parade_float",
            "若这张牌为红桃": "crimson_form",
            "若这张牌为方片": "crimson_form",
            "若这张牌为黑桃": "dark_humor",
            "若这张牌为梅花": "dark_humor",
            "每当你抽到该花色的牌": "grow_strong",
            "若点数≤24，阻止爆牌": "elegy_of_7",
            "将点数设置为21": "elegy_of_7",
            "赋予手牌中所有7附术·黄金": "gift_of_7",
            "若你的手牌中有7": "gift_of_7",
            "你的手牌上限始终为3张": "disarmament",
            "当你抽取第4张牌时": "disarmament",
            "超出点数上限≥9点": "tyrant",
            "本轮点数上限+10": "tyrant",
            "获得3张带有随机附术的A": "elitism",
            "删除3张牌，获得3张带有随机附术": "elitism",
        }
        for pat, bid in desc_hints.items():
            if pat in txt and bid in self.by_id:
                return self.by_id[bid]
        return None

    def match_desc_signature(self, text: str) -> Optional[Dict[str, Any]]:
        compact = text.replace(" ", "")
        for sig in self.desc_signatures:
            if sig.get("pattern", "") in compact:
                return sig
        return None


def _normalize_suit_name(suit: Optional[str]) -> Optional[str]:
    if not suit:
        return None
    s = suit.strip()
    if s in ("方片", "方块"):
        return "方块"
    return s


def _extract_mentioned_suits(text: str) -> set[str]:
    suits: set[str] = set()
    for kw, canon in (("黑桃", "黑桃"), ("红桃", "红桃"), ("梅花", "梅花"), ("方块", "方块"), ("方片", "方块")):
        if kw in text:
            suits.add(canon)
    return suits


def _owned_core_archetypes(owned_set: set[str], db: BlessingDB) -> Dict[str, List[str]]:
    """提取已持有核心祝福明确绑定的非 general 流派（避免泛用组件误锁流派）。"""
    arch_to_names: Dict[str, List[str]] = {}
    for obid in owned_set:
        ob = db.by_id.get(obid)
        if not ob:
            continue
        raw_archs = ob.get("archetypes", [])
        if "general" in raw_archs:
            continue
        non_gen = [a for a in raw_archs if a != "general" and a in db.archetypes]
        if len(non_gen) == 1:
            arch_to_names.setdefault(non_gen[0], []).append(ob["name"])
        elif len(non_gen) == 2:
            for aid in non_gen:
                if obid in db.archetypes[aid].get("core_blessings", []):
                    arch_to_names.setdefault(aid, []).append(ob["name"])
    return arch_to_names


def _detect_blessing_conflicts(
    bid: str,
    matched: Dict[str, Any],
    owned_set: set[str],
    diag: BuildDiagnosis,
    db: BlessingDB,
) -> List[str]:
    """双向检测祝福级 anti_synergies 与流派级 anti_archetypes 冲突。"""
    conflicts: List[str] = []
    cand_anti_bids = set(matched.get("anti_synergies", []))
    cand_anti_archs = set(matched.get("anti_archetypes", []))
    item_archs = set(matched.get("archetypes", []))
    item_non_gen = [a for a in matched.get("archetypes", []) if a != "general" and a in db.archetypes]
    primary_arch = diag.primary_route.arch_id

    # 1. 双向祝福 ID 冲突
    anti_blessing_names: List[str] = []
    for obid in owned_set:
        ob = db.by_id.get(obid)
        if not ob:
            continue
        if bid in ob.get("anti_synergies", []) or obid in cand_anti_bids:
            anti_blessing_names.append(ob["name"])
    if anti_blessing_names:
        conflicts.append(f"与已有【{'/'.join(anti_blessing_names)}】严重冲突，易内鬼自爆")

    # 2. 候选祝福的 anti_archetypes 命中当前主构筑或已持有核心祝福所属流派
    hit_archs: List[str] = []
    if diag.is_committed and primary_arch in cand_anti_archs:
        hit_archs.append(primary_arch)
    owned_core_archs = _owned_core_archetypes(owned_set, db)
    for aid in owned_core_archs:
        if aid in cand_anti_archs and aid not in hit_archs:
            hit_archs.append(aid)
    if hit_archs:
        labels = [db.archetypes[a].get("short_label", a) for a in hit_archs if a in db.archetypes]
        conflicts.append(f"与当前「{'/'.join(labels)}」流派严重冲突，切忌乱拿")

    # 3. 反向：已持有祝福的 anti_archetypes 命中候选祝福的主流派
    if item_non_gen and "general" not in item_archs:
        cand_main_arch = item_non_gen[0]
        rev_names: List[str] = []
        for obid in owned_set:
            ob = db.by_id.get(obid)
            if not ob:
                continue
            ob_anti_archs = set(ob.get("anti_archetypes", []))
            if cand_main_arch in ob_anti_archs:
                if diag.is_committed and primary_arch in item_archs and primary_arch not in ob_anti_archs:
                    continue
                shared_ok = (set(item_non_gen) - ob_anti_archs) & set(ob.get("archetypes", []))
                if shared_ok:
                    continue
                rev_names.append(ob["name"])
        if rev_names:
            main_lbl = db.archetypes[cand_main_arch].get("short_label", cand_main_arch)
            conflicts.append(f"与已有【{'/'.join(rev_names)}】冲突（忌拿「{main_lbl}」组件）")

    return conflicts


def analyze_build(state: GameState, db: BlessingDB) -> BuildDiagnosis:
    """结合当前轮次、已持祝福与牌库结构，实时诊断最优构筑路线与缺口。"""
    if state.round_num <= 2:
        stage = "early"
        stage_cn = f"第{state.round_num}轮·前期定流派"
        stage_advice = "常规祝福仅4格且不可替换！优先抓核心轴/经济祝福，拒绝无成长性的打折过渡件。"
    elif state.round_num <= 5:
        stage = "mid"
        stage_cn = f"第{state.round_num}轮·中期成型期"
        stage_advice = "补齐流派核心组件（买不起立刻锁定），多买定向卡包与附术牌优化牌库质量。"
    else:
        stage = "late"
        stage_cn = f"第{state.round_num}轮·后期冲上限"
        stage_advice = "拉满点数上限与容错（命结/回溯附术），警惕高爆发对手，避免杂牌污染核心牌库。"

    all_cards = state.hand + state.remaining_deck + state.discarded
    suit_known_cards = (state.hand if state.hand_suits_known else []) + state.remaining_deck + state.discarded
    total_cards = len(all_cards)
    dominant_suit: Optional[str] = None
    suit_ratio = 0.0
    portrait_cnt = 0
    big_cnt = 0
    seven_cnt = 0

    if total_cards > 0:
        suit_counts = Counter(c.suit for c in suit_known_cards if c.suit != Suit.WILD)
        if suit_counts and len(suit_known_cards) > 0:
            top_suit, top_n = suit_counts.most_common(1)[0]
            dominant_suit = top_suit.cn_name
            suit_ratio = top_n / len(suit_known_cards)
        portrait_cnt = sum(1 for c in all_cards if c.is_portrait)
        # 注意：8/9/10 才是大牌（J/Q/K 为肖像牌），避免把肖像牌误算进大牌流导致误判食腐夺城
        big_cnt = sum(1 for c in all_cards if c.rank in ("8", "9", "10"))
        seven_cnt = sum(1 for c in all_cards if c.rank == "7")
        deck_summary = (
            f"牌库{total_cards}张 ｜ 主花色:{dominant_suit or '均衡'}({suit_ratio*100:.0f}%) "
            f"｜ 大牌(8-10):{big_cnt} ｜ 肖像:{portrait_cnt} ｜ 7点:{seven_cnt}"
        )
    elif state.deck_count_ocr is not None and state.deck_count_ocr > 0:
        deck_summary = f"牌库{state.deck_count_ocr}张（点开己方牌库可同步花色与点数分布）"
    else:
        deck_summary = "未扫牌库（点开己方牌库/祝福面板即可自动同步）"

    owned_set = set(state.blessing_ids)
    manual_arch = state.manual_archetype if (state.manual_archetype in db.archetypes) else None
    routes_with_ev: List[Tuple[float, BuildRoute]] = []

    for arch_id, acfg in db.archetypes.items():
        cores = acfg.get("core_blessings", [])
        flex = acfg.get("flex_blessings", [])
        owned_cores = [db.by_id[c]["name"] for c in cores if c in owned_set and c in db.by_id]
        missing_cores = [db.by_id[c]["name"] for c in cores if c not in owned_set and c in db.by_id]

        # 统计实打实的流派证据分（与 T0 梯队分严格分离，防止零证据时硬推食腐夺城）
        evidence = len(owned_cores) * 4.5
        for f in flex:
            if f in owned_set:
                fb = db.by_id.get(f, {})
                specific_archs = [a for a in fb.get("archetypes", []) if a != "general"]
                # 专属流派组件（如 同化、联姻、7的赠物）给更高定向权重
                evidence += 3.6 if specific_archs == [arch_id] else 1.4

        # Deck composition affinity
        if total_cards > 0:
            if arch_id == "flush" and suit_ratio >= 0.42:
                evidence += 3.0 * suit_ratio + (1.2 if suit_ratio >= 0.55 else 0.0)
            elif arch_id == "portrait" and (portrait_cnt / total_cards) >= 0.28:
                evidence += 3.5 * (portrait_cnt / total_cards)
            elif arch_id == "scavenger_big" and big_cnt >= 4 and (big_cnt / total_cards) >= 0.42:
                evidence += 2.5 * (big_cnt / total_cards)
            elif arch_id == "all_seven" and seven_cnt >= 2:
                evidence += 1.4 * seven_cnt
            elif arch_id == "swarm_deck" and total_cards >= 14:
                evidence += 2.2

        # Penalty for owned anti-synergies (bidirectional) & anti_archetypes
        anti_penalty = 0.0
        owned_core_archs = set(_owned_core_archetypes(owned_set, db).keys())
        for bid in owned_set:
            b = db.by_id.get(bid)
            if not b:
                continue
            anti = set(b.get("anti_synergies", []))
            anti_archs = set(b.get("anti_archetypes", []))
            core_anti_hit = any(
                (c in anti) or (bid in db.by_id.get(c, {}).get("anti_synergies", []))
                for c in cores
            )
            reverse_arch_hit = any(
                bool(owned_core_archs & set(db.by_id.get(c, {}).get("anti_archetypes", [])))
                for c in cores
            )
            if core_anti_hit or (arch_id in anti_archs) or reverse_arch_hit:
                anti_penalty += 3.5

        tier_str = acfg.get("tier", "T1.5")
        tier_bonus = {"T0": 2.0, "T0.5": 1.7, "T1": 1.4, "T1.5": 1.0, "T2": 0.7}.get(tier_str, 1.0)
        fit = evidence - anti_penalty + tier_bonus
        if manual_arch == arch_id:
            fit += 100.0

        prog = int(round(100 * len(owned_cores) / max(1, min(3, len(cores)))))
        route = BuildRoute(
            arch_id=arch_id,
            label=acfg["label"],
            short_label=acfg.get("short_label", acfg["label"][:4]),
            tier=tier_str,
            fit_score=round(fit, 2),
            progress_pct=min(100, prog),
            owned_cores=owned_cores,
            missing_cores=missing_cores,
            pack_priority=acfg.get("pack_priority", []),
            gameplan=acfg.get("gameplan", ""),
        )
        routes_with_ev.append((evidence - anti_penalty, route))

    routes_with_ev.sort(key=lambda pair: (pair[1].fit_score, pair[0]), reverse=True)
    top_ev, top_route = routes_with_ev[0]
    is_committed = bool(manual_arch) or (top_ev >= 1.8)

    if is_committed:
        primary = top_route
        secondary = routes_with_ev[1][1] if len(routes_with_ev) > 1 else None
    else:
        primary = BuildRoute(
            arch_id="uncommitted",
            label="尚未定型 · 看商店发牌转流派",
            short_label="未定型",
            tier="灵活",
            fit_score=0.0,
            progress_pct=0,
            owned_cores=[],
            missing_cores=[],
            pack_priority=["附术变化(回溯/黄金)", "按首个核心祝福定主卡包"],
            gameplan=(
                "当前尚未同步到核心祝福（或处于开局定型期），不会强行绑定单一套路！"
                "进商店看先发哪套核心就转哪套：食腐/夺城→大牌，汇聚/变形/集群/分支→同花，绯色/黑色幽默/花车→多彩，"
                "虚张/歌莉娅→快攻，列王/授勋→肖像，7系列→全7。"
                "买完祝福后点开左下「巫术祝福」自动同步，或在上方直接点对应流派按钮锁定。"
            ),
        )
        secondary = None

    slots_used = sum(
        1 for bid in state.blessing_ids if db.by_id.get(bid, {}).get("occupies_slot", True)
    )
    # If unknown blessing names were synced via TAB, count only those that occupy regular slots
    non_extra_name_count = 0
    for n in state.blessing_names:
        m = db.match_name(n)
        if m is not None:
            if m.get("occupies_slot", True):
                non_extra_name_count += 1
        elif not any(ex in n for ex in ("命结", "裁军", "消费主义", "孤注一掷")):
            non_extra_name_count += 1
    slots_used = max(slots_used, non_extra_name_count)
    if state.blessing_count_ocr is not None:
        slots_used = max(slots_used, min(state.blessing_count_max, state.blessing_count_ocr))

    return BuildDiagnosis(
        stage=stage,
        stage_cn=stage_cn,
        stage_advice=stage_advice,
        primary_route=primary,
        secondary_route=secondary,
        deck_stats_summary=deck_summary,
        dominant_suit=dominant_suit,
        slots_used=slots_used,
        slots_max=state.blessing_count_max,
        is_committed=is_committed,
        manual_override=bool(manual_arch),
    )


def evaluate_shop_plan(state: GameState, db: BlessingDB) -> ShopPlan:
    """生成构筑优先的商店完整行动方案（必买 / 锁定 / 刷新 / 避坑）。"""
    diag = analyze_build(state, db)
    owned_set = set(state.blessing_ids)
    slots_left = max(0, diag.slots_max - diag.slots_used)
    primary_arch = diag.primary_route.arch_id
    secondary_arch = diag.secondary_route.arch_id if diag.secondary_route else ""

    # Pre-analyze scouted opponents once for shop-level counterplay
    rose_feed_opps: List[str] = []
    scav_opps: List[str] = []
    aggro_opps: List[str] = []
    for sc in state.scouted_opponents.values():
        intel = diagnose_opponent(sc, db)
        sc_bids = set(sc.blessing_ids)
        if intel.arch_id in ("flush", "swarm_deck") or bool(sc_bids & {"all_souls", "expand_army", "converge_suit", "grow_strong"}):
            rose_feed_opps.append(intel.player_name)
        if intel.arch_id == "scavenger_big" or bool(sc_bids & {"scavenger", "siege_city"}):
            scav_opps.append(intel.player_name)
        if (
            intel.arch_id == "goliath_aggro"
            or bool(sc_bids & {"goliath", "bluff_high"})
            or (sc.point_limit is not None and sc.point_limit >= 30)
        ):
            aggro_opps.append(intel.player_name)

    recs: List[ShopRecommendation] = []
    for item in state.shop_items:
        matched = db.match_name(item.title) or db.match_by_description(f"{item.title} {item.description}")
        display_title = matched["name"] if matched else item.title
        score = 4.8
        reasons: List[str] = []
        bid: Optional[str] = None
        occupies_slot = True
        is_conflict = False
        is_already_owned = False

        if matched:
            bid = matched["id"]
            occupies_slot = bool(matched.get("occupies_slot", True))
            role = matched.get("role", "flex")
            item_archs = set(matched.get("archetypes", []))
            base_tier = float(matched.get("base_tier", 3.5))
            score = base_tier * 1.45

            if bid in owned_set:
                is_already_owned = True
                score = 0.5
                reasons.append("已持有该祝福（或防 OCR 误判）")
            elif not occupies_slot:
                # 1. Special non-slot extra blessings (命结 / 消费主义 / 孤注一掷 / 裁军)
                conflict_reasons = _detect_blessing_conflicts(bid, matched, owned_set, diag, db)
                syn_hits = []
                for obid in owned_set:
                    ob = db.by_id.get(obid)
                    if ob and (obid in matched.get("synergies", []) or bid in ob.get("synergies", [])):
                        syn_hits.append(ob["name"])

                if conflict_reasons:
                    is_conflict = True
                    score = 1.5
                    reasons.extend(conflict_reasons)
                elif role == "extra_blessing_conditional":
                    # 有规则副作用的附加祝福（如「裁军」锁死3张手牌上限），仅在契合流派/核心时推荐
                    if primary_arch in item_archs or syn_hits:
                        score = max(8.2, base_tier * 1.9 + min(1.5, 0.7 * len(syn_hits)))
                        if syn_hits:
                            reasons.append(f"不占常规槽且与【{'/'.join(syn_hits)}】强联动！")
                        else:
                            reasons.append(f"不占常规槽且契合「{diag.primary_route.label}」！")
                    else:
                        score = 4.2
                        reasons.append("附加祝福虽不占槽但会锁死规则（仅推荐全7/肖像等特定流派，其他流派慎拿）")
                else:
                    score = max(8.2, base_tier * 1.85)
                    if primary_arch in item_archs:
                        score += 0.8
                    reasons.append("额外祝福不占4个常规槽！" + matched.get("description", "")[:42])
            else:
                # 2. Check anti-synergies with currently owned blessings
                conflict_reasons = _detect_blessing_conflicts(bid, matched, owned_set, diag, db)
                if conflict_reasons:
                    is_conflict = True
                    score -= 4.8
                    reasons.extend(conflict_reasons)

                # 3. Direct synergy with owned blessings
                syn_hits = []
                for obid in owned_set:
                    ob = db.by_id.get(obid)
                    if ob and (obid in matched.get("synergies", []) or bid in ob.get("synergies", [])):
                        syn_hits.append(ob["name"])
                if syn_hits:
                    score += min(3.2, 1.8 * len(syn_hits))
                    reasons.append(f"与已有【{'/'.join(syn_hits)}】强联动")

                # 4. Fit with diagnosed primary/secondary route
                if diag.is_committed:
                    if primary_arch in item_archs:
                        score += 1.8
                        if not syn_hits:
                            reasons.append(f"契合当前主构筑「{diag.primary_route.label}」")
                    elif secondary_arch and secondary_arch in item_archs and len(owned_set) <= 1 and not diag.manual_override:
                        score += 0.6
                        reasons.append(f"可作为备选转型「{diag.secondary_route.label}」")
                    elif (len(owned_set) >= 1 or diag.manual_override) and "general" not in item_archs and not syn_hits:
                        score -= 2.0
                        reasons.append(f"偏离当前「{diag.primary_route.short_label}」，易浪费永久槽位")
                else:
                    # 尚未定型：按单卡所属流派本身强度公平推荐起手方向，绝不强推食腐夺城
                    non_gen = [a for a in matched.get("archetypes", []) if a != "general" and a in db.archetypes]
                    if non_gen and role in ("core", "economy", "scaling"):
                        best_open = max(
                            non_gen,
                            key=lambda a: {"T0": 4, "T0.5": 3, "T1": 2, "T1.5": 1, "T2": 0}.get(
                                db.archetypes[a].get("tier", "T1.5"), 1
                            ),
                        )
                        open_cfg = db.archetypes[best_open]
                        open_bonus = {"T0": 1.2, "T0.5": 1.0, "T1": 0.8, "T1.5": 0.5, "T2": 0.3}.get(
                            open_cfg.get("tier", "T1.5"), 0.5
                        )
                        score += open_bonus
                        reasons.append(f"可借此起手转入「{open_cfg['label']}」({open_cfg.get('tier', '')})")

                # 5. Permanent 4-slot opportunity cost guard
                if role == "filler":
                    score -= 1.6
                    reasons.append("纯数值过渡件无成长性，慎占4个永久常规槽")
                elif role == "trap_risk":
                    score -= 1.8
                    reasons.append("干扰件可能反向喂肥对手同花/扩军，慎拿")
                elif role == "economy" and diag.stage == "early":
                    score += 0.9
                    reasons.append("前期优质经济祝福，利于中后期滚雪球")

                if slots_left == 1 and score < 7.8:
                    score -= 1.2
                    reasons.append("仅剩最后1个永久槽，务必留给核心终端")

            # 6. Scouted-opponent counterplay adjustments
            if not is_already_owned:
                if bid == "rose_interfere" and rose_feed_opps:
                    score -= 2.2
                    reasons.append(f"桌上【{'、'.join(rose_feed_opps)}】为同花/扩军/众魂对手，拿「玫瑰」会反向喂肥对手")
                if bid == "dread_limit" and scav_opps:
                    score -= 2.8
                    reasons.append(f"⚠️ 高危警告：桌上【{'、'.join(scav_opps)}】为食腐夺城对手，拿「忌惮」会帮其白嫖拉高上限！")
                if state.round_num <= 3 and aggro_opps and not is_conflict and bid in ("fate_knot", "revive_buff", "elegy_of_7", "enlist_check"):
                    score += 0.6
                    reasons.append(f"桌上【{'、'.join(aggro_opps)}】前期抢血/高上限爆发凶猛，保血容错价值提升")

        else:
            # Uncatalogued item: Card packs / Enchantment packs / New blessings
            txt = f"{item.title} {item.description}"
            title_pack_kws = ("牌包", "卡牌包", "卡包", "变化", "移除", "删除")
            desc_pack = (
                ("随机查看" in item.description)
                or ("加入牌库" in item.description)
                or ("移除" in item.description and "牌" in item.description)
                or ("删除" in item.description and "牌" in item.description)
            )
            is_pack = any(k in item.title for k in title_pack_kws) or desc_pack
            if is_pack:
                occupies_slot = False
                score = 6.2
                reasons.append("不占祝福槽的牌库构筑项")
                if primary_arch == "scavenger_big" and any(k in txt for k in ("大牌", "附术", "回溯", "黄金")):
                    score += 2.3
                    reasons.append("食腐夺城核心补牌方向")
                elif primary_arch == "flush":
                    dom_norm = _normalize_suit_name(diag.dominant_suit)
                    mentioned_suits = _extract_mentioned_suits(txt)
                    is_rainbow_or_morph = any(k in txt for k in ("花色变化", "多彩", "附术"))
                    if dom_norm:
                        if dom_norm in mentioned_suits or is_rainbow_or_morph:
                            score += 2.3
                            reasons.append("同花流核心补色/多彩方向")
                        elif mentioned_suits:
                            score -= 2.5
                            reasons.append(f"异色牌包会稀释主花色（{diag.dominant_suit}）浓度")
                    elif is_rainbow_or_morph or "花色" in txt or mentioned_suits:
                        score += 2.3
                        reasons.append("同花流核心补色/多彩方向")
                elif primary_arch == "multicolor_enchant" and any(k in txt for k in ("附术", "多彩", "牌包")):
                    score += 2.2
                    reasons.append("多彩双形流核心附术方向")
                elif primary_arch == "portrait" and any(k in txt for k in ("肖像", "移除", "删除", "附术")):
                    score += 2.4
                    reasons.append("肖像流精准滤牌方向")
                elif primary_arch == "all_seven" and any(k in txt for k in ("移除", "删除", "7", "附术")):
                    score += 2.0
                    reasons.append("全7流提纯方向")
                elif primary_arch == "swarm_deck":
                    score += 1.5
                    reasons.append("扩军堆牌直接增加牌库厚度")
                for ench, einfo in db.enchantments.items():
                    if ench in txt:
                        score += 1.2 if einfo["tier"] == "S" else 0.7
                        reasons.append(f"含{einfo['tier']}级附术「{ench}」")
            else:
                # Check description signature bank for known-effect uncatalogued blessings
                sig = db.match_desc_signature(txt)
                if sig:
                    display_title = sig.get("title", display_title)
                    score += float(sig.get("score_bonus", 1.0))
                    if primary_arch in sig.get("archetypes", []):
                        score += 1.6
                        reasons.append(f"契合「{diag.primary_route.label}」")
                    reasons.append(sig.get("hint", ""))
                # Unknown blessing text heuristic
                if "不占用" in txt:
                    occupies_slot = False
                    score += 2.5
                    reasons.append("不占常规祝福槽")
                if "进入巫术商店时" in txt or "每轮" in txt or "每当你" in txt:
                    score += 1.6
                    reasons.append("具备跨轮次成长/经济引擎潜力")
                if "点数上限+" in txt:
                    score += 0.9
                    reasons.append("提供点数上限")
                if "额外点数+" in txt:
                    score += 0.9
                    reasons.append("提供结算额外点数")
                if "巫术金块+" in txt:
                    score += 0.8
                    reasons.append("提供金块经济")
                if "附术" in txt:
                    for ench, einfo in db.enchantments.items():
                        if ench in txt:
                            score += 0.9 if einfo["tier"] == "S" else 0.5
                            reasons.append(f"含{einfo['tier']}级附术「{ench}」能力")
                if not reasons:
                    reasons.append("未收录新祝福（按词条关键词临时评估）")

        is_slot_full = (not is_already_owned) and (slots_left == 0) and occupies_slot
        if is_slot_full:
            score = 0.0
            reasons.append("常规祝福槽已满(4/4)，无法购买占槽祝福")
        elif is_conflict and not is_already_owned:
            score = min(score, 2.5)

        if item.discount_pct >= 50 and not is_conflict and not is_slot_full and not is_already_owned and score >= 5.2:
            score += 0.6
            reasons.append("半价折扣加分（不盲买弱件）")

        score = max(0.0, min(10.0, round(score, 1)))

        # Decide exact action label (including Lock if unaffordable!)
        can_afford = (item.price is None) or (state.gold >= item.price)
        if is_already_owned:
            action = "已持有/跳过"
        elif is_slot_full:
            action = "槽满不可买"
        elif is_conflict:
            action = "冲突避坑"
        elif score >= 8.6:
            action = "必买" if can_afford else ("已锁定(攒钱买)" if item.is_locked else "买不起先锁定")
        elif score >= 7.2:
            action = "强烈推荐" if can_afford else ("已锁定(攒钱买)" if item.is_locked else "买不起先锁定")
        elif score >= 6.0:
            action = "推荐"
        elif score >= 4.8:
            action = "可考虑"
        else:
            action = "慎占槽/跳过"

        if action == "已锁定(攒钱买)":
            reasons.append("已锁定，下轮攒够金块即可购买")

        recs.append(
            ShopRecommendation(
                slot_index=item.slot_index,
                title=display_title,
                score=score,
                action=action,
                reason="；".join(reasons) if reasons else "常规收益",
                price=item.price,
                matched_blessing_id=bid,
                occupies_slot=occupies_slot,
            )
        )

    recs.sort(key=lambda r: r.score, reverse=True)

    # Synthesize overall shop headline, compact mini-bar action, & refresh advice
    if not recs:
        headline = "当前商店暂无商品可评估"
        compact_action = "待进店"
        refresh_advice = "请确认游戏处于巫术商店界面。"
    else:
        top = recs[0]
        ref_cost = state.shop_refresh_cost
        any_locked = any(it.is_locked for it in state.shop_items)
        if top.action in ("必买", "强烈推荐"):
            headline = f"优先拿下槽位{top.slot_index + 1}【{top.title}】({top.score}/10)"
            refresh_advice = "买完核心件后，若仍有盈余金块且急缺流派组件可考虑刷新，否则留钱买卡包。"
        elif top.action == "买不起先锁定":
            headline = f"立刻锁定槽位{top.slot_index + 1}【{top.title}】，下轮买下！"
            refresh_advice = "锁定目标后本轮不要盲目乱买过渡祝福占槽。"
        elif top.action == "已锁定(攒钱买)":
            price_note = f"到¥{top.price}" if top.price is not None else ""
            headline = f"槽位{top.slot_index + 1}【{top.title}】已锁定，攒钱{price_note}买下！"
            refresh_advice = "核心已锁定，优先攒钱买下，不要盲目刷新浪费金块。"
        elif top.action == "推荐":
            headline = f"可考虑入手槽位{top.slot_index + 1}【{top.title}】({top.score}/10)"
            refresh_advice = "如非核心关键件，优先保留祝福槽或攒金块刷新找核心。"
        else:
            headline = "本页无核心高价值商品，切忌为了折扣乱占永久槽！"
            refresh_advice = "建议直接点【刷新】找核心组件，或保留金块留到下轮买卡包/核心祝福。"

        if ref_cost == 0:
            if any_locked:
                refresh_advice = "当前【刷新免费(¥0)】，且免费刷新不会刷掉已锁槽位，可直接刷新找其他核心！"
            elif top.action in ("必买", "强烈推荐"):
                refresh_advice = "当前【刷新免费(¥0)】，买完高价值项后可直接白嫖刷新！"
            else:
                refresh_advice = "当前【刷新免费(¥0)】，直接白嫖刷新找核心组件！"
        elif ref_cost is not None and state.gold < ref_cost:
            refresh_advice = (
                f"当前金块(¥{state.gold})不足刷新费(¥{ref_cost})，先攒钱不建议硬刷，留钱下轮买核心/卡包。"
            )

        # Build concise 1-line compact action for collapsed mini top bar
        picks: List[str] = []
        for r in recs[:2]:
            if r.action in ("必买", "强烈推荐"):
                picks.append(f"抢槽{r.slot_index + 1}【{r.title}】")
            elif r.action == "买不起先锁定":
                picks.append(f"锁槽{r.slot_index + 1}【{r.title}】")
            elif r.action == "已锁定(攒钱买)":
                picks.append(f"已锁槽{r.slot_index + 1}【{r.title}】")
            elif r.action == "推荐" and not picks:
                picks.append(f"可买槽{r.slot_index + 1}【{r.title}】")
        if picks:
            compact_action = " · ".join(picks)
        else:
            compact_action = "跳过/刷新找核心"

    return ShopPlan(
        headline=headline,
        refresh_advice=refresh_advice,
        diagnosis=diag,
        recommendations=recs,
        compact_action=compact_action,
    )


# Backward-compatible alias for existing tests
def evaluate_shop(state: GameState, db: BlessingDB) -> List[ShopRecommendation]:
    return evaluate_shop_plan(state, db).recommendations


def diagnose_opponent(scout: OpponentScout, db: BlessingDB) -> OpponentIntel:
    """基于独立侦察到的对手祝福与牌库数据，推断对手流派、威胁期与针对性克制方案。"""
    owned_ids = set(scout.blessing_ids)
    total_cards = scout.deck_total or sum(scout.suit_counts.values()) or len(scout.deck_cards)

    # Analyze opponent deck stats if available
    dom_suit: Optional[str] = None
    dom_suit_ratio = 0.0
    if scout.suit_counts and total_cards > 0:
        top_s, top_n = max(scout.suit_counts.items(), key=lambda kv: kv[1])
        dom_suit = _normalize_suit_name(top_s) or top_s
        dom_suit_ratio = top_n / float(total_cards)

    portrait_cnt = sum(1 for c in scout.deck_cards if c.is_portrait)
    big_cnt = sum(1 for c in scout.deck_cards if c.rank in ("8", "9", "10"))
    seven_cnt = sum(1 for c in scout.deck_cards if c.rank == "7")
    card_sample_n = len(scout.deck_cards)

    # Build concise key facts string
    fact_parts: List[str] = []
    if scout.blessing_names:
        fact_parts.append("祝福:" + "、".join(scout.blessing_names[:4]))
    if scout.point_limit is not None:
        ex_str = f"+{scout.extra_points}" if scout.extra_points else ""
        fact_parts.append(f"上限{scout.point_limit}{ex_str}")
    if total_cards > 0:
        suit_note = f"(主{dom_suit}{dom_suit_ratio*100:.0f}%)" if dom_suit and dom_suit_ratio >= 0.4 else ""
        fact_parts.append(f"牌库{total_cards}张{suit_note}")
    if scout.hp_carrot is not None and scout.hp_max:
        fact_parts.append(f"萝卜{scout.hp_carrot}/{scout.hp_max}")
    key_facts = " ｜ ".join(fact_parts) if fact_parts else "暂无明细"

    # Score archetypes strictly by actual observed evidence (no T0 bias!)
    scored_archs: List[Tuple[float, int, str]] = []

    for arch_id, acfg in db.archetypes.items():
        cores = acfg.get("core_blessings", [])
        flex = acfg.get("flex_blessings", [])
        core_hits = sum(1 for c in cores if c in owned_ids)
        flex_hits = sum(1 for f in flex if f in owned_ids)
        ev = core_hits * 4.5 + flex_hits * 1.8

        # Deck shape evidence
        if total_cards >= 8:
            if arch_id == "flush" and dom_suit_ratio >= 0.48:
                ev += 2.6 * dom_suit_ratio
            elif arch_id == "swarm_deck" and total_cards >= 14:
                ev += 2.2
        if card_sample_n >= 4:
            if arch_id == "portrait" and (portrait_cnt / card_sample_n) >= 0.35:
                ev += 3.0 * (portrait_cnt / card_sample_n)
            elif arch_id == "scavenger_big" and (big_cnt / card_sample_n) >= 0.50:
                ev += 2.0 * (big_cnt / card_sample_n)
            elif arch_id == "all_seven" and seven_cnt >= 3:
                ev += 1.4 * seven_cnt

        if ev > 0.0:
            scored_archs.append((ev, core_hits, arch_id))

    scored_archs.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_score, best_core_hits, best_arch = scored_archs[0] if scored_archs else (0.0, 0, None)
    second_score = scored_archs[1][0] if len(scored_archs) >= 2 else 0.0
    # 跨流派混抓 / 非主流散件判定：前两名得分过近且未达到单流派绝对压倒时，直接标为「不确定」
    is_ambiguous_mix = (
        best_arch is not None
        and second_score >= 2.0
        and (best_score - second_score) < 2.0
        and best_score < 6.5
    )

    extra_notes: List[str] = []
    if "rose_interfere" in owned_ids:
        extra_notes.append("对方带「玫瑰」会往你牌库塞杂牌，纯肖像/全7流务必提防！")
    if "dread_limit" in owned_ids:
        extra_notes.append("对方带「忌惮」会顺带抬高你的上限，如果你玩大牌流反而赚！")
    if "fate_knot" in owned_ids or "revive_buff" in owned_ids:
        extra_notes.append("对方有防爆/复生兜底，别指望他轻易自爆。")

    if best_arch and best_score >= 2.0 and not is_ambiguous_mix:
        acfg = db.archetypes[best_arch]
        confidence = "已锁定" if (best_core_hits >= 1 or best_score >= 4.5) else "疑似"
        weakness = acfg.get("weakness", "稳步拉高自身点数上限，避免失误爆牌。")
        if extra_notes:
            weakness = weakness + " " + " ".join(extra_notes)
        return OpponentIntel(
            player_name=scout.name,
            arch_id=best_arch,
            archetype_label=acfg["label"],
            tier=acfg.get("tier", "T1"),
            confidence=confidence,
            threat_peak=acfg.get("threat_peak", "常规节奏"),
            weakness=weakness,
            key_facts=key_facts,
        )

    # Fallback when opponent hasn't committed to an archetype yet or plays an off-meta mix
    if scout.last_tab != "blessings" and not scout.blessing_names:
        weakness = "当前尚未看到对方祝福，切一下对方「巫术祝福」页签即可秒判流派与弱点。"
    elif is_ambiguous_mix:
        weakness = "对方祝福跨流派混搭（非主流固定套路），直接按其具体祝福针对应对即可。"
    else:
        weakness = "对方祝福尚未成型（前期过渡/泛用件），先按自己最优核心构筑发育即可。"
    if extra_notes:
        weakness = weakness + " " + " ".join(extra_notes)

    return OpponentIntel(
        player_name=scout.name,
        arch_id=None,
        archetype_label="不确定" if (is_ambiguous_mix or scout.blessing_names) else "前期未定型 / 泛用过渡",
        tier="-",
        confidence="待观察",
        threat_peak="尚未成型",
        weakness=weakness,
        key_facts=key_facts,
    )


def build_llm_shop_payload(state: GameState, db: BlessingDB) -> Dict[str, Any]:
    """生成可供大模型异步深度构筑点评的精简结构化 JSON。"""
    plan = evaluate_shop_plan(state, db)
    scouted_summary = []
    for sc in state.scouted_opponents.values():
        intel = diagnose_opponent(sc, db)
        scouted_summary.append(
            {
                "name": intel.player_name,
                "archetype": intel.archetype_label,
                "confidence": intel.confidence,
                "blessings": sc.blessing_names,
                "weakness": intel.weakness,
            }
        )
    return {
        "round": state.round_num,
        "failure_penalty": state.failure_penalty,
        "stage": plan.diagnosis.stage_cn,
        "hp_carrot": f"{state.hp_carrot}/{state.hp_max}",
        "gold": state.gold,
        "shop_refresh_cost": state.shop_refresh_cost,
        "point_limit": state.point_limit,
        "extra_points": state.extra_points,
        "deck_count": (len(state.hand) + len(state.remaining_deck) + len(state.discarded)) or state.deck_count_ocr,
        "blessing_slots": f"{plan.diagnosis.slots_used}/{plan.diagnosis.slots_max}",
        "owned_blessings": [
            {
                "name": db.by_id[bid]["name"] if bid in db.by_id else bid,
                "desc": db.by_id[bid]["description"] if bid in db.by_id else "",
            }
            for bid in state.blessing_ids
        ]
        or [{"name": n, "desc": ""} for n in state.blessing_names],
        "diagnosed_route": {
            "primary": plan.diagnosis.primary_route.label,
            "build_mode": (
                "玩家手动锁定"
                if plan.diagnosis.manual_override
                else ("自动已定型" if plan.diagnosis.is_committed else "尚未定型·看发牌决定")
            ),
            "progress": f"{plan.diagnosis.primary_route.progress_pct}%",
            "missing_cores": plan.diagnosis.primary_route.missing_cores,
            "deck_stats": plan.diagnosis.deck_stats_summary,
        },
        "scouted_opponents": scouted_summary,
        "shop_items": [
            {
                "slot": it.slot_index + 1,
                "title": it.title,
                "desc": it.description,
                "price": it.price,
                "discount_pct": it.discount_pct,
                "local_score": next((r.score for r in plan.recommendations if r.slot_index == it.slot_index), 5.0),
                "local_action": next((r.action for r in plan.recommendations if r.slot_index == it.slot_index), ""),
            }
            for it in state.shop_items
        ],
    }
