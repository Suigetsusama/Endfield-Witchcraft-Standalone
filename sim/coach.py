from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.models import Card, GameState, ShopItem, Suit
from core.shop_advisor import BlessingDB, evaluate_shop_plan
from core.solver import solve_turn
from sim.agents import HeuristicBot
from sim.blessings_engine import CHOOSE_SUIT_ORDER
from sim.config import SimRulesConfig
from sim.ismcts import ActionStats, ISMCTSConfig, TableISMCTSSolver
from sim.rl_agent import ActorCriticNet
from sim.rl_features import encode_action, encode_action_mask, encode_state
from sim.shop_engine import BLESSING_TO_ARCHETYPE, OFFICIAL_ARCHETYPE_POOLS
from sim.state import Action, ActionType, PlayerObservation, PublicOpponentView

_ARCHETYPE_CN_MAP: Dict[str, str] = {
    "high_combat": "大牌高战",
    "flush": "同花流",
    "suit_trigger": "红黑花车",
    "portrait": "肖像流",
    "seven": "全7流",
    "small_hand": "小牌手牌",
    "army_deck": "扩军堆牌",
}

_ARCHETYPE_PACK_HINTS: Dict[str, Tuple[str, ...]] = {
    "portrait": ("肖像牌包", "肖像牌牌包"),
    "high_combat": ("大牌牌包",),
    "small_hand": ("小牌牌包",),
    "seven": ("大牌牌包",),
    "army_deck": ("小牌牌包", "大牌牌包"),
}

_ENCHANT_CN: Dict[str, str] = {
    "gold": "黄金",
    "kingdom": "王国",
    "wild": "多彩",
    "rewind": "回溯",
}

_SUIT_CN_MAP: Dict[int, str] = {
    idx: f"{suit.symbol}{suit.cn_name}" for idx, suit in enumerate(CHOOSE_SUIT_ORDER)
}

_STAGE_LABEL_BY_PENDING: Dict[str, str] = {
    "TABLE_REWIND": "回溯抉择",
    "TABLE_ENLIST": "入伍检查",
    "SHOP_PACK": "开卡包 3选1",
    "SHOP_TARGET": "变化卡·选牌",
    "SHOP_CHANGE_EFFECT": "变化卡·选效果",
    "SHOP_CHOOSE_SUIT": "选主花色",
}


def _fmt_card(card: Card) -> str:
    """格式化单张卡牌为人类可读中文字符串，例如 '♥10[黄金]'。"""
    base = f"{card.suit.symbol}{card.rank}"
    if card.enchantment:
        cn = _ENCHANT_CN.get(card.enchantment, str(card.enchantment))
        return f"{base}[{cn}]"
    return base


def _resolve_target_card(obs: PlayerObservation, deck_idx: int) -> Optional[Card]:
    """安全根据 deck_idx 找到目标牌；优先查 deck_cards，兜底查 pending_choice。"""
    if 0 <= deck_idx < len(obs.deck_cards):
        return obs.deck_cards[deck_idx]
    pc = obs.pending_choice
    if pc is not None:
        raw_indices = pc.meta.get("deck_indices")
        if isinstance(raw_indices, Sequence):
            for pos, idx_val in enumerate(raw_indices):
                try:
                    if int(idx_val) == deck_idx and pos < len(pc.cards):
                        return pc.cards[pos]
                except (TypeError, ValueError):
                    continue
        if 0 <= deck_idx < len(pc.cards):
            return pc.cards[deck_idx]
    return None


def format_action_cn(obs: PlayerObservation, action: Action, db: BlessingDB) -> str:
    """将任意合法 Action 格式化为清晰紧凑的人类可读中文描述。"""
    kind = action.kind
    arg = action.arg

    if kind == ActionType.DRAW:
        return "抽牌"
    if kind == ActionType.STAND:
        return "停牌"
    if kind == ActionType.REWIND_KEEP:
        return "保留回溯牌"
    if kind == ActionType.REWIND_DISCARD:
        return "弃置回溯牌"

    if kind == ActionType.ENLIST_PICK:
        pc = obs.pending_choice
        if pc is not None and arg is not None and 0 <= int(arg) < len(pc.cards):
            return f"选牌 {_fmt_card(pc.cards[int(arg)])}"
        return f"选牌 #{arg if arg is not None else '?'}"

    if kind == ActionType.BUY_SLOT:
        slot = int(arg) if arg is not None else -1
        if 0 <= slot < len(obs.shop_items) and obs.shop_items[slot] is not None:
            item = obs.shop_items[slot]
            assert item is not None
            title = item.title
            if not title and db is not None:
                title = f"商品{slot + 1}"
            price = int(item.price) if item.price is not None else 0
            return f"买[槽{slot + 1}] {title} ¥{price}"
        return f"买[槽{slot + 1}]"

    if kind == ActionType.TOGGLE_LOCK:
        slot = int(arg) if arg is not None else -1
        if 0 <= slot < len(obs.shop_items) and obs.shop_items[slot] is not None:
            item = obs.shop_items[slot]
            assert item is not None
            locked = bool(item.is_locked) or (
                slot < len(obs.shop_locked) and bool(obs.shop_locked[slot])
            )
            verb = "解锁" if locked else "锁定"
            return f"{verb}[槽{slot + 1}] {item.title}"
        return f"锁定/解锁[槽{slot + 1}]"

    if kind == ActionType.REFRESH:
        return f"刷新商店 ¥{int(obs.shop_refresh_cost)}"
    if kind == ActionType.FINISH_SHOP:
        return "结束购买"

    if kind == ActionType.PACK_PICK:
        pc = obs.pending_choice
        if pc is not None and arg is not None and 0 <= int(arg) < len(pc.cards):
            return f"收入 {_fmt_card(pc.cards[int(arg)])}"
        return f"收入 #{arg if arg is not None else '?'}"
    if kind == ActionType.PACK_SKIP:
        return "跳过卡包"

    if kind == ActionType.SELECT_CARD:
        deck_idx = int(arg) if arg is not None else -1
        card = _resolve_target_card(obs, deck_idx)
        if card is not None:
            return f"选目标牌 {_fmt_card(card)}"
        return f"选目标牌 #{deck_idx + 1 if deck_idx >= 0 else '?'}"
    if kind == ActionType.SELECT_CARD_SKIP:
        return "放弃变化"

    if kind == ActionType.CHANGE_EFFECT_PICK:
        pc = obs.pending_choice
        eff_idx = int(arg) if arg is not None else -1
        if pc is not None:
            effects = pc.meta.get("effects", ())
            if isinstance(effects, Sequence) and 0 <= eff_idx < len(effects):
                eff = effects[eff_idx]
                if isinstance(eff, (list, tuple)) and len(eff) >= 3:
                    eff_label = str(eff[2])
                else:
                    eff_label = str(eff)
                return f"应用效果：{eff_label}"
        return f"应用效果：#{eff_idx + 1 if eff_idx >= 0 else '?'}"
    if kind == ActionType.CHANGE_EFFECT_SKIP:
        return "放弃变化"

    if kind == ActionType.CHOOSE_SUIT:
        sidx = int(arg) if arg is not None else -1
        suit_cn = _SUIT_CN_MAP.get(sidx)
        if suit_cn is not None:
            return f"选花色：{suit_cn}"
        return f"选花色：#{sidx}"

    return f"{kind.value}" if arg is None else f"{kind.value}({arg})"


def _stage_label_for_obs(obs: PlayerObservation) -> str:
    pc = obs.pending_choice
    if pc is not None and pc.kind in _STAGE_LABEL_BY_PENDING:
        return _STAGE_LABEL_BY_PENDING[pc.kind]
    if obs.phase == "TABLE":
        return "牌桌决断"
    if obs.phase == "SHOP":
        return "巫术商店"
    return str(obs.phase)


def _classify_shop_item_for_coach(
    item: object,
    db: Optional[BlessingDB],
    config: SimRulesConfig,
) -> Tuple[str, str, bool]:
    """将实机商店商品归类为 (kind, blessing_id, occupies_regular_slot)。"""
    title = str(getattr(item, "title", "") or "")
    desc = str(getattr(item, "description", "") or "")
    pack_types = tuple(getattr(config, "pack_types", ()) or ())
    change_types = tuple(getattr(config, "change_card_types", ()) or ())
    if any(k in title for k in ("牌包", "卡包")) or title in pack_types:
        return ("pack", "", False)
    if any(k in title for k in change_types) or "变化" in title:
        return ("change", "", False)
    matched = None
    if db is not None:
        try:
            matched = db.match_name(title) or db.match_by_description(f"{title} {desc}")
        except Exception:
            matched = None
    if isinstance(matched, dict):
        return (
            "blessing",
            str(matched.get("id", "") or ""),
            bool(matched.get("occupies_slot", True)),
        )
    occupies = "不占用" not in f"{title} {desc}"
    return ("unknown", "", occupies)


def _infer_shop_item_price(
    item: object,
    db: Optional[BlessingDB],
    config: SimRulesConfig,
) -> int:
    """实机 OCR 未读出价格时的保守智能默认价（常规 6/3、额外 10/6、牌包 1、变化 2）。"""
    disc = int(getattr(item, "discount_pct", 0) or 0)
    kind, _bid, occupies = _classify_shop_item_for_coach(item, db, config)
    if kind == "pack":
        return int(getattr(config, "pack_price", 1))
    if kind == "change":
        return int(getattr(config, "change_card_price", 2))
    half = disc >= 50
    title = str(getattr(item, "title", "") or "")
    desc = str(getattr(item, "description", "") or "")
    is_extra = (kind == "blessing" and not occupies) or (
        kind == "unknown" and "不占用" in f"{title} {desc}"
    )
    if is_extra:
        if half:
            return int(getattr(config, "extra_blessing_discount_price", 6))
        return int(getattr(config, "extra_blessing_price", 10))
    if half:
        return int(getattr(config, "regular_blessing_half_price", 3))
    return int(getattr(config, "regular_blessing_price", 6))


def _derive_default_seed(obs: PlayerObservation, legal_actions: Sequence[Action]) -> int:
    """基于观测关键字段派生确定性默认种子，确保 UI 重绘时建议稳定不抖动。"""
    key = (
        obs.seat,
        obs.round_num,
        obs.turn_num,
        obs.phase,
        obs.current_score,
        obs.round_limit,
        obs.gold,
        obs.hp_carrot,
        len(obs.hand),
        len(obs.remaining_deck),
        len(obs.deck_cards),
        obs.pending_choice.kind if obs.pending_choice is not None else None,
        len(legal_actions),
    )
    return hash(key) & 0x7FFFFFFF


@dataclass
class CoachActionOption:
    """单个合法动作的教练评估项。"""

    action: Action
    label: str
    prob: float
    value: float
    win_rate: Optional[float] = None
    bust_rate: Optional[float] = None
    visits: int = 0


@dataclass
class CoachAdvice:
    """「巫术乱斗Go」统一全阶段教练建议输出。"""

    engine_label: str
    stage_label: str
    headline: str
    compact_bar_text: str
    state_value: Optional[float] = None
    options: List[CoachActionOption] = field(default_factory=list)
    detail_lines: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    model_name: str = ""
    bust_rate: Optional[float] = None
    summary_text: Optional[str] = None
    alt_archetype_hints: List[str] = field(default_factory=list)

    @property
    def best_label(self) -> str:
        """主推动作的中文标签（无选项时从 headline 安全回退解析）。"""
        if self.options:
            return self.options[0].label
        text = self.headline.strip()
        for prefix in ("★ 推荐：", "★ 主推：", "★ 推荐:", "★ 主推:"):
            if text.startswith(prefix):
                text = text[len(prefix) :].strip()
                break
        for sep in (" (", "（", " ｜ "):
            if sep in text:
                text = text.split(sep, 1)[0].strip()
        return text or self.stage_label

    @property
    def summary(self) -> str:
        """面向玩家的中文「为什么这么打」理由摘要。"""
        if self.summary_text:
            return self.summary_text
        if not self.options:
            return self.headline
        top = self.options[0]
        second = self.options[1] if len(self.options) > 1 else None
        if top.win_rate is not None:
            text = (
                f"综合当前点数/上限与对手最高分，首推「{top.label}」："
                f"胜率 {top.win_rate * 100:.1f}%、爆牌 {(top.bust_rate or 0.0) * 100:.1f}%"
            )
            if second is not None and second.win_rate is not None:
                dw = (top.win_rate - second.win_rate) * 100.0
                db = ((top.bust_rate or 0.0) - (second.bust_rate or 0.0)) * 100.0
                text += (
                    f"；相比次选「{second.label}」胜率差 {dw:+.1f}%、"
                    f"爆牌差 {db:+.1f}%"
                )
            return text + "。"
        if self.state_value is not None:
            others_max = max((o.prob for o in self.options[1:]), default=0.0)
            text = (
                f"RL 偏好「{top.label}」{top.prob * 100:.0f}%"
                f"（其余候选项最高 {others_max * 100:.0f}%）；"
                f"RL 局势估值 {self.state_value:+.2f}"
            )
            if top.prob < 0.01:
                text += "（RL 强烈不建议此低概率项）"
            return text + "。"
        tail = f"；次选「{second.label}」{second.prob * 100:.0f}%" if second else ""
        return (
            f"当前未加载 RL 权重，采用规则启发式：优先「{top.label}」"
            f"（偏好度 {top.prob * 100:.0f}%）{tail}。"
        )


class WitchcraftGoCoach:
    """纯内存、零 GUI/OCR 的「巫术乱斗Go」统一全阶段顾问服务。"""

    def __init__(
        self,
        db: BlessingDB,
        config: SimRulesConfig,
        net: Optional[ActorCriticNet] = None,
        model_name: str = "",
        ismcts_sims: int = 40,
    ) -> None:
        self.db = db
        self.config = config
        self.net = net
        self.model_name = str(model_name or "")
        self.ismcts_sims = max(1, int(ismcts_sims))

    def set_model(
        self,
        net: Optional[ActorCriticNet],
        model_name: str = "",
    ) -> None:
        """热更新 RL 权重模型。"""
        self.net = net
        self.model_name = str(model_name or "")

    # ------------------------------------------------------------------
    # 实机 GameState 直连桥接（零 GUI / 零 OCR / 零 Torch）
    # ------------------------------------------------------------------
    def _format_shop_action_label(
        self,
        obs: PlayerObservation,
        action: Action,
    ) -> str:
        if action.kind == ActionType.BUY_SLOT:
            slot = int(action.arg) if action.arg is not None else -1
            if 0 <= slot < len(obs.shop_items) and obs.shop_items[slot] is not None:
                item = obs.shop_items[slot]
                assert item is not None
                price = int(item.price) if item.price is not None else 0
                title = item.title or f"商品{slot + 1}"
                return f"买槽{slot + 1}【{title}】¥{price}"
            return f"买槽{slot + 1}"
        if action.kind == ActionType.TOGGLE_LOCK:
            slot = int(action.arg) if action.arg is not None else -1
            if 0 <= slot < len(obs.shop_items) and obs.shop_items[slot] is not None:
                item = obs.shop_items[slot]
                assert item is not None
                verb = "解锁" if item.is_locked else "锁定"
                return f"{verb}槽{slot + 1}【{item.title}】"
            return f"锁定/解锁槽{slot + 1}"
        if action.kind == ActionType.REFRESH:
            return f"刷新商店 ¥{int(obs.shop_refresh_cost)}"
        if action.kind == ActionType.FINISH_SHOP:
            return "结束购买"
        return format_action_cn(obs, action, self.db)

    def _build_sim_opponents(self, state: GameState) -> List[PublicOpponentView]:
        """将实机侦察到的对手情报转为公开对手视图，供 RL 状态编码使用。"""
        opponents: List[PublicOpponentView] = []
        scouted = getattr(state, "scouted_opponents", None) or {}
        for idx, (key, sc) in enumerate(sorted(scouted.items(), key=lambda kv: str(kv[0]))):
            deck_cards = list(getattr(sc, "deck_cards", None) or [])
            deck_total = int(getattr(sc, "deck_total", 0) or 0)
            if deck_total <= 0:
                deck_total = len(deck_cards)
            try:
                suit_counts = dict(getattr(sc, "suit_counts", None) or {})
            except Exception:
                suit_counts = {}
            hp_carrot = getattr(sc, "hp_carrot", None)
            hp_max = getattr(sc, "hp_max", None)
            gold = getattr(sc, "gold", None)
            point_limit = getattr(sc, "point_limit", None)
            extra_points = getattr(sc, "extra_points", None)
            opponents.append(
                PublicOpponentView(
                    seat=idx + 1,
                    name=str(getattr(sc, "name", "") or key),
                    alive=True,
                    hp_carrot=int(hp_carrot) if hp_carrot is not None else 10,
                    hp_max=int(hp_max) if hp_max is not None else 10,
                    gold=int(gold) if gold is not None else 0,
                    point_limit=int(point_limit) if point_limit is not None else 21,
                    extra_points=int(extra_points) if extra_points is not None else 0,
                    visible_score=None,
                    decision_done=False,
                    is_busted=False,
                    blessing_ids=list(getattr(sc, "blessing_ids", None) or []),
                    deck_total=deck_total,
                    suit_counts=suit_counts,
                    hand_count=0,
                    deck_known=bool(deck_total > 0),
                    top_enchant_known=False,
                    hand=[],
                    remaining_deck=deck_cards,
                    discarded=[],
                    next_card_enchantment=None,
                    blessing_params={},
                    round_score_bonus=0,
                )
            )
        if not opponents:
            raw_opps = getattr(state, "opponents", None) or {}
            for idx, (label, op) in enumerate(sorted(raw_opps.items(), key=lambda kv: str(kv[0]))):
                vis = getattr(op, "visible_score", None)
                opponents.append(
                    PublicOpponentView(
                        seat=idx + 1,
                        name=str(getattr(op, "name", "") or label),
                        alive=True,
                        hp_carrot=int(getattr(state, "hp_max", 10) or 10),
                        hp_max=int(getattr(state, "hp_max", 10) or 10),
                        gold=0,
                        point_limit=int(getattr(op, "point_limit", 21) or 21),
                        extra_points=int(getattr(op, "extra_points", 0) or 0),
                        visible_score=int(vis) if vis is not None else None,
                        decision_done=bool(getattr(op, "decision_done", False)),
                        is_busted=bool(getattr(op, "is_busted", False)),
                        blessing_ids=[],
                        deck_total=0,
                        suit_counts={},
                        hand_count=0,
                        deck_known=False,
                        top_enchant_known=False,
                        hand=[],
                        remaining_deck=[],
                        discarded=[],
                        next_card_enchantment=None,
                        blessing_params={},
                        round_score_bonus=0,
                    )
                )
        return opponents

    def _build_shop_observation(
        self,
        state: GameState,
    ) -> Tuple[PlayerObservation, List[Action], List[ShopItem]]:
        """把实机 GameState 转为标准 PlayerObservation + 商店合法动作列表。"""
        raw_shop = list(getattr(state, "shop_items", None) or [])
        has_outer_slot = any(
            int(getattr(it, "slot_index", 0) or 0) >= 3 for it in raw_shop
        )
        slot_count = 5 if (has_outer_slot or len(raw_shop) > 3) else 3

        obs_shop: List[Optional[ShopItem]] = [None] * slot_count
        obs_locked: List[bool] = [False] * slot_count
        inferred_items: List[ShopItem] = []
        for enum_idx, raw_item in enumerate(raw_shop):
            try:
                sidx = int(getattr(raw_item, "slot_index", enum_idx))
            except Exception:
                sidx = enum_idx
            if sidx < 0 or sidx >= slot_count:
                continue
            raw_price = getattr(raw_item, "price", None)
            if raw_price is None:
                price: Optional[int] = _infer_shop_item_price(
                    raw_item, self.db, self.config
                )
            else:
                try:
                    price = int(raw_price)
                except Exception:
                    price = _infer_shop_item_price(raw_item, self.db, self.config)
            copied = ShopItem(
                slot_index=sidx,
                title=str(getattr(raw_item, "title", "") or ""),
                description=str(getattr(raw_item, "description", "") or ""),
                price=price,
                discount_pct=int(getattr(raw_item, "discount_pct", 0) or 0),
                is_locked=bool(getattr(raw_item, "is_locked", False)),
            )
            obs_shop[sidx] = copied
            obs_locked[sidx] = bool(copied.is_locked)
            inferred_items.append(copied)

        round_num = int(getattr(state, "round_num", 1) or 1)
        turn_num = int(getattr(state, "turn_num", 1) or 1)
        failure_pen = int(getattr(state, "failure_penalty", 1) or 1)
        hp_carrot = int(getattr(state, "hp_carrot", 10) or 0)
        hp_max = int(getattr(state, "hp_max", 10) or 10)
        gold = int(getattr(state, "gold", 0) or 0)
        point_limit = int(getattr(state, "point_limit", 21) or 21)
        extra_points = int(getattr(state, "extra_points", 0) or 0)
        remaining_deck = list(getattr(state, "remaining_deck", None) or [])
        hand = list(getattr(state, "hand", None) or [])
        discarded = list(getattr(state, "discarded", None) or [])
        deck_cards = remaining_deck if remaining_deck else list(hand)

        # 真实推断本轮是否已用掉「常规祝福首买半价」与刷新次数，并推断选色祝福的主花色
        reg_prices: List[Tuple[int, int]] = []
        for it in inferred_items:
            k_it, _b_it, occ_it = _classify_shop_item_for_coach(it, self.db, self.config)
            if k_it == "blessing" and occ_it and it.price is not None:
                reg_prices.append((int(it.price), int(it.discount_pct or 0)))
        has_half_reg = any((p <= 3 or d >= 50) for p, d in reg_prices)
        has_full_reg = any((p >= 5 and d < 50) for p, d in reg_prices)
        bought_reg_this_round = bool(has_full_reg and not has_half_reg)

        ref_cost_val = (
            int(state.shop_refresh_cost)
            if getattr(state, "shop_refresh_cost", None) is not None
            else 0
        )
        ref_cnt_est = min(3, max(0, ref_cost_val))

        blessing_ids_list = list(getattr(state, "blessing_ids", None) or [])
        inferred_params: Dict[str, Any] = {}
        suit_bind_ids = {"morph_suit", "converge_suit", "grow_strong"}
        if deck_cards and any(bid in suit_bind_ids for bid in blessing_ids_list):
            suit_counts_tmp: Dict[str, int] = {}
            for c in deck_cards:
                sv = getattr(getattr(c, "suit", None), "value", None)
                if sv in ("spades", "hearts", "diamonds", "clubs"):
                    suit_counts_tmp[sv] = suit_counts_tmp.get(sv, 0) + 1
            if suit_counts_tmp:
                dom_s = max(suit_counts_tmp.items(), key=lambda kv: kv[1])[0]
                for bid in blessing_ids_list:
                    if bid in suit_bind_ids:
                        inferred_params[bid] = dom_s

        obs = PlayerObservation(
            seat=0,
            name="实机玩家",
            round_num=round_num,
            turn_num=turn_num,
            phase="SHOP",
            failure_penalty=failure_pen,
            alive=True,
            hp_carrot=hp_carrot,
            hp_max=hp_max,
            gold=gold,
            base_point_limit=point_limit,
            perm_extra_points=extra_points,
            round_limit=point_limit,
            round_extra_points=extra_points,
            current_score=0,
            is_busted=False,
            decision_done=False,
            hand=[],
            deck_cards=list(deck_cards),
            remaining_deck=list(deck_cards),
            discarded=discarded,
            next_card_enchantment=None,
            blessing_ids=blessing_ids_list,
            blessing_params=inferred_params,
            shop_items=obs_shop,
            shop_locked=obs_locked,
            shop_refresh_count=ref_cnt_est,
            shop_refresh_cost=ref_cost_val,
            shop_done=False,
            bought_regular_blessing_this_round=bought_reg_this_round,
            pending_choice=None,
            opponents=self._build_sim_opponents(state),
            obs_mode="public",
            oracle_state=None,
            round_score_bonus=0,
            shop_time_remaining=90.0,
        )

        # 统计已占常规祝福槽（4/4 满槽后禁止再买占槽祝福）
        reg_used = 0
        owned_ids = set(obs.blessing_ids)
        for bid in obs.blessing_ids:
            info = self.db.by_id.get(bid) if self.db is not None else None
            if info is None or info.get("occupies_slot", True):
                reg_used += 1
        bc_ocr = getattr(state, "blessing_count_ocr", None)
        if bc_ocr is not None:
            try:
                slots_max = int(getattr(state, "blessing_count_max", 4) or 4)
                reg_used = max(reg_used, min(slots_max, int(bc_ocr)))
            except Exception:
                pass
        slots_max = int(getattr(state, "blessing_count_max", 4) or 4)
        if slots_max <= 0:
            slots_max = 4

        legal_actions: List[Action] = []
        for idx, item in enumerate(obs_shop):
            if item is None:
                continue
            kind, bid, occupies_slot = _classify_shop_item_for_coach(
                item, self.db, self.config
            )
            already_owned = bool(bid and bid in owned_ids)
            slot_full_block = bool(occupies_slot and reg_used >= slots_max)
            price = int(item.price) if item.price is not None else 0
            if gold >= price and not already_owned and not slot_full_block:
                legal_actions.append(Action(ActionType.BUY_SLOT, idx))
            legal_actions.append(Action(ActionType.TOGGLE_LOCK, idx))
        if gold >= int(obs.shop_refresh_cost):
            legal_actions.append(Action(ActionType.REFRESH))
        legal_actions.append(Action(ActionType.FINISH_SHOP))
        return obs, legal_actions, inferred_items

    def _advise_shop_from_game_state(
        self,
        state: GameState,
        t0: float,
    ) -> CoachAdvice:
        obs, legal_actions, inferred_items = self._build_shop_observation(state)
        model_name = (
            self.model_name.strip()
            if self.model_name.strip()
            else (
                f"{self.net.scope}_{self.net.step_count}"
                if self.net is not None
                else "规则启发"
            )
        )
        short_name = Path(model_name).stem if model_name else "规则启发"
        engine_label = (
            f"巫术乱斗Go (RL·{short_name})"
            if self.net is not None
            else "巫术乱斗Go (规则启发)"
        )
        stage_label = "巫术商店"

        if self.net is not None:
            s_vec = encode_state(obs, self.db)
            a_vecs = encode_action_mask(obs, legal_actions, self.db)
            probs, _log_probs, logits, val = self.net.forward(s_vec, a_vecs)
            state_value = float(val)
            options: List[CoachActionOption] = []
            for idx, act in enumerate(legal_actions):
                options.append(
                    CoachActionOption(
                        action=act,
                        label=self._format_shop_action_label(obs, act),
                        prob=float(probs[idx]),
                        value=float(logits[idx]),
                        win_rate=None,
                        bust_rate=None,
                        visits=0,
                    )
                )
            options.sort(key=lambda o: (o.prob, o.value), reverse=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            top = options[0]
            second = options[1] if len(options) > 1 else None
            headline = f"★ 推荐：{top.label} ({top.prob * 100:.0f}%)"
            top3_parts = [
                f"{i}. {opt.label} ({opt.prob * 100:.0f}%)"
                for i, opt in enumerate(options[:3], start=1)
            ]
            compact_bar_text = (
                f"{headline}  [局势 V={state_value:+.2f}]\n"
                f"Top-3：{'  |  '.join(top3_parts)}"
            )
            summary_text = (
                f"RL 模型「{model_name}」评估局势估值 {state_value:+.2f}，"
                f"首推「{top.label}」概率 {top.prob * 100:.1f}%"
            )
            if second is not None:
                summary_text += (
                    f"；次选「{second.label}」{second.prob * 100:.1f}%"
                )
            summary_text += "。"
            alt_hints = self._build_alt_archetype_hints(obs, options)
            if alt_hints:
                summary_text += " ｜ " + "；".join(alt_hints[:2])
            detail_lines = [
                f"[{engine_label}] 阶段：{stage_label} · 模型：{model_name} · "
                f"Critic 局势评分 V(s)={state_value:+.2f} · 耗时 {elapsed_ms:.2f}ms",
                f"  槽位识别：{'5槽' if len(obs.shop_items) == 5 else '3槽'} · 合法动作 {len(options)} 项",
            ]
            for i, opt in enumerate(options[:6], start=1):
                detail_lines.append(
                    f"  {i}. {opt.label} — 推荐 {opt.prob * 100:.1f}% (logit {opt.value:+.2f})"
                )
            if len(options) > 6:
                detail_lines.append(f"  … 其余 {len(options) - 6} 项合法动作已折叠")
            if alt_hints:
                detail_lines.append("  其他流派参考（不影响 AI 主推强度）：")
                for h in alt_hints:
                    detail_lines.append(f"    · {h}")
            return CoachAdvice(
                engine_label=engine_label,
                stage_label=stage_label,
                headline=headline,
                compact_bar_text=compact_bar_text,
                state_value=state_value,
                options=options,
                detail_lines=detail_lines,
                elapsed_ms=elapsed_ms,
                model_name=model_name,
                summary_text=summary_text,
                alt_archetype_hints=alt_hints,
            )

        # 无 RL 权重：优雅回退 evaluate_shop_plan 规则启发
        plan_state = copy.copy(state)
        plan_state.shop_items = inferred_items
        plan = evaluate_shop_plan(plan_state, self.db)
        rec_by_slot: Dict[int, object] = {}
        for rec in plan.recommendations:
            try:
                rec_by_slot[int(rec.slot_index)] = rec
            except Exception:
                continue

        action_scores: List[Tuple[Action, str, float, float, str]] = []
        any_high_value_buy = False
        for act in legal_actions:
            score = 0.0
            reason = ""
            if act.kind == ActionType.BUY_SLOT:
                sidx = int(act.arg) if act.arg is not None else -1
                rec = rec_by_slot.get(sidx)
                if rec is not None:
                    score = float(getattr(rec, "score", 0.0))
                    reason = f"{getattr(rec, 'action', '')}：{getattr(rec, 'reason', '')}"
                    if getattr(rec, "action", "") in ("必买", "强烈推荐", "推荐"):
                        any_high_value_buy = True
                else:
                    score = 3.0
            elif act.kind == ActionType.TOGGLE_LOCK:
                sidx = int(act.arg) if act.arg is not None else -1
                rec = rec_by_slot.get(sidx)
                if rec is not None and getattr(rec, "action", "") in (
                    "买不起先锁定",
                    "已锁定(攒钱买)",
                ):
                    score = float(getattr(rec, "score", 0.0)) + 1.0
                    reason = f"{getattr(rec, 'action', '')}：{getattr(rec, 'reason', '')}"
                else:
                    score = 1.0
            elif act.kind == ActionType.REFRESH:
                score = 2.0 if any_high_value_buy else 5.5
                reason = plan.refresh_advice
            elif act.kind == ActionType.FINISH_SHOP:
                score = 1.0 if any_high_value_buy else 4.5
                reason = "结束本轮商店购买，保留金块进入下一轮。"
            action_scores.append((act, self._format_shop_action_label(obs, act), score, 0.0, reason))

        # 强化 evaluate_shop_plan 首推行（若有对应合法动作）
        if plan.recommendations:
            top_rec = plan.recommendations[0]
            top_slot = int(getattr(top_rec, "slot_index", -1))
            top_action = str(getattr(top_rec, "action", ""))
            for idx, (act, _lbl, score, logit, reason) in enumerate(action_scores):
                if top_action in ("必买", "强烈推荐", "推荐", "可考虑"):
                    if act.kind == ActionType.BUY_SLOT and int(act.arg) == top_slot:
                        action_scores[idx] = (act, _lbl, 9.0 + float(getattr(top_rec, "score", 0.0)) * 0.1, logit, reason)
                elif top_action in ("买不起先锁定", "已锁定(攒钱买)"):
                    if act.kind == ActionType.TOGGLE_LOCK and int(act.arg) == top_slot:
                        action_scores[idx] = (act, _lbl, 9.0 + float(getattr(top_rec, "score", 0.0)) * 0.1, logit, reason)

        total_score = sum(max(0.0, item[2]) for item in action_scores)
        options = []
        for act, lbl, score, logit, reason in action_scores:
            prob = (max(0.0, score) / total_score) if total_score > 0 else (1.0 / max(1, len(action_scores)))
            options.append(
                CoachActionOption(
                    action=act,
                    label=lbl,
                    prob=float(prob),
                    value=float(score),
                    win_rate=None,
                    bust_rate=None,
                    visits=0,
                )
            )
        options.sort(key=lambda o: (o.prob, o.value), reverse=True)
        # 记住每项理由，供摘要与明细展示
        reason_by_action = {
            (act.kind, act.arg): reason for act, _lbl, _score, _logit, reason in action_scores
        }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        top = options[0]
        top_reason = reason_by_action.get((top.action.kind, top.action.arg), plan.headline)
        headline = f"★ 推荐：{top.label} ({top.prob * 100:.0f}% · 规则启发)"
        top3_parts = [
            f"{i}. {opt.label} ({opt.prob * 100:.0f}%)"
            for i, opt in enumerate(options[:3], start=1)
        ]
        compact_bar_text = (
            f"{headline}\nTop-3：{'  |  '.join(top3_parts)}"
        )
        summary_text = f"规则启发：{plan.headline}；首推「{top.label}」。{top_reason}"
        detail_lines = [
            f"[{engine_label}] 阶段：{stage_label} · 未加载 RL 权重，已回退规则建议 · 耗时 {elapsed_ms:.2f}ms",
            f"  方案：{plan.headline}",
            f"  刷新/留钱：{plan.refresh_advice}",
            f"  阶段铁律：{plan.diagnosis.stage_advice}",
        ]
        for i, opt in enumerate(options[:6], start=1):
            detail_lines.append(
                f"  {i}. {opt.label} — 规则偏好 {opt.prob * 100:.1f}%"
            )
        if len(options) > 6:
            detail_lines.append(f"  … 其余 {len(options) - 6} 项合法动作已折叠")
        return CoachAdvice(
            engine_label=engine_label,
            stage_label=stage_label,
            headline=headline,
            compact_bar_text=compact_bar_text,
            state_value=None,
            options=options,
            detail_lines=detail_lines,
            elapsed_ms=elapsed_ms,
            model_name="规则启发",
            summary_text=summary_text,
        )

    def _advise_table_from_game_state(
        self,
        state: GameState,
        t0: float,
        solve_result: Optional[Any] = None,
    ) -> CoachAdvice:
        res = solve_result if solve_result is not None else solve_turn(state)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec_is_draw = res.recommendation in ("DRAW", "RISK_DRAW")
        draw_opt = CoachActionOption(
            action=Action(ActionType.DRAW),
            label="抽牌",
            prob=1.0 if rec_is_draw else 0.0,
            value=float(res.draw_expected_score),
            win_rate=None,
            bust_rate=float(res.immediate_bust_prob),
            visits=0,
        )
        stand_opt = CoachActionOption(
            action=Action(ActionType.STAND),
            label="停牌",
            prob=0.0 if rec_is_draw else 1.0,
            value=float(res.stand_final_score),
            win_rate=None,
            bust_rate=0.0,
            visits=0,
        )
        options = [draw_opt, stand_opt] if rec_is_draw else [stand_opt, draw_opt]
        bust_pct = float(res.immediate_bust_prob) * 100.0
        opp_txt = (
            str(res.max_opponent_visible)
            if res.max_opponent_visible is not None
            else "尚未侦察"
        )
        headline = (
            f"★ 推荐：{res.recommendation_cn}"
            f"（停牌 {res.stand_final_score} vs 抽牌期望 {res.draw_expected_score:.1f}"
            f" · 爆牌率 {bust_pct:.0f}%）"
        )
        compact_bar_text = (
            f"抽牌期望 {res.draw_expected_score:.1f} / 爆牌 {bust_pct:.0f}% ｜ "
            f"停牌 {res.stand_final_score} ｜ 对手最高 {opp_txt}"
        )
        summary_text = (
            f"Expectimax 精确算牌：{res.recommendation_cn}。"
            f"停牌锁定 {res.stand_final_score} 点，抽牌期望 {res.draw_expected_score:.2f} 点"
            f"（立即爆牌率 {bust_pct:.1f}%）；{res.reason}"
        )
        detail_lines = [
            f"[巫术乱斗Go (Expectimax 精确算牌)] 阶段：牌桌决断 · 耗时 {elapsed_ms:.2f}ms",
            f"  DRAW 抽牌 — 期望点数 {res.draw_expected_score:.2f} · 爆牌率 {bust_pct:.1f}%",
            f"  STAND 停牌 — 锁定 {res.stand_final_score} 点"
            + (
                f"（结算额外点数 +{int(getattr(state, 'extra_points', 0) or 0)}）"
                if int(getattr(state, "extra_points", 0) or 0) > 0
                else ""
            ),
            f"  对手明面最高：{opp_txt}",
        ]
        if res.active_blessing_hooks:
            detail_lines.append(
                f"  生效祝福/咒符：{'、'.join(res.active_blessing_hooks)}"
            )
        detail_lines.append(f"  理由：{res.reason}")
        return CoachAdvice(
            engine_label="巫术乱斗Go (Expectimax 精确算牌)",
            stage_label="牌桌决断",
            headline=headline,
            compact_bar_text=compact_bar_text,
            state_value=None,
            options=options,
            detail_lines=detail_lines,
            elapsed_ms=elapsed_ms,
            model_name="Expectimax",
            bust_rate=float(res.immediate_bust_prob),
            summary_text=summary_text,
        )

    def advise_from_game_state(
        self,
        state: GameState,
        phase: str = "shop",
        solve_result: Optional[Any] = None,
    ) -> Optional[CoachAdvice]:
        """实机 GameState 直连入口：shop 走 RL/规则商店大脑，table 走 Expectimax 精确算牌。"""
        t0 = time.perf_counter()
        phase_norm = str(phase or "shop").strip().lower()
        try:
            if phase_norm == "shop":
                return self._advise_shop_from_game_state(state, t0)
            if phase_norm == "table":
                return self._advise_table_from_game_state(state, t0, solve_result=solve_result)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CoachAdvice(
                engine_label="巫术乱斗Go (安全降级)",
                stage_label="商店" if phase_norm == "shop" else "牌桌",
                headline=f"⏳ 巫术乱斗Go 暂不可用：{exc}",
                compact_bar_text=f"巫术乱斗Go 暂不可用：{exc}",
                state_value=None,
                options=[],
                detail_lines=[f"[巫术乱斗Go] 异常降级：{exc}"],
                elapsed_ms=elapsed_ms,
                model_name="降级",
                summary_text=f"巫术乱斗Go 处理实机状态时发生异常，已安全降级：{exc}",
            )
        return None

    def _engine_label(self) -> str:
        if self.net is not None:
            raw_name = self.model_name.strip()
            short_name = Path(raw_name).stem if raw_name else f"{self.net.scope}_{self.net.step_count}"
            return f"巫术乱斗Go (RL·{short_name} + ISMCTS)"
        return "巫术乱斗Go (ISMCTS)"

    def advise(
        self,
        obs: PlayerObservation,
        legal_actions: List[Action],
        rng: Optional[random.Random] = None,
    ) -> CoachAdvice:
        t0 = time.perf_counter()
        engine_label = self._engine_label()
        stage_label = _stage_label_for_obs(obs)

        if not legal_actions:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            headline = f"⏳ {stage_label}：当前无可操作动作，等待回合推进"
            return CoachAdvice(
                engine_label=engine_label,
                stage_label=stage_label,
                headline=headline,
                compact_bar_text=headline,
                state_value=None,
                options=[],
                detail_lines=[f"[{engine_label}] 阶段：{stage_label}", "当前无合法操作，等待对手或阶段结算。"],
                elapsed_ms=elapsed_ms,
            )

        use_rng = rng if rng is not None else random.Random(_derive_default_seed(obs, legal_actions))

        if obs.phase == "TABLE":
            return self._advise_table(obs, list(legal_actions), use_rng, engine_label, stage_label, t0)

        if obs.phase == "SHOP":
            return self._advise_shop(obs, list(legal_actions), use_rng, engine_label, stage_label, t0)

        # Fallback for any unexpected phase
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        first = legal_actions[0]
        lbl = format_action_cn(obs, first, self.db)
        opt = CoachActionOption(action=first, label=lbl, prob=1.0, value=0.0)
        headline = f"★ 推荐：{lbl}"
        return CoachAdvice(
            engine_label=engine_label,
            stage_label=stage_label,
            headline=headline,
            compact_bar_text=headline,
            state_value=None,
            options=[opt],
            detail_lines=[f"[{engine_label}] 阶段：{stage_label}", f"  1. {lbl} (100%)"],
            elapsed_ms=elapsed_ms,
        )

    def _advise_table(
        self,
        obs: PlayerObservation,
        legal_actions: List[Action],
        rng: random.Random,
        engine_label: str,
        stage_label: str,
        t0: float,
    ) -> CoachAdvice:
        state_value: Optional[float] = None
        rl_probs_map: Dict[Action, float] = {}

        if self.net is not None and self.net.scope == "full":
            s_vec = encode_state(obs, self.db)
            a_vecs = np.stack([encode_action(obs, act, self.db) for act in legal_actions], axis=0)
            probs, _logp, _logits, val = self.net.policy_and_value(s_vec, a_vecs)
            state_value = float(val)
            for idx, act in enumerate(legal_actions):
                rl_probs_map[act] = float(probs[idx])

        v_fn = (
            (lambda o: float(self.net.value(encode_state(o, self.db))))
            if (self.net is not None and self.net.scope == "full")
            else None
        )
        solver = TableISMCTSSolver(
            self.db,
            self.config,
            ISMCTSConfig(num_simulations=self.ismcts_sims),
            value_fn=v_fn,
        )

        if len(legal_actions) == 1:
            only = legal_actions[0]
            lbl = format_action_cn(obs, only, self.db)
            opt = CoachActionOption(
                action=only,
                label=lbl,
                prob=1.0,
                value=state_value if state_value is not None else 0.0,
                win_rate=None,
                bust_rate=None,
                visits=1,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            headline = f"★ 推荐：{lbl} (唯一合法动作)"
            compact = f"{headline}\n{stage_label} · 无其他备选"
            details = [
                f"[{engine_label}] 阶段：{stage_label} · 耗时 {elapsed_ms:.1f}ms",
                f"  1. {lbl} — 100% (唯一合法动作)",
            ]
            return CoachAdvice(
                engine_label=engine_label,
                stage_label=stage_label,
                headline=headline,
                compact_bar_text=compact,
                state_value=state_value,
                options=[opt],
                detail_lines=details,
                elapsed_ms=elapsed_ms,
            )

        res = solver.search(obs, legal_actions, rng)
        stats_list: List[ActionStats] = [
            res.action_stats[act] for act in legal_actions if act in res.action_stats
        ]
        total_visits = sum(st.visits for st in stats_list)

        options: List[CoachActionOption] = []
        for st in stats_list:
            visit_prob = (st.visits / total_visits) if total_visits > 0 else (1.0 / len(stats_list))
            if rl_probs_map:
                blended_prob = 0.7 * visit_prob + 0.3 * rl_probs_map.get(st.action, visit_prob)
            else:
                blended_prob = visit_prob
            options.append(
                CoachActionOption(
                    action=st.action,
                    label=format_action_cn(obs, st.action, self.db),
                    prob=float(blended_prob),
                    value=float(st.mean_value),
                    win_rate=float(st.win_rate),
                    bust_rate=float(st.bust_rate),
                    visits=int(st.visits),
                )
            )

        if rl_probs_map:
            prob_sum = sum(o.prob for o in options)
            if prob_sum > 0:
                for o in options:
                    o.prob /= prob_sum

        options.sort(key=lambda o: (o.visits, o.value, o.prob), reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        top = options[0]
        wr_pct = (top.win_rate or 0.0) * 100.0
        br_pct = (top.bust_rate or 0.0) * 100.0
        headline = f"★ 推荐：{top.label} (胜率{wr_pct:.0f}% · 爆牌{br_pct:.0f}%)"

        top3_parts: List[str] = []
        for idx, opt in enumerate(options[:3], start=1):
            ow = (opt.win_rate or 0.0) * 100.0
            ob = (opt.bust_rate or 0.0) * 100.0
            top3_parts.append(f"{idx}. {opt.label} 胜{ow:.0f}%/爆{ob:.0f}% ({opt.prob * 100:.0f}%)")
        compact_bar_text = f"{headline}\n对比：{'  |  '.join(top3_parts)}"

        summary_text, immediate_bust = self._build_table_reason_cn(obs, options)

        header_extra = f" · V(s)={state_value:+.2f}" if state_value is not None else ""
        detail_lines = [
            f"[{engine_label}] 阶段：{stage_label} · ISMCTS {res.simulations_run}次模拟{header_extra} · {elapsed_ms:.1f}ms",
            f"  理由：{summary_text}",
        ]
        for idx, opt in enumerate(options, start=1):
            ow = (opt.win_rate or 0.0) * 100.0
            ob = (opt.bust_rate or 0.0) * 100.0
            rl_note = f" · RL {rl_probs_map[opt.action] * 100:.0f}%" if opt.action in rl_probs_map else ""
            detail_lines.append(
                f"  {idx}. {opt.label} — 占比 {opt.prob * 100:.1f}% (访问 {opt.visits}) | "
                f"胜率 {ow:.1f}% · 爆牌 {ob:.1f}% · 效用 {opt.value:.3f}{rl_note}"
            )

        return CoachAdvice(
            engine_label=engine_label,
            stage_label=stage_label,
            headline=headline,
            compact_bar_text=compact_bar_text,
            state_value=state_value,
            options=options,
            detail_lines=detail_lines,
            elapsed_ms=elapsed_ms,
            bust_rate=immediate_bust,
            summary_text=summary_text,
        )

    def _build_table_reason_cn(
        self,
        obs: PlayerObservation,
        options: List[CoachActionOption],
    ) -> Tuple[str, Optional[float]]:
        """生成牌桌阶段通俗直白的中文「为什么下一步这么打」解释，并返回立即爆牌率。"""
        top = options[0]
        second = options[1] if len(options) > 1 else None
        imm_bust: Optional[float] = None
        soft_aces = 0
        try:
            gs = to_game_state(obs, self.db)
            sr = solve_turn(gs)
            imm_bust = float(sr.immediate_bust_prob)
            soft_aces = int(sr.soft_aces)
        except Exception:
            imm_bust = None
            soft_aces = sum(1 for c in obs.hand if c.is_ace)

        # 公开对手最高分
        opp_scores = [
            int(o.visible_score) + int(o.extra_points)
            for o in obs.opponents
            if o.alive and (not o.is_busted) and o.visible_score is not None
        ]
        max_opp = max(opp_scores) if opp_scores else None
        my_total = int(obs.current_score) + int(obs.round_extra_points)
        rem_room = int(obs.round_limit) - int(obs.current_score)
        pen = int(obs.failure_penalty)
        ench = (obs.next_card_enchantment or "").strip().lower()
        ench_cn_map = {"gold": "黄金", "kingdom": "王国", "wild": "多彩", "rewind": "回溯"}

        parts: List[str] = []
        if top.action.kind in (ActionType.REWIND_KEEP, ActionType.REWIND_DISCARD):
            card_str = format_action_cn(obs, top.action, self.db)
            if top.action.kind == ActionType.REWIND_DISCARD:
                parts.append(
                    f"弃置可避开爆牌/杂牌风险，同时保留已触发的抽牌收益；弃置胜率 {(top.win_rate or 0)*100:.0f}%"
                )
            else:
                parts.append(
                    f"保留该牌直接拉高当前点数且不爆牌，保留胜率 {(top.win_rate or 0)*100:.0f}%"
                )
            if second and second.win_rate is not None and top.win_rate is not None:
                parts.append(f"比「{second.label}」高 {(top.win_rate - second.win_rate)*100:+.0f}% 胜率。")
            return "，".join(parts), imm_bust

        if top.action.kind == ActionType.ENLIST_PICK:
            parts.append(
                f"入伍3选1优先拿「{top.label}」，在防爆的前提下最大化本轮点数与附术收益（胜率 {(top.win_rate or 0)*100:.0f}%）"
            )
            if second and second.win_rate is not None and top.win_rate is not None:
                parts.append(f"领先次选 {(top.win_rate - second.win_rate)*100:+.0f}%。")
            return "，".join(parts), imm_bust

        # 常规抽牌 vs 停牌
        if max_opp is not None:
            gap = my_total - max_opp
            if gap < 0:
                parts.append(f"你当前 {obs.current_score}/{obs.round_limit}（总{my_total}）落后对手最高 {max_opp} 点，停牌大概率扣 {pen} 血")
            elif gap == 0:
                parts.append(f"你当前 {obs.current_score}/{obs.round_limit} 与对手最高 {max_opp} 点打平")
            else:
                parts.append(f"你当前 {obs.current_score}/{obs.round_limit}（总{my_total}）领先对手最高 {max_opp} 点（+{gap}）")
        else:
            parts.append(f"你当前 {obs.current_score}/{obs.round_limit}（距上限还差 {rem_room} 点）")

        # 关键驱动因素
        drivers: List[str] = []
        if soft_aces > 0 and (imm_bust is not None and imm_bust < 0.01):
            drivers.append("手握软A兜底，本抽0%爆牌白嫖点数")
        elif ench == "rewind":
            drivers.append("牌堆顶是回溯背，抽不好可弃掉防爆并白嫖抽牌祝福")
        elif ench in ench_cn_map:
            drivers.append(f"下张是{ench_cn_map[ench]}背，抽牌可吃附术红利")
        elif imm_bust is not None:
            if imm_bust <= 0.15:
                drivers.append(f"下张立即爆牌仅 {imm_bust*100:.0f}%，安全空间充足")
            elif imm_bust >= 0.45:
                drivers.append(f"下张立即爆牌高达 {imm_bust*100:.0f}%，风险陡增")

        if top.action.kind == ActionType.DRAW:
            draw_wr = (top.win_rate or 0.0) * 100.0
            stand_wr = (second.win_rate or 0.0) * 100.0 if (second and second.win_rate is not None) else None
            if drivers:
                parts.append("；".join(drivers))
            if stand_wr is not None:
                parts.append(f"模拟停牌胜率仅 {stand_wr:.0f}%，继续抽牌胜率 {draw_wr:.0f}%（{draw_wr - stand_wr:+.0f}%），建议继续抽")
            else:
                parts.append(f"继续抽牌胜率 {draw_wr:.0f}%，建议抽牌")
        else:
            stand_wr = (top.win_rate or 0.0) * 100.0
            draw_wr = (second.win_rate or 0.0) * 100.0 if (second and second.win_rate is not None) else None
            if drivers:
                parts.append("；".join(drivers))
            if draw_wr is not None:
                parts.append(f"直接停牌胜率 {stand_wr:.0f}%，比再抽({draw_wr:.0f}%)稳 {stand_wr - draw_wr:+.0f}%，见好就收")
            else:
                parts.append(f"直接停牌胜率 {stand_wr:.0f}%，见好就收")

        return "；".join(parts) + "。", imm_bust

    def _build_alt_archetype_hints(
        self,
        obs: PlayerObservation,
        options: List[CoachActionOption],
    ) -> List[str]:
        """在不改动 AI 最优主推 (options[0]) 的前提下，为想玩其他流派或坚持当前流派的玩家提供货架参考。"""
        if not options or obs.pending_choice is not None or not obs.shop_items:
            return []
        reg_used = sum(
            1
            for bid in obs.blessing_ids
            if self.db.by_id.get(bid, {}).get("occupies_slot", True)
        )
        top = options[0]
        top_slot: Optional[int] = (
            int(top.action.arg)
            if top.action.kind in (ActionType.BUY_SLOT, ActionType.TOGGLE_LOCK)
            and top.action.arg is not None
            else None
        )
        # 收集每个合法槽位的最优动作（优先 BUY_SLOT，其次 TOGGLE_LOCK）及其 RL logit/prob
        slot_best_opt: Dict[int, CoachActionOption] = {}
        for opt in options:
            if opt.action.kind not in (ActionType.BUY_SLOT, ActionType.TOGGLE_LOCK):
                continue
            if opt.action.arg is None:
                continue
            si = int(opt.action.arg)
            prev = slot_best_opt.get(si)
            if prev is None:
                slot_best_opt[si] = opt
            elif prev.action.kind == ActionType.TOGGLE_LOCK and opt.action.kind == ActionType.BUY_SLOT:
                slot_best_opt[si] = opt

        # 识别玩家当前已持有的非通用流派
        owned_archs: List[str] = []
        for bid in obs.blessing_ids:
            a = BLESSING_TO_ARCHETYPE.get(bid)
            if a and a not in owned_archs:
                owned_archs.append(a)

        # 识别主推槽位对应的流派（避免重复推荐同一流派）
        top_arch: Optional[str] = None
        if top_slot is not None and 0 <= top_slot < len(obs.shop_items):
            top_it = obs.shop_items[top_slot]
            if top_it is not None:
                kind_t, bid_t, _ = _classify_shop_item_for_coach(top_it, self.db, self.config)
                if kind_t == "blessing" and bid_t:
                    top_arch = BLESSING_TO_ARCHETYPE.get(bid_t)

        # 扫描货架上的流派候选（按 RL logit 排序，保证备选也由 RL 评估质量）
        stay_candidates: List[Tuple[float, str, str]] = []
        branch_candidates: List[Tuple[float, str, str]] = []
        seen_archs: set[str] = set()

        for si, item in enumerate(obs.shop_items):
            if item is None or si == top_slot:
                continue
            opt = slot_best_opt.get(si)
            if opt is None:
                continue
            kind, bid, occupies = _classify_shop_item_for_coach(item, self.db, self.config)
            verb = "买" if opt.action.kind == ActionType.BUY_SLOT else "先锁"
            price_s = f"¥{item.price}" if item.price is not None else ""
            if kind == "blessing" and occupies and bid and reg_used < self.config.regular_blessing_slots:
                arch = BLESSING_TO_ARCHETYPE.get(bid)
                if not arch:
                    continue
                arch_cn = _ARCHETYPE_CN_MAP.get(arch, arch)
                prob_s = f" · RL {opt.prob * 100:.0f}%" if opt.prob >= 0.01 else ""
                if arch in owned_archs and arch != top_arch:
                    stay_candidates.append(
                        (
                            float(opt.value),
                            arch,
                            f"若坚持【{arch_cn}】：{verb}[槽{si + 1}] {item.title}{price_s}{prob_s}",
                        )
                    )
                elif arch != top_arch and not owned_archs:
                    branch_candidates.append(
                        (
                            float(opt.value),
                            arch,
                            f"若走【{arch_cn}】：{verb}[槽{si + 1}] {item.title}{price_s}{prob_s}",
                        )
                    )
                elif arch != top_arch and arch not in owned_archs and reg_used <= 1:
                    branch_candidates.append(
                        (
                            float(opt.value),
                            arch,
                            f"若转【{arch_cn}】：{verb}[槽{si + 1}] {item.title}{price_s}{prob_s}",
                        )
                    )
            elif kind == "pack" and owned_archs:
                for arch in owned_archs:
                    if arch == top_arch:
                        continue
                    pack_kws = _ARCHETYPE_PACK_HINTS.get(arch, ())
                    if any(kw in item.title for kw in pack_kws):
                        arch_cn = _ARCHETYPE_CN_MAP.get(arch, arch)
                        stay_candidates.append(
                            (
                                float(opt.value) - 1.0,
                                arch,
                                f"若坚持【{arch_cn}】：{verb}[槽{si + 1}] {item.title}{price_s}（补流派牌库）",
                            )
                        )
                        break

        hints: List[str] = []
        stay_candidates.sort(key=lambda x: x[0], reverse=True)
        for _val, arch, txt in stay_candidates:
            if arch in seen_archs:
                continue
            seen_archs.add(arch)
            hints.append(txt)
            if len(hints) >= 2:
                return hints

        branch_candidates.sort(key=lambda x: x[0], reverse=True)
        for _val, arch, txt in branch_candidates:
            if arch in seen_archs:
                continue
            seen_archs.add(arch)
            hints.append(txt)
            if len(hints) >= 2:
                break
        return hints

    def _build_shop_reason_cn(
        self,
        obs: PlayerObservation,
        options: List[CoachActionOption],
        state_value: Optional[float],
    ) -> str:
        """生成商店/卡包/变化卡/选色阶段通俗直白的中文推荐理由。"""
        top = options[0]
        second = options[1] if len(options) > 1 else None
        reg_used = sum(
            1 for bid in obs.blessing_ids
            if self.db.by_id.get(bid, {}).get("occupies_slot", True)
        )
        half_note = "（本轮首买半价¥3可用）" if (
            not obs.bought_regular_blessing_this_round and reg_used < self.config.regular_blessing_slots
        ) else ""
        ctx = f"R{obs.round_num} · ¥{obs.gold} · 常规槽 {reg_used}/{self.config.regular_blessing_slots}{half_note}"
        act = top.action
        why = ""
        if act.kind == ActionType.BUY_SLOT:
            slot = int(act.arg) if act.arg is not None else -1
            item = obs.shop_items[slot] if (0 <= slot < len(obs.shop_items)) else None
            title = item.title if item else top.label
            if item and "牌包" in item.title:
                why = f"¥{item.price}低价扩充/提纯牌库，提升后续点数上限与稳定性"
            elif item and "变化" in item.title:
                why = f"用「{title}」定向洗附术/花色或删杂牌，构筑提质收益最高"
            elif item and int(item.discount_pct or 0) >= 40:
                why = f"趁折扣拿下「{title}」性价比极高，当前阵容契合度最佳"
            else:
                why = f"拿下「{title}」能最大化本局中后期上限与吃鸡率"
        elif act.kind == ActionType.TOGGLE_LOCK:
            why = "当前金块不足或等下轮重置半价，先锁定留到下轮低价拿下"
        elif act.kind == ActionType.REFRESH:
            why = f"当前货架提升有限，花 ¥{obs.shop_refresh_cost} 刷新寻找更契合核心件"
        elif act.kind == ActionType.FINISH_SHOP:
            why = "当前货架无高性价比提升，保留金块与槽位进下轮更稳"
        elif act.kind == ActionType.PACK_PICK:
            why = f"选「{top.label}」最契合当前牌库结构与祝福联动"
        elif act.kind == ActionType.PACK_SKIP:
            why = "3张候选牌都会稀释牌库纯度，直接跳过不拿更赚"
        elif act.kind == ActionType.SELECT_CARD:
            why = f"优先改造「{top.label}」对牌库整体增益最大"
        elif act.kind == ActionType.CHANGE_EFFECT_PICK:
            why = f"赋予「{top.label}」综合收益最高，立刻提升下轮爆发/容错"
        elif act.kind == ActionType.CHOOSE_SUIT:
            why = f"绑定「{top.label}」与当前牌库花色分布最匹配"
        else:
            why = f"综合评估「{top.label}」当前收益最高"

        gap_str = ""
        if second is not None:
            gap_str = f"（偏好 {top.prob*100:.0f}% vs 次选「{second.label}」{second.prob*100:.0f}%）"
        val_str = f"，局势估值 {state_value:+.2f}" if state_value is not None else ""
        return f"{ctx}：{why}{gap_str}{val_str}。"

    def _advise_shop(
        self,
        obs: PlayerObservation,
        legal_actions: List[Action],
        rng: random.Random,
        engine_label: str,
        stage_label: str,
        t0: float,
    ) -> CoachAdvice:
        if self.net is not None:
            state_vec = encode_state(obs, self.db)
            action_vecs = np.stack(
                [encode_action(obs, act, self.db) for act in legal_actions],
                axis=0,
            )
            probs, _log_probs, logits, val = self.net.policy_and_value(state_vec, action_vecs)
            state_value = float(val)

            options: List[CoachActionOption] = []
            for idx, act in enumerate(legal_actions):
                options.append(
                    CoachActionOption(
                        action=act,
                        label=format_action_cn(obs, act, self.db),
                        prob=float(probs[idx]),
                        value=float(logits[idx]),
                        win_rate=None,
                        bust_rate=None,
                        visits=0,
                    )
                )
            options.sort(key=lambda o: (o.prob, o.value), reverse=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            top = options[0]
            headline = f"★ 推荐：{top.label} ({top.prob * 100:.0f}%)"
            top3_parts = [
                f"{idx}. {opt.label} ({opt.prob * 100:.0f}%)"
                for idx, opt in enumerate(options[:3], start=1)
            ]
            compact_bar_text = (
                f"{headline}  [局势 V={state_value:+.2f}]\n"
                f"Top-3：{'  |  '.join(top3_parts)}"
            )

            summary_text = self._build_shop_reason_cn(obs, options, state_value)
            alt_hints = self._build_alt_archetype_hints(obs, options)
            if alt_hints:
                summary_text += " ｜ " + "；".join(alt_hints[:2])
            detail_lines = [
                f"[{engine_label}] 阶段：{stage_label} · Critic 局势评分 V(s)={state_value:+.2f} · 耗时 {elapsed_ms:.1f}ms",
                f"  理由：{summary_text}",
            ]
            for idx, opt in enumerate(options[:6], start=1):
                detail_lines.append(
                    f"  {idx}. {opt.label} — 推荐 {opt.prob * 100:.1f}% (logit {opt.value:+.2f})"
                )
            if len(options) > 6:
                detail_lines.append(f"  … 其余 {len(options) - 6} 项合法动作已折叠")
            if alt_hints:
                detail_lines.append("  其他流派参考（不影响 AI 主推强度）：")
                for h in alt_hints:
                    detail_lines.append(f"    · {h}")

            return CoachAdvice(
                engine_label=engine_label,
                stage_label=stage_label,
                headline=headline,
                compact_bar_text=compact_bar_text,
                state_value=state_value,
                options=options,
                detail_lines=detail_lines,
                elapsed_ms=elapsed_ms,
                summary_text=summary_text,
                alt_archetype_hints=alt_hints,
            )

        # No RL weights loaded -> fallback to HeuristicBot
        best_act = HeuristicBot(self.db).select_action(obs, legal_actions, rng)
        options = []
        for act in legal_actions:
            is_best = act == best_act
            options.append(
                CoachActionOption(
                    action=act,
                    label=format_action_cn(obs, act, self.db),
                    prob=1.0 if is_best else 0.0,
                    value=1.0 if is_best else 0.0,
                    win_rate=None,
                    bust_rate=None,
                    visits=0,
                )
            )
        options.sort(key=lambda o: o.prob, reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        top = options[0]
        fallback_note = "未加载 RL 权重，已回退规则建议"
        headline = f"★ 推荐：{top.label} (规则回退)"
        top3_parts = [f"{idx}. {opt.label}" for idx, opt in enumerate(options[:3], start=1)]
        compact_bar_text = (
            f"{headline} · {fallback_note}\n"
            f"备选：{'  |  '.join(top3_parts)}"
        )
        detail_lines = [
            f"[{engine_label}] 阶段：{stage_label} · {fallback_note} · 耗时 {elapsed_ms:.1f}ms",
            f"  1. {top.label} — 主推 (HeuristicBot)",
        ]
        for idx, opt in enumerate(options[1:6], start=2):
            detail_lines.append(f"  {idx}. {opt.label} — 备选")

        return CoachAdvice(
            engine_label=engine_label,
            stage_label=stage_label,
            headline=headline,
            compact_bar_text=compact_bar_text,
            state_value=None,
            options=options,
            detail_lines=detail_lines,
            elapsed_ms=elapsed_ms,
        )
