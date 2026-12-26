from __future__ import annotations

"""四档拟人难度 AI（纯内存、零 GUI/OCR/Torch）：
- 👑 神 (GodBot)：最新最强 RL + 满血 V(s) 引导 ISMCTS (48~64 模拟) + 完整对手公开牌库与牌堆顶皮肤反推
- ⚔️ 大师 (MasterBot)：中等温度 RL 或完整规则构筑 + 轻量 ISMCTS (仅算自己牌库，不读对手牌库)
- 🧑 凡人 (MortalBot)：真实休闲路人手感（混入 v1~v7 历史旧规凶悍速攻池 + 随机选流派/随机跳车/不懂基础数学/不记牌库/常贪抽爆牌）
- 🐱 小能猫 (CatBot)：萌新整活快乐桌（见半价/花哨就手痒乱买、常满槽杂牌、牌桌猫爪手痒乱拍抽牌或莫名停牌）
"""

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.models import Suit
from core.shop_advisor import BlessingDB
from sim.agents import HeuristicBot, RandomBot
from sim.blessings_engine import CHOOSE_SUIT_ORDER
from sim.config import SimRulesConfig
from sim.env import WitchcraftBrawlEnv
from sim.ismcts import ISMCTSBot, ISMCTSConfig, _fast_rollout_action, _mask_casual_obs
from sim.rl_agent import ActorCriticNet, RLBot
from sim.rl_features import encode_state
from sim.shop_engine import BLESSING_TO_ARCHETYPE, OFFICIAL_ARCHETYPE_POOLS
from sim.state import Action, ActionType, PlayerObservation

PERSONA_DIFFICULTY_KEYS: Tuple[str, ...] = ("god", "master", "mortal", "cat")
LEGACY_DIFFICULTY_KEYS: Tuple[str, ...] = ("rl_ismcts", "ismcts", "heuristic", "random")
ALL_SUPPORTED_DIFFICULTY_KEYS: Tuple[str, ...] = PERSONA_DIFFICULTY_KEYS + LEGACY_DIFFICULTY_KEYS

PERSONA_META: Dict[str, Dict[str, str]] = {
    "god": {
        "short": "👑 神",
        "label": "👑 神（满血RL + 48模拟ISMCTS）",
        "desc": "最新最强 RL + 满血 V(s) 引导 ISMCTS + 完整对手公开牌库与顶背反推",
        "color": "#FACC15",
    },
    "master": {
        "short": "⚔️ 大师",
        "label": "⚔️ 大师（中温构筑 + 轻搜仅看己牌）",
        "desc": "中等温度 RL / 规则构筑 + 轻量 ISMCTS（只算自己牌库，不读对手牌库）",
        "color": "#38BDF8",
    },
    "mortal": {
        "short": "🧑 凡人",
        "label": "🧑 凡人（路人手感 + 旧规速攻池）",
        "desc": "随机选流派/随机跳车或抽中 v1~v7 旧规激进速攻老哥；不记牌库、常贪抽爆牌",
        "color": "#4ADE80",
    },
    "cat": {
        "short": "🐱 小能猫",
        "label": "🐱 小能猫（萌新整活快乐桌）",
        "desc": "看到半价/花哨牌就手痒乱买、常满槽杂牌、牌桌猫爪手痒爱乱拍",
        "color": "#F472B6",
    },
    # 兼容旧 key 展示
    "rl_ismcts": {
        "short": "👑 神",
        "label": "宗师 (RL+ISMCTS)",
        "desc": "旧版兼容键：RL + ISMCTS",
        "color": "#FACC15",
    },
    "ismcts": {
        "short": "⚔️ 大师",
        "label": "大师 (ISMCTS)",
        "desc": "旧版兼容键：纯 ISMCTS",
        "color": "#38BDF8",
    },
    "heuristic": {
        "short": "⚔️ 进阶",
        "label": "进阶 (规则启发)",
        "desc": "旧版兼容键：规则启发式",
        "color": "#60A5FA",
    },
    "random": {
        "short": "🎲 随机",
        "label": "新手 (随机)",
        "desc": "旧版兼容键：纯随机合法动作",
        "color": "#94A3B8",
    },
}

_ARCHETYPE_KEYS: Tuple[str, ...] = tuple(OFFICIAL_ARCHETYPE_POOLS.keys())
_ARCHETYPE_CN: Dict[str, str] = {
    "flush": "同花",
    "suit_trigger": "花色/昭示",
    "portrait": "肖像",
    "seven": "777",
    "high_combat": "大牌高战",
    "small_hand": "小牌",
    "army_deck": "牌库流",
}


def normalize_difficulty_key(key: Optional[str], default: str = "god") -> str:
    k = str(key or "").strip().lower()
    if k in ALL_SUPPORTED_DIFFICULTY_KEYS:
        return k
    return default


def difficulty_short_badge(key: str) -> str:
    meta = PERSONA_META.get(str(key or "").strip().lower())
    return meta["short"] if meta else str(key)


def difficulty_badge_color(key: str) -> str:
    meta = PERSONA_META.get(str(key or "").strip().lower())
    return meta["color"] if meta else "#94A3B8"


def _match_shop_blessing_id(
    obs: PlayerObservation, slot_idx: int, db: BlessingDB
) -> Optional[str]:
    if not (0 <= slot_idx < len(obs.shop_items)):
        return None
    it = obs.shop_items[slot_idx]
    if it is None:
        return None
    matched = db.match_name(it.title)
    if matched is not None:
        return str(matched.get("id") or "")
    return None


class GodBot:
    """👑 神：最新最强 RL + 满血 V(s) 引导 ISMCTS + 完整公开对手牌库与顶背皮肤反推。"""

    difficulty_key = "god"

    def __init__(
        self,
        db: BlessingDB,
        config: SimRulesConfig,
        net: Optional[ActorCriticNet] = None,
        *,
        env: Optional[WitchcraftBrawlEnv] = None,
        ismcts_sims: int = 48,
    ) -> None:
        self.db = db
        self.config = config
        self.net = net
        self.env = env
        self.ismcts_sims = max(8, int(ismcts_sims))
        self.fallback_used = net is None
        if net is not None:
            self._impl: Any = RLBot(
                net,
                db,
                scope=net.scope,
                table_backend="ismcts",
                env=env,
                ismcts_sims=self.ismcts_sims,
                deterministic=True,
                casual_mode=False,
                temperature=1.0,
            )
            self.persona_label = "👑 神"
        else:
            self._impl = ISMCTSBot(
                db,
                config=config,
                ismcts_config=ISMCTSConfig(num_simulations=self.ismcts_sims),
                env=env,
                casual_mode=False,
            )
            self.persona_label = "👑 神(ISMCTS)"

    def select_action(
        self,
        obs: PlayerObservation,
        legal_actions: list[Action],
        rng: random.Random,
    ) -> Action:
        if len(legal_actions) == 1:
            return legal_actions[0]
        return self._impl.select_action(obs, legal_actions, rng)


class MasterBot:
    """⚔️ 大师：中等温度 RL 或完整规则构筑 + 轻量 ISMCTS（只算自己牌库，不读对手牌库）。"""

    difficulty_key = "master"

    def __init__(
        self,
        db: BlessingDB,
        config: SimRulesConfig,
        net: Optional[ActorCriticNet] = None,
        *,
        env: Optional[WitchcraftBrawlEnv] = None,
        ismcts_sims: int = 18,
        temperature: float = 1.35,
    ) -> None:
        self.db = db
        self.config = config
        self.net = net
        self.env = env
        self.ismcts_sims = max(4, int(ismcts_sims))
        self.temperature = max(0.5, float(temperature))
        self.persona_label = "⚔️ 大师"

        v_fn = (
            (lambda o: float(net.value(encode_state(o, db))))
            if (net is not None and net.scope == "full")
            else None
        )
        self._table_bot = ISMCTSBot(
            db,
            config=config,
            ismcts_config=ISMCTSConfig(num_simulations=self.ismcts_sims),
            env=env,
            casual_mode=True,
            value_fn=v_fn,
        )
        if net is not None:
            self._shop_bot: Any = RLBot(
                net,
                db,
                scope="shop",
                table_backend="heuristic",
                env=env,
                deterministic=False,
                casual_mode=True,
                temperature=self.temperature,
            )
        else:
            self._shop_bot = HeuristicBot(db, env=env)

    def select_action(
        self,
        obs: PlayerObservation,
        legal_actions: list[Action],
        rng: random.Random,
    ) -> Action:
        if len(legal_actions) == 1:
            return legal_actions[0]
        casual_obs = _mask_casual_obs(obs)
        if casual_obs.phase == "TABLE":
            return self._table_bot.select_action(casual_obs, legal_actions, rng)
        return self._shop_bot.select_action(casual_obs, legal_actions, rng)


class MortalBot:
    """🧑 凡人：真实休闲路人手感。
    - 若传入历史旧规 AI 池 (v1~v7)，有 50% 概率化身「不懂最新规则但打法凶悍的旧版速攻老哥」；
    - 否则化身真实休闲路人：随机选择一个套路去玩，牌运不顺时随机决定跳车或硬搜（狗运也能胡穿），
      不懂基础数学、不记牌库、不看顶背皮肤，经常贪抽爆牌。
    """

    difficulty_key = "mortal"

    def __init__(
        self,
        db: BlessingDB,
        config: SimRulesConfig,
        *,
        legacy_pool: Sequence[Tuple[str, ActorCriticNet]] = (),
        env: Optional[WitchcraftBrawlEnv] = None,
        persona_seed: int = 0,
        legacy_prob: float = 0.50,
    ) -> None:
        self.db = db
        self.config = config
        self.env = env
        prng = random.Random(int(persona_seed) ^ 0x4D4F5254)

        self.sub_style: str = "casual"
        self.legacy_tag: str = ""
        self._legacy_shop_bot: Optional[RLBot] = None
        self.target_archetype: str = prng.choice(_ARCHETYPE_KEYS)
        self._pivoted: bool = False
        self._last_round_seen: int = 0

        if legacy_pool and prng.random() < float(legacy_prob):
            tag, net = prng.choice(list(legacy_pool))
            self.sub_style = "legacy_aggro"
            self.legacy_tag = str(tag)
            self._legacy_shop_bot = RLBot(
                net,
                db,
                scope="shop",
                table_backend="fast",
                env=env,
                deterministic=False,
                casual_mode=True,
                temperature=1.45,
            )
            self.persona_label = f"🧑 凡人({self.legacy_tag})"
        else:
            self.persona_label = "🧑 凡人"

    def _maybe_pivot_archetype(self, obs: PlayerObservation, rng: random.Random) -> None:
        if self.sub_style != "casual" or self._pivoted:
            return
        if obs.round_num == self._last_round_seen:
            return
        self._last_round_seen = obs.round_num
        if obs.round_num < 3 or obs.hp_carrot > 6:
            return
        owned_match = sum(
            1
            for bid in obs.blessing_ids
            if BLESSING_TO_ARCHETYPE.get(bid) == self.target_archetype
        )
        # 牌运不好时随机决定跳车还是硬搜到底
        if owned_match < 2 and rng.random() < 0.45:
            others = [a for a in _ARCHETYPE_KEYS if a != self.target_archetype]
            if others:
                self.target_archetype = rng.choice(others)
                self._pivoted = True

    def _select_table_action(
        self,
        obs: PlayerObservation,
        legal_actions: list[Action],
        rng: random.Random,
    ) -> Action:
        if obs.pending_choice is not None:
            if obs.pending_choice.kind == "TABLE_REWIND":
                keep_a = Action(ActionType.REWIND_KEEP)
                disc_a = Action(ActionType.REWIND_DISCARD)
                card = obs.pending_choice.cards[0]
                room = int(obs.round_limit) - int(obs.current_score)
                val = 1 if card.is_ace and room < 11 else card.base_value
                if val > room:
                    # 凡人偶尔没算清手滑留爆
                    if rng.random() < 0.12 and keep_a in legal_actions:
                        return keep_a
                    return disc_a if disc_a in legal_actions else legal_actions[0]
                return keep_a if keep_a in legal_actions else legal_actions[0]
            if obs.pending_choice.kind == "TABLE_ENLIST":
                room = int(obs.round_limit) - int(obs.current_score)
                safe = []
                for act in legal_actions:
                    if act.kind == ActionType.ENLIST_PICK and act.arg is not None:
                        c = obs.pending_choice.cards[int(act.arg)]
                        v = 1 if c.is_ace and room < 11 else c.base_value
                        if v <= room:
                            safe.append((v, act))
                if safe:
                    safe.sort(key=lambda x: x[0], reverse=True)
                    return safe[0][1]
                return rng.choice(legal_actions)

        draw_a = Action(ActionType.DRAW)
        stand_a = Action(ActionType.STAND)
        if draw_a not in legal_actions:
            return stand_a if stand_a in legal_actions else legal_actions[0]
        if stand_a not in legal_actions:
            return draw_a

        # 不记牌库、不看牌堆顶皮肤、不懂 R1 停牌保 4~5 金 vs 爆牌仅 3 金
        room = int(obs.round_limit) - int(obs.current_score)
        opp_scores = [
            int(o.visible_score) + int(o.extra_points)
            for o in obs.opponents
            if o.alive and not o.is_busted and o.visible_score is not None
        ]
        max_opp = max(opp_scores) if opp_scores else None
        my_total = int(obs.current_score) + int(obs.round_extra_points)
        behind = max_opp is not None and my_total < max_opp

        # 旧规速攻老哥打法更凶，普通休闲路人也爱贪抽爆牌
        aggro_boost = 0.12 if self.sub_style == "legacy_aggro" else 0.0

        if room >= 10:
            return draw_a if rng.random() < 0.96 else stand_a
        if room >= 7:
            return draw_a if rng.random() < (0.86 + aggro_boost * 0.5) else stand_a
        if room >= 4:
            p_draw = (0.78 if behind else 0.50) + aggro_boost
            return draw_a if rng.random() < min(0.95, p_draw) else stand_a
        if room >= 2:
            p_draw = (0.68 if behind else 0.24) + aggro_boost
            return draw_a if rng.random() < min(0.88, p_draw) else stand_a
        # 只差 0~1 点：落后硬拼，领先偶尔手痒
        p_draw = (0.42 if behind else 0.08) + aggro_boost * 0.5
        return draw_a if rng.random() < p_draw else stand_a

    def _select_casual_shop_action(
        self,
        obs: PlayerObservation,
        legal_actions: list[Action],
        rng: random.Random,
    ) -> Action:
        if obs.pending_choice is not None:
            kind = obs.pending_choice.kind
            if kind == "SHOP_CHOOSE_SUIT":
                # 选当前牌库最多的花色（或随机）
                counts: Dict[Suit, int] = {}
                for c in obs.deck_cards:
                    if c.suit != Suit.WILD:
                        counts[c.suit] = counts.get(c.suit, 0) + 1
                if counts and rng.random() < 0.75:
                    best_suit = max(counts.items(), key=lambda x: x[1])[0]
                    for act in legal_actions:
                        if act.kind == ActionType.CHOOSE_SUIT and act.arg is not None:
                            if CHOOSE_SUIT_ORDER[int(act.arg)] == best_suit:
                                return act
                return rng.choice(legal_actions)
            if kind == "SHOP_PACK":
                picks = [a for a in legal_actions if a.kind == ActionType.PACK_PICK]
                # 路人喜欢拿带附术/高点/7 的牌，极少跳过
                if picks and rng.random() < 0.90:
                    scored = []
                    for act in picks:
                        c = obs.pending_choice.cards[int(act.arg or 0)]
                        sc = 3.0 if c.enchantment else 0.0
                        if self.target_archetype == "seven" and c.rank == "7":
                            sc += 5.0
                        elif self.target_archetype == "portrait" and c.is_portrait:
                            sc += 4.0
                        else:
                            sc += c.base_value * 0.2
                        scored.append((sc + rng.random() * 2.0, act))
                    scored.sort(key=lambda x: x[0], reverse=True)
                    return scored[0][1]
                return rng.choice(legal_actions)
            if kind == "SHOP_TARGET":
                selects = [a for a in legal_actions if a.kind == ActionType.SELECT_CARD]
                return rng.choice(selects) if (selects and rng.random() < 0.88) else rng.choice(legal_actions)
            if kind == "SHOP_CHANGE_EFFECT":
                picks = [a for a in legal_actions if a.kind == ActionType.CHANGE_EFFECT_PICK]
                return rng.choice(picks) if (picks and rng.random() < 0.88) else rng.choice(legal_actions)

        self._maybe_pivot_archetype(obs, rng)
        buys = [a for a in legal_actions if a.kind == ActionType.BUY_SLOT]
        refresh_a = Action(ActionType.REFRESH)
        finish_a = Action(ActionType.FINISH_SHOP)

        # 1. 优先买符合当前随机目标流派的祝福
        target_buys: List[Action] = []
        discount_buys: List[Action] = []
        other_buys: List[Action] = []
        for act in buys:
            idx = int(act.arg or 0)
            bid = _match_shop_blessing_id(obs, idx, self.db)
            it = obs.shop_items[idx] if 0 <= idx < len(obs.shop_items) else None
            if bid and BLESSING_TO_ARCHETYPE.get(bid) == self.target_archetype:
                target_buys.append(act)
            elif it is not None and int(it.discount_pct or 0) >= 40:
                discount_buys.append(act)
            else:
                other_buys.append(act)

        if target_buys and rng.random() < 0.85:
            return rng.choice(target_buys)
        if discount_buys and rng.random() < 0.55:
            return rng.choice(discount_buys)
        if other_buys and rng.random() < 0.42:
            return rng.choice(other_buys)
        # 没找到心仪流派时有概率刷新硬搜
        if refresh_a in legal_actions and obs.shop_refresh_cost <= 2 and rng.random() < 0.45:
            return refresh_a
        if finish_a in legal_actions:
            return finish_a
        return rng.choice(legal_actions)

    def select_action(
        self,
        obs: PlayerObservation,
        legal_actions: list[Action],
        rng: random.Random,
    ) -> Action:
        if len(legal_actions) == 1:
            return legal_actions[0]
        casual_obs = _mask_casual_obs(obs)
        if casual_obs.phase == "TABLE":
            return self._select_table_action(casual_obs, legal_actions, rng)
        if self._legacy_shop_bot is not None:
            return self._legacy_shop_bot.select_action(casual_obs, legal_actions, rng)
        return self._select_casual_shop_action(casual_obs, legal_actions, rng)


class CatBot:
    """🐱 小能猫：萌新整活快乐桌——见半价/花哨就手痒乱买、常满槽杂牌、牌桌猫爪手痒爱乱拍。"""

    difficulty_key = "cat"

    def __init__(self, db: BlessingDB) -> None:
        self.db = db
        self.persona_label = "🐱 小能猫"

    def select_action(
        self,
        obs: PlayerObservation,
        legal_actions: list[Action],
        rng: random.Random,
    ) -> Action:
        if len(legal_actions) == 1:
            return legal_actions[0]

        if obs.phase == "TABLE":
            if obs.pending_choice is not None:
                if obs.pending_choice.kind == "TABLE_REWIND":
                    card = obs.pending_choice.cards[0]
                    keep_a = Action(ActionType.REWIND_KEEP)
                    disc_a = Action(ActionType.REWIND_DISCARD)
                    # 亮闪闪附术或小猫手痒容易直接留
                    if (card.enchantment is not None and rng.random() < 0.70) or rng.random() < 0.55:
                        return keep_a if keep_a in legal_actions else legal_actions[0]
                    return disc_a if disc_a in legal_actions else legal_actions[0]
                if obs.pending_choice.kind == "TABLE_ENLIST":
                    # 偏爱亮闪闪附术牌，否则猫爪随拍
                    shiny = [
                        a
                        for a in legal_actions
                        if a.kind == ActionType.ENLIST_PICK
                        and a.arg is not None
                        and obs.pending_choice.cards[int(a.arg)].enchantment is not None
                    ]
                    if shiny and rng.random() < 0.75:
                        return rng.choice(shiny)
                    return rng.choice(legal_actions)

            draw_a = Action(ActionType.DRAW)
            stand_a = Action(ActionType.STAND)
            if draw_a not in legal_actions:
                return stand_a if stand_a in legal_actions else legal_actions[0]
            if stand_a not in legal_actions:
                return draw_a

            room = int(obs.round_limit) - int(obs.current_score)
            if room >= 8:
                # 偶尔才摸两张就犯懒停牌
                return draw_a if rng.random() < 0.75 else stand_a
            if room >= 4:
                return draw_a if rng.random() < 0.62 else stand_a
            # 快爆了依然猫爪手痒爱乱拍抽牌
            return draw_a if rng.random() < 0.36 else stand_a

        # SHOP 阶段：见半价/花哨（牌包/变化卡）就手痒乱买
        if obs.pending_choice is not None:
            picks = [
                a
                for a in legal_actions
                if a.kind
                in (
                    ActionType.PACK_PICK,
                    ActionType.SELECT_CARD,
                    ActionType.CHANGE_EFFECT_PICK,
                    ActionType.CHOOSE_SUIT,
                )
            ]
            if picks and rng.random() < 0.90:
                return rng.choice(picks)
            return rng.choice(legal_actions)

        buys = [a for a in legal_actions if a.kind == ActionType.BUY_SLOT]
        locks = [a for a in legal_actions if a.kind == ActionType.TOGGLE_LOCK]
        refresh_a = Action(ActionType.REFRESH)
        finish_a = Action(ActionType.FINISH_SHOP)

        shiny_buys: List[Action] = []
        for act in buys:
            idx = int(act.arg or 0)
            it = obs.shop_items[idx] if 0 <= idx < len(obs.shop_items) else None
            if it is None:
                continue
            if (
                int(it.discount_pct or 0) >= 40
                or "变化" in it.title
                or "牌包" in it.title
            ):
                shiny_buys.append(act)

        if shiny_buys and rng.random() < 0.78:
            return rng.choice(shiny_buys)
        if buys and rng.random() < 0.55:
            return rng.choice(buys)
        if refresh_a in legal_actions and rng.random() < 0.25:
            return refresh_a
        if locks and rng.random() < 0.12:
            # 偶尔锁一下没锁的槽，避免无限来回解锁
            unlocked_locks = [
                a
                for a in locks
                if a.arg is not None
                and int(a.arg) < len(obs.shop_locked)
                and not obs.shop_locked[int(a.arg)]
            ]
            if unlocked_locks:
                return rng.choice(unlocked_locks)
        if finish_a in legal_actions:
            return finish_a
        return rng.choice(legal_actions)


def build_persona_bot(
    difficulty_key: str,
    db: BlessingDB,
    config: SimRulesConfig,
    *,
    env: Optional[WitchcraftBrawlEnv] = None,
    main_net: Optional[ActorCriticNet] = None,
    legacy_pool: Sequence[Tuple[str, ActorCriticNet]] = (),
    seat: int = 1,
    seed: int = 2026,
    god_sims: int = 48,
    master_sims: int = 18,
) -> Tuple[Any, str, bool]:
    """根据难度 key 构造对应 Bot，返回 (bot, effective_key, used_rl_fallback)。"""
    key = normalize_difficulty_key(difficulty_key, default="god")
    if key == "god":
        bot = GodBot(db, config, main_net, env=env, ismcts_sims=god_sims)
        return bot, ("god" if not bot.fallback_used else "master"), bot.fallback_used
    if key == "master":
        return (
            MasterBot(db, config, main_net, env=env, ismcts_sims=master_sims),
            "master",
            False,
        )
    if key == "mortal":
        return (
            MortalBot(
                db,
                config,
                legacy_pool=legacy_pool,
                env=env,
                persona_seed=int(seed) * 131 + int(seat) * 977,
            ),
            "mortal",
            False,
        )
    if key == "cat":
        return CatBot(db), "cat", False

    # 旧 4 档向后兼容键
    if key == "random":
        return RandomBot(), "random", False
    if key == "heuristic":
        return HeuristicBot(db, env=env), "heuristic", False
    if key == "ismcts":
        return (
            ISMCTSBot(db, config, ISMCTSConfig(num_simulations=32), env=env),
            "ismcts",
            False,
        )
    # rl_ismcts
    if main_net is not None:
        return (
            RLBot(
                main_net,
                db,
                scope=main_net.scope,
                table_backend="ismcts",
                env=env,
                ismcts_sims=36,
                deterministic=True,
            ),
            "rl_ismcts",
            False,
        )
    return (
        ISMCTSBot(db, config, ISMCTSConfig(num_simulations=32), env=env),
        "ismcts",
        True,
    )
