from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Set, Tuple

from core.models import VALID_RANKS, Card, ShopItem, Suit
from core.shop_advisor import BlessingDB
from sim.blessings_engine import (
    ALL_ENCHANTMENTS,
    FULL_IMPLEMENTED_BLESSINGS,
    M1_IMPLEMENTED_BLESSINGS,
    M2_IMPLEMENTED_BLESSINGS,
    STANDARD_SUITS,
)
from sim.config import SimRulesConfig
from sim.state import PlayerSimState

PACK_DESCRIPTIONS: Dict[str, str] = {
    "大牌牌包": "随机查看3张大牌(7-10)，可以选择1张加入牌库。",
    "小牌牌包": "随机查看3张点数为2~6的牌，可以选择1张加入牌库。",
    "肖像牌包": "随机查看3张肖像牌(J/Q/K)，可以选择1张加入牌库。",
    "黑桃牌包": "随机查看3张黑桃牌，可以选择1张加入牌库。",
    "红桃牌包": "随机查看3张红桃牌，可以选择1张加入牌库。",
    "方块牌包": "随机查看3张方块牌，可以选择1张加入牌库。",
    "梅花牌包": "随机查看3张梅花牌，可以选择1张加入牌库。",
}

CHANGE_DESCRIPTIONS: Dict[str, str] = {
    "附术变化": "从牌库随机亮出最多7张牌选1张，再从4种附术效果中选1项赋予（均可放弃）。",
    "花色变化": "从牌库随机亮出最多7张牌选1张，再从4种花色效果中选1项改变（均可放弃）。",
    "随机变化": "从牌库随机亮出最多7张牌选1张，再从4项随机效果中选1项（均可放弃）。",
}

SUIT_CHANGE_EFFECTS: Tuple[Tuple[str, str, str], ...] = (
    ("suit", "spades", "变♠黑桃"),
    ("suit", "hearts", "变♥红桃"),
    ("suit", "diamonds", "变♦方块"),
    ("suit", "clubs", "变♣梅花"),
)

ENCHANT_CHANGE_EFFECTS: Tuple[Tuple[str, str, str], ...] = (
    ("enchant", "gold", "附术·黄金"),
    ("enchant", "kingdom", "附术·王国"),
    ("enchant", "wild", "附术·多彩"),
    ("enchant", "rewind", "附术·回溯"),
)

RANDOM_CHANGE_EFFECT_POOL: Tuple[Tuple[str, str, str], ...] = (
    ("rank", "7", "点数变为 7"),
    ("rank", "A", "点数变为 A"),
    ("suit", "spades", "花色变为 ♠黑桃"),
    ("suit", "hearts", "花色变为 ♥红桃"),
    ("suit", "diamonds", "花色变为 ♦方块"),
    ("suit", "clubs", "花色变为 ♣梅花"),
    ("enchant", "gold", "赋予 黄金附术"),
    ("enchant", "kingdom", "赋予 王国附术"),
    ("enchant", "wild", "赋予 多彩附术"),
    ("enchant", "rewind", "赋予 回溯附术"),
    ("delete", "", "删除该卡牌"),
)

_EFFECT_SUIT_MAP: Dict[str, Suit] = {
    "spades": Suit.SPADES,
    "hearts": Suit.HEARTS,
    "diamonds": Suit.DIAMONDS,
    "clubs": Suit.CLUBS,
}

# 15 局实机日志 46 个完整 3 槽 R1 货架反推：官方 R1 的 3 个槽位来自 3 个
# 两两完全互不重叠的独立子池（零重叠，单槽概率差异最高 2.2 倍）。
OFFICIAL_R1_SLOT0_BLESSINGS: frozenset[str] = frozenset(
    {
        "expansion_of_7",
        "all_souls",
        "accumulate_suit",
        "morph_suit",
        "converge_suit",
        "gravity_of_7",
        "dread_limit",
        "blood_exchange",
        "obsession_of_7",
    }
)

OFFICIAL_R1_SLOT1_BLESSINGS: frozenset[str] = frozenset(
    {
        "crimson_form",
        "goliath",
        "dark_humor",
        "award_medal",
        "expand_army",
        "scavenger",
        "revive_buff",
        "kings_portrait",
        "recruit_training",
        "parade_float",
        "attrition",
        "royal_marriage",
    }
)

OFFICIAL_R1_SLOT2_BLESSINGS: frozenset[str] = frozenset(
    {
        "gold_proliferation",
        "perpetual_check",
        "value_inflation",
        "limit_expand",
    }
)

# 15 局实机日志还原的 R1 起始 25 常规祝福池（三槽独立子池精确并集；
# 开启 blessing_pool_tiering="official_r1_r2" 时生效）
OFFICIAL_R1_STARTER_BLESSINGS: frozenset[str] = (
    OFFICIAL_R1_SLOT0_BLESSINGS
    | OFFICIAL_R1_SLOT1_BLESSINGS
    | OFFICIAL_R1_SLOT2_BLESSINGS
)

# 25 局实机日志反推的官方 R2+ 流派联动保底体系（Slot 1 实测命中：同花 12/12、777 6/6、
# 肖像 9/9、花色/游行 14/14、大牌/高点 50/51）。基础经济 4 张（永续支票/容器扩张/数值膨胀/金块增殖）
# 属于通用池，不强行锁死流派槽。
OFFICIAL_ARCHETYPE_POOLS: Dict[str, frozenset[str]] = {
    "flush": frozenset(
        {
            "morph_suit",
            "converge_suit",
            "accumulate_suit",
            "cluster_flush",
            "grow_strong",
            "branch_suit",
            "assimilate_suit",
        }
    ),
    "suit_trigger": frozenset(
        {
            "crimson_form",
            "dark_humor",
            "parade_float",
            "omen_mourning",
            "omen_unbridled",
            "omen_order",
            "omen_sincerity",
        }
    ),
    "portrait": frozenset(
        {
            "kings_portrait",
            "award_medal",
            "royal_marriage",
            "inheritance",
            "kings_gift",
            "three_demon_kings",
            "tyrant",
        }
    ),
    "seven": frozenset(
        {
            "gravity_of_7",
            "obsession_of_7",
            "liberation_of_7",
            "expansion_of_7",
            "elegy_of_7",
            "gift_of_7",
        }
    ),
    "high_combat": frozenset(
        {
            "scavenger",
            "siege_city",
            "goliath",
            "bluff_high",
            "ill_gotten_gold",
            "revive_buff",
            "rose_interfere",
        }
    ),
    "small_hand": frozenset(
        {
            "one_is_three",
            "dread_limit",
            "blood_exchange",
            "twins",
            "crowd_gather",
            "last_place_gold",
            "all_souls",
        }
    ),
    "army_deck": frozenset(
        {
            "expand_army",
            "full_roster",
            "attrition",
            "recruit_training",
            "enlist_check",
            "elitism",
        }
    ),
}

BLESSING_TO_ARCHETYPE: Dict[str, str] = {
    bid: arch
    for arch, members in OFFICIAL_ARCHETYPE_POOLS.items()
    for bid in members
}

# ==============================================================================
# 55 局严格去锁 + 无漏记检验版官服商店结构常量（仅在 config.official_shop_weights_v2=True 时启用）
# 数据来源：OFFICIAL_RULES_AND_POOLS.md（55 局实机日志，仅启用 100% 实锤结构规律，不强加未实锤的单卡极端不等权）
# ==============================================================================
# R3+ 终极解锁池：跨 55 局 R1+R2 严格 0 次，R3+ 共出现 61 次（零例外）
OFFICIAL_R3_ONLY_BLESSINGS: frozenset[str] = frozenset(
    {
        "kings_gift",
        "assimilate_suit",
        "full_roster",
        "inheritance",
        "three_demon_kings",
        "tyrant",
    }
)


def _sort_deck_key(card: Card) -> Tuple[str, str, str]:
    return (card.suit.value, card.rank, card.enchantment or "")


class ShopEngine:
    """《巫术乱斗》商店货架生成、折扣、锁槽、刷新与卡包/变化卡引擎。"""

    def __init__(self, config: SimRulesConfig, db: BlessingDB) -> None:
        self.config = config
        self.db = db
        self._match_cache: Dict[Tuple[str, str], Optional[Dict[str, Any]]] = {}

    def count_regular_slots(self, player: PlayerSimState) -> int:
        return sum(
            1
            for bid in player.blessing_ids
            if self.db.by_id.get(bid, {}).get("occupies_slot", True)
        )

    def refresh_cost(self, player: PlayerSimState) -> int:
        idx = max(0, player.shop_refresh_count)
        ladder = self.config.refresh_cost_ladder
        if not ladder:
            cost = idx
        elif idx < len(ladder):
            cost = ladder[idx]
        else:
            cost = ladder[-1] + (idx - len(ladder) + 1)

        if self.config.refresh_cost_cap is not None:
            cost = min(cost, self.config.refresh_cost_cap)
        return max(0, cost)

    def is_blessing_eligible(self, b: Dict[str, Any]) -> bool:
        bid = b["id"]
        verified = bool(b.get("verified_ingame", True))
        mode = self.config.blessing_pool_mode
        # full51 直接开放全部 51 条祝福（含默认未验证的 value_inflation / gold_proliferation）
        if not verified and mode != "full51":
            return bool(self.config.unverified_blessings_enabled)
        if self.config.m1_implemented_only or mode == "m1":
            return bid in M1_IMPLEMENTED_BLESSINGS and (
                verified or bool(self.config.unverified_blessings_enabled)
            )
        if mode == "full51":
            return bid in FULL_IMPLEMENTED_BLESSINGS
        if mode == "m2":
            return bid in M2_IMPLEMENTED_BLESSINGS
        return True

    def _eligible_pool(
        self,
        occupies_slot: bool,
        excluded_ids: Set[str],
        round_num: Optional[int] = None,
        slot_idx: Optional[int] = None,
        forced_r1_arch: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        banned_ids = (
            set(self.config.training_banned_blessing_ids)
            if self.config.training_banned_blessing_ids
            else set()
        )
        pool: List[Dict[str, Any]] = []
        for b in self.db.blessings:
            bid = b["id"]
            if bid in excluded_ids or bid in banned_ids:
                continue
            if bool(b.get("occupies_slot", True)) != occupies_slot:
                continue
            if not self.is_blessing_eligible(b):
                continue
            pool.append(b)
        if (
            occupies_slot is True
            and round_num == 1
            and self.config.blessing_pool_tiering == "official_r1_r2"
        ):
            if (
                forced_r1_arch
                and slot_idx in (0, 1, 2)
                and forced_r1_arch in OFFICIAL_ARCHETYPE_POOLS
            ):
                arch_r1 = OFFICIAL_ARCHETYPE_POOLS[forced_r1_arch] & OFFICIAL_R1_STARTER_BLESSINGS
                arch_pool = [b for b in pool if b["id"] in arch_r1]
                if arch_pool:
                    return arch_pool
            slot_pool = {
                0: OFFICIAL_R1_SLOT0_BLESSINGS,
                1: OFFICIAL_R1_SLOT1_BLESSINGS,
                2: OFFICIAL_R1_SLOT2_BLESSINGS,
            }.get(slot_idx)
            if slot_pool is not None:
                slot_tiered = [b for b in pool if b["id"] in slot_pool]
                if slot_tiered:
                    return slot_tiered
            tiered = [b for b in pool if b["id"] in OFFICIAL_R1_STARTER_BLESSINGS]
            if tiered:
                return tiered
        elif (
            occupies_slot is True
            and round_num == 2
            and slot_idx == 0
            and self.config.blessing_pool_tiering == "official_r1_r2"
        ):
            # 实机 47 局 5 槽去锁日志 43/43 (100%) 实锤：
            # R2 最左槽 (slot_idx=0) 严格锁定 4 张基础经济祝福，R3 起才解锁全池。
            r2_s0_tiered = [b for b in pool if b["id"] in OFFICIAL_R1_SLOT2_BLESSINGS]
            if r2_s0_tiered:
                return r2_s0_tiered

        if occupies_slot is True and self.config.official_shop_weights_v2 and round_num is not None:
            if round_num < 3:
                # 55 局 0/0/61 零例外实锤：R1/R2 严禁刷新 6 张 R3+ 终极解锁祝福
                # （注：55 局已实测 永续支票/变形 在 R3+ 仍可刷出，故不再做 R3+ 强退场剔除）
                filtered = [b for b in pool if b["id"] not in OFFICIAL_R3_ONLY_BLESSINGS]
                if filtered:
                    pool = filtered
        return pool

    def _choose_weighted_blessing(
        self,
        pool: List[Dict[str, Any]],
        rng: random.Random,
        *,
        round_num: Optional[int],
        synergy_arch: Optional[str] = None,
    ) -> Dict[str, Any]:
        """池内单卡保持等权抽取（待各池纯净无漏记样本 n>=30~50 补齐后再视卡方显著性决定是否分级）。"""
        return rng.choice(pool)

    def _choose_template(
        self,
        templates: Tuple[Tuple[Tuple[str, ...], float], ...],
        rng: random.Random,
    ) -> Tuple[str, ...]:
        choices = [t[0] for t in templates]
        weights = [t[1] for t in templates]
        return rng.choices(choices, weights=weights, k=1)[0]

    def _make_pack_item(self, slot_idx: int, rng: random.Random) -> ShopItem:
        title = rng.choice(self.config.pack_types)
        desc = PACK_DESCRIPTIONS.get(title, "随机查看3张牌，可以选择1张加入牌库。")
        price = self.config.pack_price
        discount_pct = 0
        if self.config.pack_discountable:
            rate = (
                self.config.slot_discount_rates[slot_idx]
                if slot_idx < len(self.config.slot_discount_rates)
                else 0.0
            )
            if rng.random() < rate:
                price = max(1, price // 2)
                discount_pct = 50
        return ShopItem(
            slot_index=slot_idx,
            title=title,
            description=desc,
            price=price,
            discount_pct=discount_pct,
            is_locked=False,
        )

    def _make_change_item(self, slot_idx: int, rng: random.Random) -> ShopItem:
        weights = self.config.change_card_weights
        if weights is not None and len(weights) == len(self.config.change_card_types):
            title = rng.choices(self.config.change_card_types, weights=weights, k=1)[0]
        elif self.config.official_shop_weights_v2:
            # 77 局 5 槽实锤：槽 4 永远不出附术变化（50/50 花色/随机，0/560）；
            # 满 4 槽后的槽 2 才是 3 种变化卡等权 1/3 池（附术/花色/随机）。
            if slot_idx == 4 and self.config.slot4_change_card_types:
                title = rng.choice(self.config.slot4_change_card_types)
            else:
                title = rng.choice(self.config.change_card_types)
        else:
            title = rng.choice(self.config.change_card_types)
        desc = CHANGE_DESCRIPTIONS.get(title, "变化牌库中1张牌。")
        return ShopItem(
            slot_index=slot_idx,
            title=title,
            description=desc,
            price=self.config.change_card_price,
            discount_pct=0,
            is_locked=False,
        )

    def generate_shop(
        self,
        player: PlayerSimState,
        rng: random.Random,
        preserve_locked: bool = True,
        round_num: Optional[int] = None,
    ) -> List[Optional[ShopItem]]:
        is_full = self.count_regular_slots(player) >= self.config.regular_blessing_slots
        if round_num == 1:
            # 实机 R1：固定 3 槽纯常规祝福，无牌包/变化卡/额外祝福。
            template: Tuple[str, ...] = self.config.r1_shelf_template
            target_slots = 3
        elif round_num is not None and round_num >= 2:
            # 实机 R2+：固定 5 槽；满 4/4 后额外祝福才会出现在货架。
            target_slots = 5
            if is_full:
                post_tpls = (
                    self.config.post_full_shelf_templates_5_v2
                    if self.config.official_shop_weights_v2
                    else self.config.post_full_shelf_templates_5
                )
                template = self._choose_template(post_tpls, rng)
            else:
                template = self.config.r2_plus_pre_full_template
        elif is_full:
            # round_num=None 兼容旧 3 槽调用（tests/test_sim_m1.py）。
            template = self._choose_template(self.config.post_full_shelf_templates, rng)
            target_slots = 3
        else:
            template = self._choose_template(self.config.pre_full_shelf_templates, rng)
            target_slots = 3

        used_blessing_ids: Set[str] = set(player.blessing_ids)
        new_items: List[Optional[ShopItem]] = [None] * target_slots

        # 锁槽跨轮继承：R1(3槽)->R2(5槽) 时用 False 补齐，原 0..2 槽锁定商品原位保留。
        if preserve_locked:
            if len(player.shop_locked) < target_slots:
                player.shop_locked.extend([False] * (target_slots - len(player.shop_locked)))
            elif len(player.shop_locked) > target_slots:
                player.shop_locked = player.shop_locked[:target_slots]
        else:
            player.shop_locked = [False] * target_slots

        # 第一遍：记录上一手未锁祝福槽的同位排重表（77 局实锤：同槽同位严格防重，允许跨槽串位）
        prev_unlocked_by_slot: Dict[int, str] = {}
        if preserve_locked and (
            self.config.shop_refresh_no_repeat or self.config.official_shop_weights_v2
        ):
            for s_idx, old_it in enumerate(player.shop_items):
                is_loc = s_idx < len(player.shop_locked) and player.shop_locked[s_idx]
                if not is_loc and old_it is not None:
                    matched_old = self._match_blessing_item(old_it)
                    if matched_old is not None:
                        prev_unlocked_by_slot[s_idx] = matched_old["id"]

        forced_r1_arch: Optional[str] = None
        if (
            round_num == 1
            and self.config.training_forced_r1_arch_by_seat
            and player.seat in self.config.training_forced_r1_arch_by_seat
        ):
            forced_r1_arch = self.config.training_forced_r1_arch_by_seat[player.seat]

        if preserve_locked:
            for slot_idx in range(target_slots):
                old_item = (
                    player.shop_items[slot_idx]
                    if slot_idx < len(player.shop_items)
                    else None
                )
                locked = player.shop_locked[slot_idx]
                if locked and old_item is not None:
                    kept = ShopItem(
                        slot_index=slot_idx,
                        title=old_item.title,
                        description=old_item.description,
                        price=old_item.price,
                        discount_pct=old_item.discount_pct,
                        is_locked=True,
                    )
                    new_items[slot_idx] = kept
                    matched = self._match_blessing_item(kept)
                    if matched is not None:
                        used_blessing_ids.add(matched["id"])
                else:
                    player.shop_locked[slot_idx] = False

        # 第二遍：按模板填充未锁槽位
        for slot_idx in range(target_slots):
            if new_items[slot_idx] is not None:
                continue
            kind = template[slot_idx]
            if kind == "blessing":
                prev_slot_bid = prev_unlocked_by_slot.get(slot_idx)
                primary_excluded = (
                    (used_blessing_ids | {prev_slot_bid})
                    if prev_slot_bid is not None
                    else used_blessing_ids
                )
                pool = self._eligible_pool(
                    occupies_slot=True,
                    excluded_ids=primary_excluded,
                    round_num=round_num,
                    slot_idx=slot_idx,
                    forced_r1_arch=forced_r1_arch,
                )
                if not pool and prev_slot_bid is not None:
                    pool = self._eligible_pool(
                        occupies_slot=True,
                        excluded_ids=used_blessing_ids,
                        round_num=round_num,
                        slot_idx=slot_idx,
                        forced_r1_arch=forced_r1_arch,
                    )
                chosen_synergy_arch: Optional[str] = None
                if (
                    pool
                    and self.config.shop_archetype_synergy_slot
                    and round_num is not None
                    and round_num >= 2
                    and slot_idx == self.config.shop_archetype_synergy_slot_index
                    and self.config.shop_archetype_synergy_prob > 0.0
                ):
                    pool_ids = {b["id"] for b in pool}
                    valid_archetypes = [
                        BLESSING_TO_ARCHETYPE[bid]
                        for bid in player.blessing_ids
                        if bid in BLESSING_TO_ARCHETYPE
                        and bool(OFFICIAL_ARCHETYPE_POOLS[BLESSING_TO_ARCHETYPE[bid]] & pool_ids)
                    ]
                    if valid_archetypes and (
                        self.config.shop_archetype_synergy_prob >= 1.0
                        or rng.random() < self.config.shop_archetype_synergy_prob
                    ):
                        chosen_arch = rng.choice(valid_archetypes)
                        arch_members = OFFICIAL_ARCHETYPE_POOLS[chosen_arch]
                        synergy_pool = [b for b in pool if b["id"] in arch_members]
                        if synergy_pool:
                            pool = synergy_pool
                            chosen_synergy_arch = chosen_arch
                if not pool:
                    new_items[slot_idx] = self._make_pack_item(slot_idx, rng)
                else:
                    b = self._choose_weighted_blessing(
                        pool,
                        rng,
                        round_num=round_num,
                        synergy_arch=chosen_synergy_arch,
                    )
                    used_blessing_ids.add(b["id"])
                    if self.config.first_regular_blessing_half_price_per_round:
                        if not player.bought_regular_blessing_this_round:
                            price = self.config.regular_blessing_half_price
                            discount_pct = 50
                        else:
                            price = self.config.regular_blessing_price
                            discount_pct = 0
                    else:
                        rate = (
                            self.config.slot_discount_rates[slot_idx]
                            if slot_idx < len(self.config.slot_discount_rates)
                            else 0.0
                        )
                        if rng.random() < rate:
                            price = self.config.regular_blessing_half_price
                            discount_pct = 50
                        else:
                            price = self.config.regular_blessing_price
                            discount_pct = 0
                    new_items[slot_idx] = ShopItem(
                        slot_index=slot_idx,
                        title=b["name"],
                        description=b["description"],
                        price=price,
                        discount_pct=discount_pct,
                        is_locked=False,
                    )
            elif kind == "extra_blessing":
                prev_slot_bid = prev_unlocked_by_slot.get(slot_idx)
                primary_excluded = (
                    (used_blessing_ids | {prev_slot_bid})
                    if prev_slot_bid is not None
                    else used_blessing_ids
                )
                pool = self._eligible_pool(
                    occupies_slot=False,
                    excluded_ids=primary_excluded,
                    round_num=round_num,
                    slot_idx=slot_idx,
                )
                if not pool and prev_slot_bid is not None:
                    pool = self._eligible_pool(
                        occupies_slot=False,
                        excluded_ids=used_blessing_ids,
                        round_num=round_num,
                        slot_idx=slot_idx,
                    )
                if not pool:
                    if self.config.official_shop_weights_v2 and slot_idx == 2:
                        new_items[slot_idx] = self._make_change_item(slot_idx, rng)
                    else:
                        new_items[slot_idx] = self._make_pack_item(slot_idx, rng)
                else:
                    b = rng.choice(pool)
                    used_blessing_ids.add(b["id"])
                    extra_disc_rate = (
                        self.config.extra_blessing_discount_rate_v2
                        if self.config.official_shop_weights_v2
                        else self.config.extra_blessing_discount_rate
                    )
                    if round_num is None:
                        # round_num=None 兼容旧 3 槽单测（tests/test_sim_m1.py）：额外祝福固定 10 金不打折。
                        extra_price = self.config.extra_blessing_price
                        extra_disc = 0
                    elif rng.random() < extra_disc_rate:
                        extra_price = self.config.extra_blessing_discount_price
                        extra_disc = 40
                    else:
                        extra_price = self.config.extra_blessing_price
                        extra_disc = 0
                    new_items[slot_idx] = ShopItem(
                        slot_index=slot_idx,
                        title=b["name"],
                        description=b["description"],
                        price=extra_price,
                        discount_pct=extra_disc,
                        is_locked=False,
                    )
            elif kind == "change":
                new_items[slot_idx] = self._make_change_item(slot_idx, rng)
            else:
                new_items[slot_idx] = self._make_pack_item(slot_idx, rng)

        return self._sync_items_regular_prices(new_items, player)

    def _match_blessing_item(self, item: ShopItem) -> Optional[Dict[str, Any]]:
        key = (item.title, item.description)
        if key in self._match_cache:
            return self._match_cache[key]
        res = self.db.match_name(item.title) or self.db.match_by_description(
            f"{item.title} {item.description}"
        )
        self._match_cache[key] = res
        return res

    def _sync_items_regular_prices(
        self,
        items: List[Optional[ShopItem]],
        player: PlayerSimState,
    ) -> List[Optional[ShopItem]]:
        """按玩家本轮首买状态同步货架上所有常规祝福（含锁定继承槽）价格。

        - 本轮尚未买常规祝福：所有常规祝福 ¥3 (-50%)；
        - 本轮已买过 1 个常规祝福：所有常规祝福 ¥6 (0%)；
        - 额外祝福 / 牌包 / 变化卡绝不改写（额外祝福锁定后严格保留自身价格跨轮不变）。
        """
        if not self.config.first_regular_blessing_half_price_per_round:
            return items
        half = not player.bought_regular_blessing_this_round
        target_price = (
            self.config.regular_blessing_half_price
            if half
            else self.config.regular_blessing_price
        )
        target_disc = 50 if half else 0
        out: List[Optional[ShopItem]] = list(items)
        for idx, it in enumerate(out):
            if it is None:
                continue
            matched = self._match_blessing_item(it)
            if matched is None or not matched.get("occupies_slot", True):
                continue
            if it.price == target_price and it.discount_pct == target_disc:
                continue
            out[idx] = ShopItem(
                slot_index=it.slot_index,
                title=it.title,
                description=it.description,
                price=target_price,
                discount_pct=target_disc,
                is_locked=it.is_locked,
            )
        return out

    def sync_regular_blessing_prices(self, player: PlayerSimState) -> None:
        """进店继承锁槽后 & 买下首个常规祝福后调用：零漏洞同步剩余常规祝福价格。"""
        if not self.config.first_regular_blessing_half_price_per_round:
            return
        player.shop_items = self._sync_items_regular_prices(player.shop_items, player)

    def generate_pack_candidates(self, pack_title: str, rng: random.Random) -> List[Card]:
        if "大牌" in pack_title:
            pool = [Card(r, s) for s in STANDARD_SUITS for r in ("7", "8", "9", "10")]
        elif "小牌" in pack_title:
            pool = [Card(r, s) for s in STANDARD_SUITS for r in ("2", "3", "4", "5", "6")]
        elif "肖像" in pack_title:
            pool = [Card(r, s) for s in STANDARD_SUITS for r in ("J", "Q", "K")]
        elif "黑桃" in pack_title:
            pool = [Card(r, Suit.SPADES) for r in VALID_RANKS]
        elif "红桃" in pack_title:
            pool = [Card(r, Suit.HEARTS) for r in VALID_RANKS]
        elif "方块" in pack_title or "方片" in pack_title:
            pool = [Card(r, Suit.DIAMONDS) for r in VALID_RANKS]
        elif "梅花" in pack_title:
            pool = [Card(r, Suit.CLUBS) for r in VALID_RANKS]
        else:
            pool = [Card(r, s) for s in STANDARD_SUITS for r in VALID_RANKS]
        return rng.sample(pool, 3)

    def generate_change_effects(
        self,
        change_title: str,
        rng: random.Random,
        deck_size: int = 2,
    ) -> List[Tuple[str, str, str]]:
        """生成阶段 B 的 4 项效果（固定 4 或从完整 11 项池无放回随机 4）。"""
        if "花色" in change_title:
            return list(SUIT_CHANGE_EFFECTS)
        if "附术" in change_title:
            return list(ENCHANT_CHANGE_EFFECTS)
        pool = list(RANDOM_CHANGE_EFFECT_POOL)
        if deck_size <= 1:
            pool = [e for e in pool if e[0] != "delete"]
        if len(pool) <= 4:
            return pool
        return rng.sample(pool, 4)

    def apply_change_effect(
        self,
        player: PlayerSimState,
        card_idx: int,
        effect: Tuple[str, str, str],
    ) -> Optional[Card]:
        """精准执行阶段 B 的单项效果；删除时返回 None。"""
        kind, value, _label = effect
        old = player.deck_cards[card_idx]
        if kind == "delete":
            player.deck_cards.pop(card_idx)
            player.deck_cards.sort(key=_sort_deck_key)
            player.remaining_deck = list(player.deck_cards)
            return None
        if kind == "rank":
            new_card = Card(rank=value, suit=old.suit, enchantment=old.enchantment)
            player.deck_cards[card_idx] = new_card
        elif kind == "suit":
            new_suit = _EFFECT_SUIT_MAP.get(value, old.suit)
            new_card = Card(rank=old.rank, suit=new_suit, enchantment=old.enchantment)
            player.deck_cards[card_idx] = new_card
        elif kind == "enchant":
            new_card = Card(rank=old.rank, suit=old.suit, enchantment=value)
            player.deck_cards[card_idx] = new_card
        else:
            return old
        player.deck_cards.sort(key=_sort_deck_key)
        player.remaining_deck = list(player.deck_cards)
        return new_card

    def apply_change_card(
        self,
        player: PlayerSimState,
        card_idx: int,
        change_title: str,
        rng: random.Random,
    ) -> Card:
        """旧版一步随机变化接口（保留向后兼容；主流程改用两阶段效果）。"""
        old = player.deck_cards[card_idx]
        if "附术" in change_title:
            candidates = [e for e in ALL_ENCHANTMENTS if e != old.enchantment]
            new_ench = rng.choice(candidates)
            new_card = Card(rank=old.rank, suit=old.suit, enchantment=new_ench)
        elif "花色" in change_title:
            suit_candidates = [s for s in STANDARD_SUITS if s != old.suit]
            new_suit = rng.choice(suit_candidates)
            new_card = Card(rank=old.rank, suit=new_suit, enchantment=old.enchantment)
        else:
            rank_candidates = [r for r in VALID_RANKS if r != old.rank]
            new_rank = rng.choice(rank_candidates)
            new_suit = rng.choice(STANDARD_SUITS)
            new_ench = old.enchantment
            if new_ench is None and rng.random() < 0.25:
                new_ench = rng.choice(ALL_ENCHANTMENTS)
            new_card = Card(rank=new_rank, suit=new_suit, enchantment=new_ench)

        player.deck_cards[card_idx] = new_card
        player.remaining_deck = list(player.deck_cards)
        return new_card
