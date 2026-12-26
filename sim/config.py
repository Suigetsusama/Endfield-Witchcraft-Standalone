from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


def failure_penalty(round_num: int) -> int:
    """15 局实机日志 72/72 精确吻合的失败惩罚倍率分段函数。"""
    if round_num <= 1:
        return 1
    if round_num <= 3:
        return 2
    return 3


@dataclass
class SimRulesConfig:
    """《巫术乱斗》Headless 4 人模拟器规则配置。

    包含两类参数：
    1. 15 局实机日志与代码已确认的默认规则参数；
    2. DESIGN_SIM_RL.md 第 6 节全部 8 项待实机标定规则开关（显式字段并真实参与引擎逻辑）。
    """

    # --- 1. 已确认默认参数 ---
    num_players: int = 4
    init_hp: int = 10
    init_hp_max: int = 10
    init_gold: int = 3
    init_point_limit: int = 21
    init_deck_size: int = 10
    regular_blessing_slots: int = 4
    regular_hand_limit: int = 15
    disarmament_hand_limit: int = 3
    initial_deal_count: int = 1

    gold_enchant_bonus: int = 5
    kingdom_limit_bonus: int = 3

    regular_blessing_price: int = 6
    regular_blessing_half_price: int = 3
    extra_blessing_price: int = 10
    # 实机真实规则：每轮首次购买常规祝福享受 -50% 半价（¥3→买 1 个后其余立即涨回 ¥6→下轮重置 ¥3，含已锁槽）。
    first_regular_blessing_half_price_per_round: bool = True
    # 额外祝福（4/4 满槽后出现）独立折扣概率与折扣价（原价 10，-40% 打折 6；锁定时严格保留自身价格跨轮不变）。
    extra_blessing_discount_rate: float = 0.25
    # 77 局 5 槽实测额外祝福打折率 8/24 = 33.3%（开启 official_shop_weights_v2 时生效）
    extra_blessing_discount_rate_v2: float = 0.33
    extra_blessing_discount_price: int = 6
    change_card_price: int = 2
    pack_price: int = 1
    pack_discountable: bool = False

    # 条件 -50% 折扣率：R1 三槽与 R2+ 五槽均使用前 3 槽核心祝福条件率，
    # 4/5 号槽沿用后段槽位率（支持 3 槽与 5 槽两种货架长度）。
    slot_discount_rates: Tuple[float, ...] = (0.610, 0.662, 0.693, 0.662, 0.662)
    refresh_cost_ladder: Tuple[int, ...] = (0, 1, 2, 3)
    # 实机实证：刷新不重复上一手未锁祝福开关（默认 False 保证既有单测与旧权重 100% 确定性不漂移）
    shop_refresh_no_repeat: bool = False
    # 实机实证（25 局日志 91/92 命中）：R2+ 5 槽商店第 2 格（slot_index=1，对应旧 3 槽日志中左槽）
    # 为流派定向联动保底槽：若已持有归属流派的常规祝福，优先从已持有流派的未拥有祝福池中抽取。
    # 默认 False 保持历史单测与旧模型权重 100% 向后兼容；单机版与 v4 训练默认开启。
    shop_archetype_synergy_slot: bool = False
    shop_archetype_synergy_slot_index: int = 1
    shop_archetype_synergy_prob: float = 1.0

    # 实机确认：R1 固定 3 槽纯常规祝福；R2+ 未满 4 槽固定 5 槽（3 常规祝福+1 牌包+1 变化卡）
    r1_shelf_template: Tuple[str, str, str] = ("blessing", "blessing", "blessing")
    r2_plus_pre_full_template: Tuple[str, str, str, str, str] = (
        "blessing",
        "blessing",
        "blessing",
        "pack",
        "change",
    )

    # 兼容 round_num=None 的旧 3 槽调用（tests/test_sim_m1.py 直接调用 generate_shop）。
    pre_full_shelf_templates: Tuple[Tuple[Tuple[str, str, str], float], ...] = (
        (("blessing", "blessing", "pack"), 0.73),
        (("blessing", "blessing", "blessing"), 0.23),
        (("blessing", "pack", "pack"), 0.04),
    )
    post_full_shelf_templates: Tuple[Tuple[Tuple[str, str, str], float], ...] = (
        (("pack", "change", "pack"), 0.58),
        (("extra_blessing", "change", "pack"), 0.21),
        (("pack", "extra_blessing", "pack"), 0.21),
    )

    # 实机确认：R2+ 且已满 4/4 常规槽后仍为 5 槽；额外祝福出现在槽 0 或槽 1，槽 2/4 均为变化卡，槽 3 为牌包。
    post_full_shelf_templates_5: Tuple[
        Tuple[Tuple[str, str, str, str, str], float], ...
    ] = (
        (("pack", "pack", "change", "pack", "change"), 0.58),
        (("extra_blessing", "pack", "change", "pack", "change"), 0.21),
        (("pack", "extra_blessing", "change", "pack", "change"), 0.21),
    )
    # 77 局严格去跨轮锁槽实证（5 槽日志 27/54 = 50.0%，全 77 局 46/99 = 46.5%，单页至多 1 张 0/99，
    # 槽位分布 10:12:5 ≈ 20%/20%/10%，4 张额外祝福等权 25%）：开启 official_shop_weights_v2=True 时生效。
    post_full_shelf_templates_5_v2: Tuple[
        Tuple[Tuple[str, str, str, str, str], float], ...
    ] = (
        (("pack", "pack", "change", "pack", "change"), 0.50),
        (("extra_blessing", "pack", "change", "pack", "change"), 0.20),
        (("pack", "extra_blessing", "change", "pack", "change"), 0.20),
        (("pack", "pack", "extra_blessing", "pack", "change"), 0.10),
    )
    pack_types: Tuple[str, ...] = (
        "大牌牌包",
        "小牌牌包",
        "肖像牌包",
        "黑桃牌包",
        "红桃牌包",
        "方块牌包",
        "梅花牌包",
    )
    change_card_types: Tuple[str, ...] = ("附术变化", "花色变化", "随机变化")
    # 77 局 5 槽实证：槽 4（无论未满槽或满槽，n=560）严格 0% 附术变化，仅 50/50 刷花色变化与随机变化；
    # 附术变化仅出现在满 4 常规槽后的槽 2（与花色/随机严格 1/3 等权，n=58）。
    slot4_change_card_types: Tuple[str, ...] = ("花色变化", "随机变化")
    # None 保持向后兼容（若 official_shop_weights_v2=True 且为 None，则按 77 局分槽隔离规则抽取）。
    change_card_weights: Optional[Tuple[float, ...]] = None
    change_card_weights_v2: Tuple[float, ...] = (0.105, 0.447, 0.448)
    # 77 局严格去锁 + 无漏记检验版官服商店结构开关（默认 False 保证全部历史单测零漂移）：
    # 启用全部 100% 实锤官服结构规律：R1 9/12/4、R2 槽 0 100% 4 经济、R2+ 槽 1 100% 流派等权、
    # R3+ 6 张终极解锁、满 4 槽 50% 额外祝福(20/20/10)、附术变化仅出满槽槽 2、祝福同槽同位防重。
    official_shop_weights_v2: bool = False
    # 训练专用课程表开关（默认空/None，对正常对局与单测零影响）
    training_banned_blessing_ids: Tuple[str, ...] = ()
    training_forced_r1_arch_by_seat: Optional[Dict[int, str]] = None

    win_gold_by_round: Dict[int, int] = field(
        default_factory=lambda: {
            1: 6,
            2: 6,
            3: 6,
            4: 6,
            5: 6,
            6: 8,
            7: 9,
            8: 10,
        }
    )

    table_turn_mode: str = "sequential"  # "sequential" | "simultaneous" | "turn_sync"
    shared_starter_deck_52: bool = True  # 官方玩法简介-一：4 人从同一副 52 张牌无放回各抽 10 张
    max_rounds: int = 20  # 官方实机确认：总轮次上限 20 轮，打满 20 轮按剩余萝卜血量判胜
    # 官方实机确认：单轮手牌上限 15 张、出牌轮次上限 19 次，第 19 次结束后强制进入轮次结算与下一轮商店；<=0 表示不限制。
    max_table_turns_per_round: int = 19
    max_shop_actions_per_round: int = 30
    # "m1" | "m2" | "all" | "full51"（"full51" 直接开放全部 51 条祝福，含 value_inflation / gold_proliferation）
    blessing_pool_mode: str = "m2"
    # "uniform"（默认向后兼容） | "official_r1_r2"（15 局实机日志还原的 R1 起始 25 祝福池 + R2+ 全 47 解锁池）
    blessing_pool_tiering: str = "uniform"
    m1_implemented_only: bool = False

    # --- 商店限时与分动作动画耗时预算（M2-E 实机还原） ---
    # 实机商店 90 秒倒计时；可改为 60.0 或设 shop_time_limit_enabled=False 做消融。
    shop_time_limit_enabled: bool = True
    shop_time_budget_sec: float = 90.0
    shop_action_time_costs: Dict[str, float] = field(
        default_factory=lambda: {
            "lock": 0.3,
            "refresh": 1.0,
            "buy_blessing": 1.2,
            "buy_suit_blessing": 2.2,
            "buy_pack": 3.0,
            "buy_change": 4.5,
        }
    )

    terminal_rank_rewards: Tuple[float, float, float, float] = (1.0, 0.25, -0.35, -0.90)
    step_reward_shaping: bool = False

    # --- 2. 第 6 节全部 8 项待实机确认规则开关 [待实机标定] ---
    loser_gold_mode: str = "rank_gradient"  # "rank_gradient" | "flat_loser"（官方「轮次排名」确认）
    # 实机确认：只要场上至少有 1 名未爆牌赢家，所有爆牌者不按名次顺延，固定只拿保底 3 金（全员爆牌待实测）。
    busted_gold_when_winner_exists: int = 3
    tie_top_damage_mode: str = "no_damage"  # "no_damage" | "strict_unique_winner" | "all_bust_no_damage"
    refresh_cost_cap: Optional[int] = 3  # 已实机确认（连续刷新 4 次仍封顶 3 金，2026-12-23 实测）；保留 None 不封顶能力用于消融
    # "real" = 实机逐项规则（黄金/王国单次消耗，多彩/回溯永久保留）
    # "permanent" / "single_use" = 旧消融开关，保持 100% 向后兼容
    enchantment_persistence: str = "real"
    enchantment_consumable: Dict[str, bool] = field(
        default_factory=lambda: {
            "gold": True,
            "kingdom": True,
            "wild": False,
            "rewind": False,
        }
    )
    rewind_keeps_on_draw_effects: bool = True  # 官方实机：回溯弃置仍保留抽牌瞬间已触发收益；False 仅用于消融对比
    goliath_rule: Dict[str, bool] = field(
        default_factory=lambda: {"include_ace": False, "can_bust": True}  # 官方「玩法简介-二」确认 2~10 为数字牌
    )
    bluff_high_decay_per_draw: int = 5
    disarmament_rewind_order: str = "rewind_before_fifo"  # "rewind_before_fifo" | "fifo_before_rewind"
    unverified_blessings_enabled: bool = False

    def is_enchantment_consumed(self, ench: str) -> bool:
        """按实机持久性规则判断某附术触发后是否立即消耗为普通牌。"""
        key = (ench or "").strip().lower()
        if self.enchantment_persistence == "permanent":
            return False
        if self.enchantment_persistence == "single_use":
            return True
        return bool(self.enchantment_consumable.get(key, False))

    def win_gold_for_round(self, round_num: int) -> int:
        if round_num in self.win_gold_by_round:
            return self.win_gold_by_round[round_num]
        if round_num <= 5:
            return self.win_gold_by_round.get(5, 6)
        max_defined = max(self.win_gold_by_round.keys()) if self.win_gold_by_round else 8
        if round_num >= max_defined:
            return self.win_gold_by_round.get(max_defined, 10)
        # Fallback interpolation for any missing key
        for r in range(round_num, 0, -1):
            if r in self.win_gold_by_round:
                return self.win_gold_by_round[r]
        return 6

    def failure_penalty(self, round_num: int) -> int:
        return failure_penalty(round_num)
