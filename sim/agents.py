from __future__ import annotations

from collections import Counter
import random
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union

from core.models import Card, GameState, Suit, calc_hand_value, is_hand_flush, is_hand_portrait_only
from core.shop_advisor import BlessingDB, analyze_build, evaluate_shop_plan
from core.solver import solve_turn
from sim.blessings_engine import CHOOSE_SUIT_ORDER, SUIT_CHOICE_BLESSINGS, count_hand_suits, is_card_wild
from sim.env import WitchcraftBrawlEnv, observation_to_game_state
from sim.state import Action, ActionType, PlayerObservation


class Policy(Protocol):
    def select_action(
        self,
        obs: PlayerObservation,
        legal_actions: list[Action],
        rng: random.Random,
    ) -> Action: ...


class RandomBot:
    """均匀随机合法动作基线。"""

    def select_action(
        self,
        obs: PlayerObservation,
        legal_actions: list[Action],
        rng: random.Random,
    ) -> Action:
        return rng.choice(legal_actions)


def _simulate_card_addition(
    obs: PlayerObservation,
    hand: List[Card],
    limit: int,
    card: Card,
    bluff_decay: int = 5,
    on_draw_already_applied: bool = False,
) -> Tuple[List[Card], int]:
    """仅用于 HeuristicBot 预演候选牌对 solve_turn 输入 GameState 的影响。"""
    new_hand = list(hand)
    new_limit = limit
    blessings = set(obs.blessing_ids)
    if "disarmament" in blessings and len(new_hand) >= 3:
        new_hand.pop(0)
    new_hand.append(card)
    if not on_draw_already_applied:
        if card.enchantment == "kingdom":
            new_limit += 3
        if "siege_city" in blessings and card.rank in ("8", "9", "10"):
            new_limit += 4
        if "crimson_form" in blessings:
            if is_card_wild(card):
                new_limit += 2
            elif card.suit in (Suit.HEARTS, Suit.DIAMONDS):
                new_limit += 1
        if "dark_humor" in blessings:
            if is_card_wild(card):
                new_limit += 2
            elif card.suit in (Suit.SPADES, Suit.CLUBS):
                new_limit += 1
        if "grow_strong" in blessings:
            target = obs.blessing_params.get("grow_strong_suit")
            if is_card_wild(card) or (target is not None and card.suit.value == target):
                new_limit += 1
        if "bluff_high" in blessings:
            new_limit = max(1, new_limit - max(0, bluff_decay))
    if "kings_portrait" in blessings and is_hand_portrait_only(new_hand):
        new_limit += 3
    return new_hand, new_limit


_NUM_RANKS = frozenset({"2", "3", "4", "5", "6", "7", "8", "9", "10"})


class HeuristicBot:
    """直接调用 core.solver.solve_turn 与 core.shop_advisor.evaluate_shop_plan 的强基线 Bot。"""

    def __init__(self, db: BlessingDB, env: Optional[WitchcraftBrawlEnv] = None) -> None:
        self.db = db
        self.env = env

    def _to_gs(self, obs: PlayerObservation) -> GameState:
        if self.env is not None:
            return self.env.to_game_state(obs.seat)
        return observation_to_game_state(obs, self.db)

    def select_action(
        self,
        obs: PlayerObservation,
        legal_actions: list[Action],
        rng: random.Random,
    ) -> Action:
        if len(legal_actions) == 1:
            return legal_actions[0]

        gs = self._to_gs(obs)

        if obs.phase == "TABLE":
            if obs.pending_choice is not None:
                if obs.pending_choice.kind == "TABLE_REWIND":
                    return self._decide_rewind(obs, gs, legal_actions)
                if obs.pending_choice.kind == "TABLE_ENLIST":
                    return self._decide_enlist(obs, gs, legal_actions)
            return self._decide_table_main(obs, gs, legal_actions)

        if obs.phase == "SHOP":
            if obs.pending_choice is not None:
                if obs.pending_choice.kind == "SHOP_PACK":
                    return self._decide_pack(obs, gs, legal_actions)
                if obs.pending_choice.kind == "SHOP_TARGET":
                    return self._decide_target(obs, gs, legal_actions)
                if obs.pending_choice.kind == "SHOP_CHANGE_EFFECT":
                    return self._decide_change_effect(obs, gs, legal_actions)
                if obs.pending_choice.kind == "SHOP_CHOOSE_SUIT":
                    return self._decide_choose_suit(obs, gs, legal_actions)
            return self._decide_shop_main(obs, gs, legal_actions)

        return legal_actions[0]

    def _settlement_extra_bonus(self, obs: PlayerObservation) -> int:
        extra = 0
        if "full_roster" in obs.blessing_ids:
            extra += (len(obs.deck_cards) // 5) * 2
        if "attrition" in obs.blessing_ids:
            extra += len(obs.deck_cards) // 3
        return extra

    def _eval_hand_settled(
        self,
        obs: PlayerObservation,
        hand: List[Card],
        raw_score: int,
        extra_points: int,
    ) -> int:
        extra = extra_points + self._settlement_extra_bonus(obs)
        if "cluster_flush" in obs.blessing_ids and is_hand_flush(hand):
            extra += 6
        if "parade_float" in obs.blessing_ids:
            extra += count_hand_suits(hand)
        if (
            "three_demon_kings" in obs.blessing_ids
            and len(hand) == 3
            and {c.rank for c in hand} == {"J", "Q", "K"}
        ):
            return 66 + extra
        final_pts = raw_score + extra
        if "liberation_of_7" in obs.blessing_ids and raw_score == 21:
            final_pts *= 2
        return final_pts

    def _decide_table_goliath_or_bluff(
        self,
        obs: PlayerObservation,
        gs: GameState,
        legal_actions: list[Action],
    ) -> Action:
        draw_act = Action(ActionType.DRAW)
        stand_act = Action(ActionType.STAND)
        if draw_act not in legal_actions or not obs.remaining_deck:
            return stand_act if stand_act in legal_actions else legal_actions[0]

        goliath_rule = (
            self.env.config.goliath_rule
            if self.env is not None
            else {"include_ace": False, "can_bust": True}
        )
        include_ace = bool(goliath_rule.get("include_ace", False))
        can_bust = bool(goliath_rule.get("can_bust", True))
        bluff_decay = self.env.config.bluff_high_decay_per_draw if self.env is not None else 5
        has_goliath = "goliath" in obs.blessing_ids

        stand_settled = self._eval_hand_settled(
            obs, obs.hand, obs.current_score, obs.round_extra_points
        )
        opp_scores = [
            o.settled_visible_score
            for o in gs.opponents.values()
            if (not o.is_busted) and o.settled_visible_score is not None
        ]
        max_opp = max(opp_scores) if opp_scores else None
        all_opps_decided = bool(gs.opponents) and all(
            o.is_busted or (o.decision_done and o.settled_visible_score is not None)
            for o in gs.opponents.values()
        )
        if all_opps_decided and (max_opp is None or stand_settled > max_opp):
            return stand_act if stand_act in legal_actions else legal_actions[0]

        bust_cnt = 0
        ev_sum = 0.0
        revive_avail = ("revive_buff" in obs.blessing_ids) and (not obs.revive_used_this_round)
        revive_val = 2.0 if (revive_avail and obs.hp_carrot > obs.failure_penalty) else 0.0
        for c in obs.remaining_deck:
            nh, nlim = _simulate_card_addition(obs, obs.hand, obs.round_limit, c, bluff_decay=bluff_decay)
            g_hit = has_goliath and ((c.rank in _NUM_RANKS) or (include_ace and c.is_ace))
            nbonus = obs.round_score_bonus + (10 if (g_hit and can_bust) else 0)
            nextra = obs.round_extra_points + (10 if (g_hit and not can_bust) else 0)
            nscore = calc_hand_value(nh, nlim - nbonus) + nbonus
            gold_ev = 0.35 if c.enchantment == "gold" else 0.0

            if nscore > nlim:
                if c.enchantment == "rewind":
                    ev_sum += float(stand_settled) + gold_ev
                elif "tyrant" in obs.blessing_ids and (nscore - nlim) >= 9 and nscore <= nlim + 10:
                    ev_sum += float(self._eval_hand_settled(obs, nh, nscore, nextra)) + gold_ev
                elif "elegy_of_7" in obs.blessing_ids and nscore <= 24:
                    ev_sum += float(self._eval_hand_settled(obs, nh, 21, obs.round_extra_points)) + gold_ev
                elif "fate_knot" in obs.blessing_ids:
                    ev_sum += float(stand_settled) + gold_ev
                elif revive_avail and nscore <= nlim + 2:
                    ev_sum += float(self._eval_hand_settled(obs, nh, nscore, nextra)) + gold_ev + 1.5
                else:
                    bust_cnt += 1
                    ev_sum += revive_val + gold_ev
            else:
                ev_sum += float(self._eval_hand_settled(obs, nh, nscore, nextra)) + gold_ev

        n = len(obs.remaining_deck)
        bust_prob = bust_cnt / n
        draw_ev = ev_sum / n

        if max_opp is not None and stand_settled < max_opp:
            if bust_prob <= 0.65 and draw_ev >= float(stand_settled) * 0.7:
                return draw_act
        if bust_prob <= 0.35 and draw_ev > float(stand_settled) + 0.3:
            return draw_act
        return stand_act if stand_act in legal_actions else legal_actions[0]

    def _decide_table_main(
        self, obs: PlayerObservation, gs: GameState, legal_actions: list[Action]
    ) -> Action:
        draw_act = Action(ActionType.DRAW)
        stand_act = Action(ActionType.STAND)
        if draw_act not in legal_actions:
            return stand_act if stand_act in legal_actions else legal_actions[0]
        if "goliath" in obs.blessing_ids or "bluff_high" in obs.blessing_ids:
            return self._decide_table_goliath_or_bluff(obs, gs, legal_actions)
        deck_extra = self._settlement_extra_bonus(obs)
        if deck_extra:
            gs.extra_points += deck_extra
        res = solve_turn(gs)
        if res.recommendation in ("DRAW", "RISK_DRAW"):
            return draw_act
        return stand_act if stand_act in legal_actions else legal_actions[0]

    def _decide_rewind(
        self,
        obs: PlayerObservation,
        gs: GameState,
        legal_actions: list[Action],
    ) -> Action:
        card = obs.pending_choice.cards[0]  # type: ignore[union-attr]
        keep_act = Action(ActionType.REWIND_KEEP)
        disc_act = Action(ActionType.REWIND_DISCARD)
        bluff_decay = self.env.config.bluff_high_decay_per_draw if self.env is not None else 5
        goliath_rule = self.env.config.goliath_rule if self.env is not None else {"include_ace": False, "can_bust": True}
        has_goliath = "goliath" in obs.blessing_ids
        g_hit = has_goliath and ((card.rank in _NUM_RANKS) or (bool(goliath_rule.get("include_ace", False)) and card.is_ace))
        can_bust = bool(goliath_rule.get("can_bust", True))
        keep_bonus = obs.round_score_bonus + (10 if (g_hit and can_bust) else 0)

        # TABLE_REWIND 阶段 obs.round_limit 已包含 on_card_drawn 上限收益；
        # 预演 REWIND_KEEP 时只补 on_card_kept（列王等），避免重复叠加。
        keep_hand, keep_lim = _simulate_card_addition(
            obs,
            gs.hand,
            gs.point_limit,
            card,
            bluff_decay=bluff_decay,
            on_draw_already_applied=True,
        )
        keep_score = calc_hand_value(keep_hand, keep_lim - keep_bonus) + keep_bonus
        if keep_score > keep_lim:
            # 除非暴君直接抬上限不爆，否则回溯直接弃置防爆
            if not (
                "tyrant" in obs.blessing_ids
                and (keep_score - keep_lim) >= 9
                and keep_score <= keep_lim + 10
            ):
                return disc_act if disc_act in legal_actions else legal_actions[0]
        if has_goliath or "bluff_high" in obs.blessing_ids:
            if keep_act in legal_actions:
                return keep_act
            return disc_act if disc_act in legal_actions else legal_actions[0]

        keep_gs = GameState(
            round_num=gs.round_num,
            turn_num=gs.turn_num,
            failure_penalty=gs.failure_penalty,
            hp_carrot=gs.hp_carrot,
            hp_max=gs.hp_max,
            gold=gs.gold,
            point_limit=keep_lim,
            extra_points=gs.extra_points,
            current_score_ocr=keep_score,
            hand=keep_hand,
            hand_suits_known=True,
            remaining_deck=list(gs.remaining_deck),
            discarded=list(gs.discarded) + ([gs.hand[0]] if ("disarmament" in obs.blessing_ids and len(gs.hand) >= 3) else []),
            blessing_ids=list(gs.blessing_ids),
            blessing_names=list(gs.blessing_names),
            opponents=gs.opponents,
        )
        res_keep = solve_turn(keep_gs)
        res_disc = solve_turn(gs)

        keep_val = max(float(res_keep.stand_final_score), res_keep.draw_expected_score)
        disc_val = max(float(res_disc.stand_final_score), res_disc.draw_expected_score)
        if keep_val >= disc_val and keep_act in legal_actions:
            return keep_act
        return disc_act if disc_act in legal_actions else legal_actions[0]

    def _decide_enlist(
        self,
        obs: PlayerObservation,
        gs: GameState,
        legal_actions: list[Action],
    ) -> Action:
        cards = obs.pending_choice.cards  # type: ignore[union-attr]
        best_action = legal_actions[0]
        best_val = -1e9
        bluff_decay = self.env.config.bluff_high_decay_per_draw if self.env is not None else 5
        goliath_rule = self.env.config.goliath_rule if self.env is not None else {"include_ace": False, "can_bust": True}
        has_goliath = "goliath" in obs.blessing_ids
        can_bust = bool(goliath_rule.get("can_bust", True))
        include_ace = bool(goliath_rule.get("include_ace", False))
        for act in legal_actions:
            if act.kind != ActionType.ENLIST_PICK or act.arg is None:
                continue
            card = cards[act.arg]
            others = [c for j, c in enumerate(cards) if j != act.arg]
            cand_hand, cand_lim = _simulate_card_addition(obs, gs.hand, gs.point_limit, card, bluff_decay=bluff_decay)
            g_hit = has_goliath and ((card.rank in _NUM_RANKS) or (include_ace and card.is_ace))
            cand_bonus = obs.round_score_bonus + (10 if (g_hit and can_bust) else 0)
            cand_score = calc_hand_value(cand_hand, cand_lim - cand_bonus) + cand_bonus

            if cand_score > cand_lim and card.enchantment != "rewind":
                val = -500.0 - float(cand_score - cand_lim)
            elif has_goliath or "bluff_high" in obs.blessing_ids:
                val = float(
                    self._eval_hand_settled(
                        obs,
                        cand_hand,
                        cand_score if cand_score <= cand_lim else obs.current_score,
                        obs.round_extra_points + (10 if (g_hit and not can_bust) else 0),
                    )
                )
                if card.enchantment == "gold":
                    val += 3.0
                elif card.enchantment == "rewind":
                    val += 2.0
            else:
                if card.enchantment == "rewind":
                    cand_gs = GameState(
                        round_num=gs.round_num,
                        turn_num=gs.turn_num,
                        failure_penalty=gs.failure_penalty,
                        hp_carrot=gs.hp_carrot,
                        hp_max=gs.hp_max,
                        gold=gs.gold,
                        point_limit=gs.point_limit,
                        extra_points=gs.extra_points,
                        current_score_ocr=gs.current_score_ocr,
                        hand=list(gs.hand),
                        hand_suits_known=True,
                        remaining_deck=list(gs.remaining_deck) + others,
                        discarded=list(gs.discarded),
                        blessing_ids=list(gs.blessing_ids),
                        blessing_names=list(gs.blessing_names),
                        opponents=gs.opponents,
                    )
                else:
                    cand_gs = GameState(
                        round_num=gs.round_num,
                        turn_num=gs.turn_num,
                        failure_penalty=gs.failure_penalty,
                        hp_carrot=gs.hp_carrot,
                        hp_max=gs.hp_max,
                        gold=gs.gold,
                        point_limit=cand_lim,
                        extra_points=gs.extra_points,
                        current_score_ocr=cand_score,
                        hand=cand_hand,
                        hand_suits_known=True,
                        remaining_deck=list(gs.remaining_deck) + others,
                        discarded=list(gs.discarded),
                        blessing_ids=list(gs.blessing_ids),
                        blessing_names=list(gs.blessing_names),
                        opponents=gs.opponents,
                    )
                res = solve_turn(cand_gs)
                val = max(float(res.stand_final_score), res.draw_expected_score)
                if card.enchantment == "gold":
                    val += 3.0
                elif card.enchantment == "rewind":
                    val += 2.0
            if val > best_val:
                best_val = val
                best_action = act
        return best_action

    def _decide_shop_main(
        self,
        obs: PlayerObservation,
        gs: GameState,
        legal_actions: list[Action],
    ) -> Action:
        plan = evaluate_shop_plan(gs, self.db)
        buyable = {a.arg for a in legal_actions if a.kind == ActionType.BUY_SLOT and a.arg is not None}
        lockable = {a.arg for a in legal_actions if a.kind == ActionType.TOGGLE_LOCK and a.arg is not None}
        slots_left = max(0, plan.diagnosis.slots_max - plan.diagnosis.slots_used)

        # 1. 必买 / 强烈推荐
        for rec in plan.recommendations:
            if rec.action in ("必买", "强烈推荐") and rec.slot_index in buyable:
                return Action(ActionType.BUY_SLOT, rec.slot_index)

        # 2. 买不起先锁定（仅锁尚未锁定的槽位，防止死循环）
        for rec in plan.recommendations:
            if (
                rec.action == "买不起先锁定"
                and rec.slot_index in lockable
                and not obs.shop_locked[rec.slot_index]
            ):
                return Action(ActionType.TOGGLE_LOCK, rec.slot_index)

        # 3. 推荐项：满槽或资金充足时积极买牌包/变化卡；常规槽仅剩1格时避免买弱过渡件
        for rec in plan.recommendations:
            if rec.action == "推荐" and rec.slot_index in buyable:
                if rec.occupies_slot:
                    if slots_left >= 2 and rec.score >= 6.5:
                        return Action(ActionType.BUY_SLOT, rec.slot_index)
                else:
                    if slots_left == 0 or obs.gold >= 7 or obs.round_num >= 4 or rec.score >= 6.8:
                        return Action(ActionType.BUY_SLOT, rec.slot_index)

        # 4. 免费刷新优先白嫖（只要存在未锁定槽位）
        refresh_act = Action(ActionType.REFRESH)
        if refresh_act in legal_actions:
            has_unlocked = any(
                (it is not None) and (not obs.shop_locked[i])
                for i, it in enumerate(obs.shop_items)
            )
            if obs.shop_refresh_cost == 0 and has_unlocked:
                return refresh_act
            if (
                slots_left > 0
                and not any(obs.shop_locked)
                and obs.gold >= 6 + obs.shop_refresh_cost
                and obs.shop_refresh_cost <= 2
            ):
                return refresh_act

        # 5. 若仍有廉价不占槽牌包且余钱充裕或已满槽，顺手补牌
        for rec in plan.recommendations:
            if (
                not rec.occupies_slot
                and rec.slot_index in buyable
                and rec.score >= 5.5
                and (slots_left == 0 or obs.gold >= 8)
            ):
                return Action(ActionType.BUY_SLOT, rec.slot_index)

        finish_act = Action(ActionType.FINISH_SHOP)
        return finish_act if finish_act in legal_actions else legal_actions[0]

    def _decide_pack(
        self,
        obs: PlayerObservation,
        gs: GameState,
        legal_actions: list[Action],
    ) -> Action:
        diag = analyze_build(gs, self.db)
        arch = diag.primary_route.arch_id
        dom_suit = diag.dominant_suit
        cards = obs.pending_choice.cards  # type: ignore[union-attr]
        bound_suits = set()
        if "converge_suit" in obs.blessing_ids and obs.blessing_params.get("converge_suit"):
            bound_suits.add(obs.blessing_params["converge_suit"])
        if "morph_suit" in obs.blessing_ids and obs.blessing_params.get("morph_suit"):
            bound_suits.add(obs.blessing_params["morph_suit"])
        if "grow_strong" in obs.blessing_ids and obs.blessing_params.get("grow_strong_suit"):
            bound_suits.add(obs.blessing_params["grow_strong_suit"])

        best_act = Action(ActionType.PACK_SKIP)
        best_score = 0.2 if (arch in ("portrait", "all_seven") and len(obs.deck_cards) >= 8) else -999.0

        for act in legal_actions:
            if act.kind != ActionType.PACK_PICK or act.arg is None:
                continue
            c = cards[act.arg]
            sc = 1.0
            if c.enchantment:
                sc += 2.0
            if bound_suits and (is_card_wild(c) or c.suit.value in bound_suits):
                sc += 3.0
            if arch == "flush":
                if is_card_wild(c) or (dom_suit and c.suit.cn_name == dom_suit):
                    sc += 4.0
            elif arch == "scavenger_big":
                if c.rank in ("8", "9", "10"):
                    sc += 3.5
                elif c.is_portrait and "three_demon_kings" in obs.blessing_ids:
                    sc -= 2.0
            elif arch == "portrait":
                if c.is_portrait:
                    sc += 5.0
                else:
                    sc -= 2.0
            elif arch == "all_seven":
                if c.rank == "7":
                    sc += 5.0
                elif c.rank in ("6", "8"):
                    sc += 1.5
                else:
                    sc -= 2.0
            elif arch == "goliath_aggro":
                if not c.is_portrait:
                    sc += 2.0
            else:
                if c.rank in ("8", "9", "10", "A"):
                    sc += 1.2
                elif c.rank == "7":
                    sc += 0.8

            if sc > best_score:
                best_score = sc
                best_act = act

        if best_act in legal_actions:
            return best_act
        return legal_actions[0]

    def _decide_choose_suit(
        self,
        obs: PlayerObservation,
        gs: GameState,
        legal_actions: list[Action],
    ) -> Action:
        """选花色祝福（变形/汇聚/壮大）主动选色决策。

        综合权重：
        1. 牌库各花色数量；
        2. 已有祝福绑定的主花色（强对齐同色）；
        3. crimson_form 偏 ♥/♦、dark_humor 偏 ♠/♣ 的协同权重；
        4. 当前待选祝福本身的引擎适配（converge_suit/grow_strong 偏牌库最多花色）。
        """
        suit_actions: Dict[int, Action] = {}
        for act in legal_actions:
            if act.kind == ActionType.CHOOSE_SUIT and act.arg is not None and 0 <= act.arg < 4:
                suit_actions[int(act.arg)] = act
        if not suit_actions:
            return legal_actions[0]

        concrete = [
            c for c in obs.deck_cards if c.suit != Suit.WILD and c.enchantment != "wild"
        ]
        counts = Counter(c.suit.value for c in concrete)
        scores: Dict[str, float] = {
            s.value: float(counts.get(s.value, 0)) for s in CHOOSE_SUIT_ORDER
        }

        # 已绑定主花色（若已有 converge_suit/morph_suit/grow_strong 绑过某色则强烈对齐同色）
        bound_suits: set[str] = set()
        pending_meta = obs.pending_choice.meta if obs.pending_choice is not None else {}
        pending_bid = str(pending_meta.get("blessing_id", ""))
        for bid, param_key in SUIT_CHOICE_BLESSINGS.items():
            if bid == pending_bid:
                continue
            val = obs.blessing_params.get(param_key)
            if bid in obs.blessing_ids and val:
                bound_suits.add(str(val))
        for val in bound_suits:
            if val in scores:
                scores[val] += 6.0

        blessings = set(obs.blessing_ids)
        if "crimson_form" in blessings:
            scores[Suit.HEARTS.value] += 1.5
            scores[Suit.DIAMONDS.value] += 1.5
        if "dark_humor" in blessings:
            scores[Suit.SPADES.value] += 1.5
            scores[Suit.CLUBS.value] += 1.5
        # 变形：把非目标花色牌转成目标花色，目标花色占比越高越集中；
        # 汇聚/壮大：抽到目标花色触发上限+1&金+1，同样优先牌库最多花色。
        if pending_bid in ("converge_suit", "grow_strong", "morph_suit"):
            top_count = max(counts.values()) if counts else 0
            for s in CHOOSE_SUIT_ORDER:
                if counts.get(s.value, 0) == top_count and top_count > 0:
                    scores[s.value] += 0.6

        best_idx = 0
        best_score = float("-inf")
        for idx in sorted(suit_actions.keys()):
            val = CHOOSE_SUIT_ORDER[idx].value
            sc = scores.get(val, 0.0)
            if sc > best_score + 1e-9:
                best_score = sc
                best_idx = idx
        return suit_actions[best_idx]

    def _decide_target(
        self,
        obs: PlayerObservation,
        gs: GameState,
        legal_actions: list[Action],
    ) -> Action:
        change_title = str(obs.pending_choice.meta.get("change_title", ""))  # type: ignore[union-attr]
        diag = analyze_build(gs, self.db)
        arch = diag.primary_route.arch_id
        dom_suit = diag.dominant_suit
        pending = obs.pending_choice  # type: ignore[union-attr]
        deck_indices = list(pending.meta.get("deck_indices", []))
        card_by_deck_idx: Dict[int, Card] = {}
        for pos, deck_idx in enumerate(deck_indices):
            if pos < len(pending.cards):
                card_by_deck_idx[int(deck_idx)] = pending.cards[pos]

        skip_act = Action(ActionType.SELECT_CARD_SKIP)
        best_act = skip_act if skip_act in legal_actions else legal_actions[0]
        best_score = 0.0
        for act in legal_actions:
            if act.kind != ActionType.SELECT_CARD or act.arg is None:
                continue
            c = card_by_deck_idx.get(int(act.arg))
            if c is None and 0 <= int(act.arg) < len(pending.cards):
                c = pending.cards[int(act.arg)]
            if c is None:
                continue
            sc = 0.0
            if "附术" in change_title:
                if c.enchantment is None:
                    sc += 10.0
                if arch == "scavenger_big" and c.rank in ("8", "9", "10"):
                    sc += 2.0
                elif arch == "portrait" and c.is_portrait:
                    sc += 2.0
                elif arch == "all_seven" and c.rank == "7":
                    sc += 2.0
            elif "花色" in change_title:
                if dom_suit and c.suit.cn_name != dom_suit and not is_card_wild(c):
                    sc += 8.0
                elif not is_card_wild(c):
                    sc += 1.0
            else:
                # 随机变化：优先洗掉偏离流派的弱牌
                if arch == "portrait" and not c.is_portrait:
                    sc += 8.0
                elif arch == "all_seven" and c.rank != "7":
                    sc += 8.0
                elif arch == "scavenger_big" and c.rank in ("2", "3", "4", "5"):
                    sc += 6.0
                else:
                    sc += 1.0 / max(1, c.base_value)
                if c.enchantment is None:
                    sc += 1.0
            if sc > best_score + 1e-9:
                best_score = sc
                best_act = act
        return best_act if best_act in legal_actions else legal_actions[0]

    def _decide_change_effect(
        self,
        obs: PlayerObservation,
        gs: GameState,
        legal_actions: list[Action],
    ) -> Action:
        pending = obs.pending_choice  # type: ignore[union-attr]
        effects = list(pending.meta.get("effects", []))
        target = pending.cards[0] if pending.cards else None
        if target is None:
            skip = Action(ActionType.CHANGE_EFFECT_SKIP)
            return skip if skip in legal_actions else legal_actions[0]

        diag = analyze_build(gs, self.db)
        arch = diag.primary_route.arch_id
        dom_suit = diag.dominant_suit
        bound_suits = set()
        for bid, key in (
            ("converge_suit", "converge_suit"),
            ("morph_suit", "morph_suit"),
            ("grow_strong", "grow_strong_suit"),
        ):
            if bid in obs.blessing_ids and obs.blessing_params.get(key):
                bound_suits.add(str(obs.blessing_params[key]))

        skip_act = Action(ActionType.CHANGE_EFFECT_SKIP)
        best_act = skip_act if skip_act in legal_actions else legal_actions[0]
        best_score = 0.0
        for act in legal_actions:
            if act.kind != ActionType.CHANGE_EFFECT_PICK or act.arg is None:
                continue
            if act.arg < 0 or act.arg >= len(effects):
                continue
            eff = effects[act.arg]
            if not isinstance(eff, (list, tuple)) or len(eff) < 3:
                continue
            kind, value, _label = str(eff[0]), str(eff[1]), str(eff[2])
            sc = 0.0
            if kind == "delete":
                if len(obs.deck_cards) <= 1:
                    sc -= 10.0
                elif arch == "portrait":
                    sc += 6.0 if not target.is_portrait else -6.0
                elif arch == "all_seven":
                    sc += 5.0 if target.rank != "7" else -6.0
                elif arch in ("flush", "scavenger_big", "goliath_aggro"):
                    sc += 1.0 if (not target.is_portrait or target.rank in ("2", "3", "4")) else -0.5
                else:
                    sc += 0.5
            elif kind == "rank":
                if value == "7":
                    if arch == "all_seven":
                        sc += 6.0
                    elif target.rank == "7":
                        sc -= 1.0
                    else:
                        sc += 0.3
                elif value == "A":
                    if arch == "goliath_aggro":
                        sc -= 2.0
                    elif arch == "all_seven":
                        sc -= 1.0
                    elif target.is_ace:
                        sc -= 0.5
                    else:
                        sc += 1.2
            elif kind == "suit":
                suit_val = value
                suit_cn = {
                    "spades": "黑桃",
                    "hearts": "红桃",
                    "diamonds": "方块",
                    "clubs": "梅花",
                }.get(suit_val, suit_val)
                if is_card_wild(target):
                    sc -= 2.0
                elif dom_suit is not None and suit_cn == dom_suit:
                    sc += 5.5 if arch == "flush" else 2.0
                elif arch == "flush":
                    sc -= 2.0
                elif suit_val in bound_suits:
                    sc += 4.0
                elif target.suit.cn_name == suit_cn:
                    sc -= 1.0
                else:
                    sc += 0.4
            elif kind == "enchant":
                if target.enchantment == value:
                    sc -= 1.0
                else:
                    if value == "gold":
                        sc += 2.5
                    elif value == "kingdom":
                        sc += 2.0
                    elif value == "wild":
                        if (
                            arch == "flush"
                            or "crimson_form" in obs.blessing_ids
                            or "dark_humor" in obs.blessing_ids
                            or bound_suits
                        ):
                            sc += 5.0
                        else:
                            sc += 2.2
                    elif value == "rewind":
                        if arch == "portrait" or arch == "all_seven":
                            sc += 5.0
                        else:
                            sc += 2.4
            if sc > best_score + 1e-9:
                best_score = sc
                best_act = act
        return best_act if best_act in legal_actions else legal_actions[0]


def run_match(
    env: WitchcraftBrawlEnv,
    policies: Union[Sequence[Policy], Dict[int, Policy]],
    seed: int,
    invariant_checker: Optional[Callable[[WitchcraftBrawlEnv], None]] = None,
) -> Dict[str, Any]:
    """运行一局完整 4 人对局并返回统计摘要。"""
    state = env.reset(seed)
    action_rng = random.Random(seed ^ 0x5F3759DF)
    total_rewards: Dict[int, float] = {s: 0.0 for s in range(env.config.num_players)}
    steps = 0

    if invariant_checker is not None:
        invariant_checker(env)

    while not state.done:
        seat = env.current_actor()
        if seat is None:
            break
        legal = env.legal_actions(seat)
        if not legal:
            raise RuntimeError(f"Actor {seat} has no legal actions in non-terminal state.")
        obs = env.observe(seat, mode="public")
        policy = policies[seat]
        action = policy.select_action(obs, legal, action_rng)
        state, step_rewards, done, _info = env.step(seat, action)
        for s, r in step_rewards.items():
            total_rewards[s] = total_rewards.get(s, 0.0) + r
        steps += 1
        if invariant_checker is not None:
            invariant_checker(env)
        if done:
            break

    def _rank_key(p: Any) -> Tuple[int, int, int, int, int, int]:
        return (
            1 if p.alive else 0,
            p.hp_carrot,
            p.eliminated_round if p.eliminated_round is not None else 999,
            p.round_settled_score,
            p.gold,
            -p.seat,
        )

    ranked_players = sorted(state.players, key=_rank_key, reverse=True)
    rankings = {p.seat: idx + 1 for idx, p in enumerate(ranked_players)}

    return {
        "seed": seed,
        "rounds": state.round_num,
        "steps": steps,
        "winner_seats": list(state.winner_seats),
        "elimination_order": list(state.elimination_order),
        "rankings": rankings,
        "final_hp": {p.seat: p.hp_carrot for p in state.players},
        "final_gold": {p.seat: p.gold for p in state.players},
        "rewards": total_rewards,
    }
