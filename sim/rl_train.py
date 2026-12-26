from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from core.shop_advisor import BlessingDB
from sim.agents import HeuristicBot, RandomBot, run_match
from sim.config import SimRulesConfig
from sim.env import WitchcraftBrawlEnv
from sim.ismcts import _mask_casual_obs
from sim.rl_agent import ActorCriticNet, RLBot, RolloutSample
from sim.rl_features import ACTION_DIM, STATE_DIM

DEFAULT_DB_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "blessings.json"

# Worker-local cache so each process parses blessings.json only once
_WORKER_DB_CACHE: Dict[str, BlessingDB] = {}


def _get_worker_db(db_path: str) -> BlessingDB:
    db = _WORKER_DB_CACHE.get(db_path)
    if db is None:
        db = BlessingDB(Path(db_path))
        _WORKER_DB_CACHE[db_path] = db
    return db


def compute_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    dones: Optional[Sequence[bool]] = None,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """计算广义优势估计 (GAE) 与目标回报 (returns)。"""
    t_len = len(rewards)
    advantages = np.zeros(t_len, dtype=np.float64)
    gae = 0.0
    for t in reversed(range(t_len)):
        if dones is not None:
            non_terminal = 0.0 if dones[t] else 1.0
        else:
            non_terminal = 0.0 if t == t_len - 1 else 1.0
        next_val = 0.0 if (t == t_len - 1 or non_terminal == 0.0) else float(values[t + 1])
        delta = float(rewards[t]) + gamma * next_val * non_terminal - float(values[t])
        gae = delta + gamma * gae_lambda * non_terminal * gae
        advantages[t] = gae
    returns = advantages + np.asarray(values, dtype=np.float64)
    return advantages, returns


_SHOP_TIMER_PRESETS: Dict[str, Dict[str, Any]] = {
    "normal90": {
        "shop_time_limit_enabled": True,
        "shop_time_budget_sec": 90.0,
        "max_shop_actions_per_round": 30,
        "shop_action_time_costs": {
            "lock": 0.3,
            "refresh": 1.0,
            "buy_blessing": 1.2,
            "buy_suit_blessing": 2.2,
            "buy_pack": 3.0,
            "buy_change": 4.5,
        },
    },
    "strict60": {
        "shop_time_limit_enabled": True,
        "shop_time_budget_sec": 60.0,
        "max_shop_actions_per_round": 18,
        "shop_action_time_costs": {
            "lock": 0.5,
            "refresh": 1.8,
            "buy_blessing": 2.0,
            "buy_suit_blessing": 3.0,
            "buy_pack": 4.5,
            "buy_change": 6.5,
        },
    },
    "off": {
        "shop_time_limit_enabled": False,
        "shop_time_budget_sec": 90.0,
        "max_shop_actions_per_round": 30,
        "shop_action_time_costs": {
            "lock": 0.3,
            "refresh": 1.0,
            "buy_blessing": 1.2,
            "buy_suit_blessing": 2.2,
            "buy_pack": 3.0,
            "buy_change": 4.5,
        },
    },
}


def _make_env_config(
    *,
    blessing_pool_mode: str = "full51",
    table_turn_mode: str = "turn_sync",
    shop_time_limit_enabled: bool = True,
    blessing_pool_tiering: str = "uniform",
    shop_refresh_no_repeat: bool = False,
    shop_archetype_synergy_slot: bool = False,
    official_shop_weights_v2: bool = False,
    shop_timer_preset: Optional[str] = None,
    max_table_turns_per_round: int = 19,
    terminal_rank_rewards: Tuple[float, float, float, float] = (1.0, 0.25, -0.35, -0.90),
) -> SimRulesConfig:
    if official_shop_weights_v2:
        # 77 局实锤：附术变化仅出现在满 4 槽后的槽 2（1/3 等权），槽 4 严格 50/50 花色/随机；
        # 保留 change_card_weights=None 让 ShopEngine 按 slot_idx 精确分流。
        cw: Optional[Tuple[float, ...]] = None
    elif blessing_pool_tiering == "official_r1_r2":
        cw = (0.20, 0.30, 0.50)
    else:
        cw = None
    if shop_timer_preset is not None:
        preset = _SHOP_TIMER_PRESETS.get(shop_timer_preset, _SHOP_TIMER_PRESETS["normal90"])
        return SimRulesConfig(
            blessing_pool_mode=blessing_pool_mode,
            blessing_pool_tiering=blessing_pool_tiering,
            table_turn_mode=table_turn_mode,
            shop_time_limit_enabled=bool(preset["shop_time_limit_enabled"]),
            shop_time_budget_sec=float(preset["shop_time_budget_sec"]),
            max_shop_actions_per_round=int(preset["max_shop_actions_per_round"]),
            shop_action_time_costs=dict(preset["shop_action_time_costs"]),
            shop_refresh_no_repeat=bool(shop_refresh_no_repeat),
            shop_archetype_synergy_slot=bool(shop_archetype_synergy_slot),
            official_shop_weights_v2=bool(official_shop_weights_v2),
            change_card_weights=cw,
            max_table_turns_per_round=int(max_table_turns_per_round),
            terminal_rank_rewards=tuple(float(x) for x in terminal_rank_rewards),
            step_reward_shaping=False,
        )
    return SimRulesConfig(
        blessing_pool_mode=blessing_pool_mode,
        blessing_pool_tiering=blessing_pool_tiering,
        table_turn_mode=table_turn_mode,
        shop_time_limit_enabled=shop_time_limit_enabled,
        shop_refresh_no_repeat=bool(shop_refresh_no_repeat),
        shop_archetype_synergy_slot=bool(shop_archetype_synergy_slot),
        official_shop_weights_v2=bool(official_shop_weights_v2),
        change_card_weights=cw,
        max_table_turns_per_round=int(max_table_turns_per_round),
        terminal_rank_rewards=tuple(float(x) for x in terminal_rank_rewards),
        step_reward_shaping=False,
    )


def _collect_single_episode(
    *,
    seed: int,
    learner_net: ActorCriticNet,
    snapshot_weights_list: Sequence[Mapping[str, np.ndarray]],
    config: SimRulesConfig,
    db: BlessingDB,
    scope: str,
    table_backend: str,
    opponent_deck_dropout: float,
    gamma: float,
    gae_lambda: float,
) -> Tuple[List[RolloutSample], Dict[str, Any]]:
    """采集单局 4 人自博弈/历史快照联赛对局的训练样本。"""
    env = WitchcraftBrawlEnv(config, db)
    state = env.reset(seed)
    ep_rng = random.Random(seed ^ 0x9E3779B9)

    num_players = config.num_players
    all_seats = list(range(num_players))
    ep_rng.shuffle(all_seats)
    # 至少 2 席为当前 learner（采集轨迹），其余席位 50% learner / 50% 历史快照池
    learner_seats = set(all_seats[:2])
    policies: Dict[int, RLBot] = {}
    for s in all_seats[:2]:
        policies[s] = RLBot(
            learner_net,
            db,
            scope=scope,
            table_backend=table_backend,
            env=env,
            deterministic=False,
            casual_mode=False,
        )

    snapshot_count = 0
    for s in all_seats[2:]:
        if snapshot_weights_list and ep_rng.random() < 0.5:
            snap_w = ep_rng.choice(snapshot_weights_list)
            snap_net = ActorCriticNet(
                state_dim=learner_net.state_dim,
                action_dim=learner_net.action_dim,
                h1=learner_net.h1,
                h2=learner_net.h2,
                seed=0,
                scope=scope,
                arch_type=learner_net.arch_type,
            )
            snap_net.load_weights(snap_w)
            policies[s] = RLBot(
                snap_net,
                db,
                scope=scope,
                table_backend=table_backend,
                env=env,
                deterministic=False,
                casual_mode=False,
            )
            snapshot_count += 1
        else:
            learner_seats.add(s)
            policies[s] = RLBot(
                learner_net,
                db,
                scope=scope,
                table_backend=table_backend,
                env=env,
                deterministic=False,
                casual_mode=False,
            )

    # 每席独立轨迹缓存: (state_vec, act_vecs, chosen_idx, old_logp, value)
    trajectories: Dict[int, List[Tuple[np.ndarray, np.ndarray, int, float, float]]] = {
        s: [] for s in learner_seats
    }
    total_rewards: Dict[int, float] = {s: 0.0 for s in range(num_players)}
    steps = 0

    while not state.done:
        seat = env.current_actor()
        if seat is None:
            break
        legal = env.legal_actions(seat)
        if not legal:
            raise RuntimeError(f"Actor {seat} has no legal actions in non-terminal state.")
        obs = env.observe(seat, mode="public")

        if seat in learner_seats:
            use_net = (scope == "full") or (obs.phase == "SHOP")
            if use_net and len(legal) > 1:
                eff_obs = (
                    _mask_casual_obs(obs)
                    if (opponent_deck_dropout > 0.0 and ep_rng.random() < opponent_deck_dropout)
                    else obs
                )
                action, s_vec, a_vecs, c_idx, logp, val = policies[seat].select_action_with_info(
                    eff_obs, legal, ep_rng
                )
                trajectories[seat].append((s_vec, a_vecs, c_idx, logp, val))
            else:
                action = policies[seat].select_action(obs, legal, ep_rng)
        else:
            action = policies[seat].select_action(obs, legal, ep_rng)

        state, step_rewards, done, _info = env.step(seat, action)
        for s, r in step_rewards.items():
            total_rewards[s] = total_rewards.get(s, 0.0) + float(r)
        steps += 1
        if done:
            break

    samples: List[RolloutSample] = []
    for s in sorted(learner_seats):
        traj = trajectories[s]
        if not traj:
            continue
        t_len = len(traj)
        rewards = [0.0] * t_len
        rewards[-1] = float(total_rewards.get(s, 0.0))
        values = [item[4] for item in traj]
        dones = [False] * (t_len - 1) + [True]
        advs, rets = compute_gae(
            rewards,
            values,
            dones,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        for idx, (s_vec, a_vecs, c_idx, logp, _val) in enumerate(traj):
            samples.append(
                RolloutSample(
                    state_vec=s_vec,
                    legal_action_vecs=a_vecs,
                    chosen_idx=c_idx,
                    old_logp=logp,
                    advantage=float(advs[idx]),
                    return_val=float(rets[idx]),
                )
            )

    winner_set = set(state.winner_seats)
    learner_wins = sum(1 for s in learner_seats if s in winner_set)
    learner_reward_mean = float(
        np.mean([total_rewards[s] for s in learner_seats]) if learner_seats else 0.0
    )
    ep_info = {
        "seed": seed,
        "rounds": int(state.round_num),
        "steps": steps,
        "num_samples": len(samples),
        "learner_seats": len(learner_seats),
        "snapshot_seats": snapshot_count,
        "learner_wins": learner_wins,
        "learner_reward_mean": learner_reward_mean,
    }
    return samples, ep_info


def _worker_collect_episode(task: Tuple[Any, ...]) -> Tuple[List[RolloutSample], Dict[str, Any]]:
    (
        seed,
        learner_weights,
        snapshot_weights_list,
        arch,
        cfg_kwargs,
        db_path_str,
        scope,
        table_backend,
        opponent_deck_dropout,
        gamma,
        gae_lambda,
    ) = task
    db = _get_worker_db(db_path_str)
    config = SimRulesConfig(**cfg_kwargs)
    learner_net = ActorCriticNet(
        state_dim=arch["state_dim"],
        action_dim=arch["action_dim"],
        h1=arch["h1"],
        h2=arch["h2"],
        seed=0,
        scope=scope,
        arch_type=arch.get("arch_type", "mlp"),
    )
    learner_net.load_weights(learner_weights)
    return _collect_single_episode(
        seed=seed,
        learner_net=learner_net,
        snapshot_weights_list=snapshot_weights_list,
        config=config,
        db=db,
        scope=scope,
        table_backend=table_backend,
        opponent_deck_dropout=opponent_deck_dropout,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )


def _config_to_kwargs(config: SimRulesConfig) -> Dict[str, Any]:
    return {
        "num_players": config.num_players,
        "blessing_pool_mode": config.blessing_pool_mode,
        "blessing_pool_tiering": config.blessing_pool_tiering,
        "table_turn_mode": config.table_turn_mode,
        "shop_time_limit_enabled": config.shop_time_limit_enabled,
        "shop_time_budget_sec": config.shop_time_budget_sec,
        "max_shop_actions_per_round": config.max_shop_actions_per_round,
        "shop_action_time_costs": dict(config.shop_action_time_costs),
        "shop_refresh_no_repeat": config.shop_refresh_no_repeat,
        "shop_archetype_synergy_slot": config.shop_archetype_synergy_slot,
        "shop_archetype_synergy_slot_index": config.shop_archetype_synergy_slot_index,
        "shop_archetype_synergy_prob": config.shop_archetype_synergy_prob,
        "official_shop_weights_v2": config.official_shop_weights_v2,
        "change_card_weights": config.change_card_weights,
        "max_rounds": config.max_rounds,
        "max_table_turns_per_round": config.max_table_turns_per_round,
        "busted_gold_when_winner_exists": config.busted_gold_when_winner_exists,
        "terminal_rank_rewards": config.terminal_rank_rewards,
        "step_reward_shaping": False,
    }


def evaluate_against_bots(
    net: ActorCriticNet,
    db: BlessingDB,
    *,
    config: SimRulesConfig,
    scope: str = "shop",
    table_backend: str = "heuristic",
    matches: int = 8,
    seed: int = 10000,
    casual_mode: bool = False,
) -> Dict[str, Dict[str, float]]:
    """对 RandomBot 与 HeuristicBot 跑确定性座次轮换评估。"""
    if matches <= 0:
        return {}

    eval_table_backend = "heuristic" if (scope == "shop" and table_backend == "fast") else table_backend
    results: Dict[str, Dict[str, float]] = {}

    for label in ("random", "heuristic"):
        wins = 0
        rank_sum = 0.0
        reward_sum = 0.0
        for m in range(matches):
            env = WitchcraftBrawlEnv(config, db)
            learner_seat = m % config.num_players
            policies: Dict[int, Any] = {}
            for s in range(config.num_players):
                if s == learner_seat:
                    policies[s] = RLBot(
                        net,
                        db,
                        scope=scope,
                        table_backend=eval_table_backend,
                        env=env,
                        deterministic=True,
                        casual_mode=casual_mode,
                    )
                elif label == "random":
                    policies[s] = RandomBot()
                else:
                    policies[s] = HeuristicBot(db, env=env)
            summary = run_match(env, policies, seed=seed + m * 31 + (0 if label == "random" else 7777))
            if learner_seat in summary["winner_seats"]:
                wins += 1
            rank_sum += float(summary["rankings"][learner_seat])
            reward_sum += float(summary["rewards"][learner_seat])

        inv_m = 1.0 / float(matches)
        results[label] = {
            "matches": float(matches),
            "win_rate": float(wins * inv_m),
            "avg_rank": float(rank_sum * inv_m),
            "avg_reward": float(reward_sum * inv_m),
        }
    return results


def train_self_play(
    *,
    iters: int = 4,
    episodes_per_iter: int = 8,
    workers: int = 1,
    scope: str = "shop",
    table_backend: str = "fast",
    blessing_pool_mode: str = "full51",
    blessing_pool_tiering: str = "uniform",
    table_turn_mode: str = "turn_sync",
    shop_time_limit_enabled: bool = True,
    shop_timer_preset: Optional[str] = None,
    shop_refresh_no_repeat: bool = False,
    shop_archetype_synergy_slot: bool = False,
    max_table_turns_per_round: int = 19,
    terminal_rank_rewards: Tuple[float, float, float, float] = (1.0, 0.25, -0.35, -0.90),
    init_weights_path: Optional[Union[str, Path]] = None,
    save_every: int = 0,
    seed: int = 42,
    h1: int = 128,
    h2: int = 64,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.02,
    ent_coef_end: Optional[float] = None,
    epochs: int = 4,
    minibatch_size: int = 128,
    lr: float = 3e-4,
    lr_end: Optional[float] = None,
    max_grad_norm: float = 0.5,
    opponent_deck_dropout: float = 0.5,
    max_snapshots: int = 8,
    snapshot_every: int = 1,
    eval_matches: int = 4,
    eval_every: int = 2,
    out_path: Optional[Union[str, Path]] = None,
    db_path: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """零偏置 AlphaZero 式自博弈 + 历史快照联赛 Masked PPO 训练循环。"""
    if scope not in ("shop", "full"):
        raise ValueError(f"Invalid scope: {scope!r}")
    if table_backend not in ("fast", "heuristic", "ismcts"):
        raise ValueError(f"Invalid table_backend: {table_backend!r}")

    resolved_db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    db = BlessingDB(resolved_db_path)
    config = _make_env_config(
        blessing_pool_mode=blessing_pool_mode,
        blessing_pool_tiering=blessing_pool_tiering,
        table_turn_mode=table_turn_mode,
        shop_time_limit_enabled=shop_time_limit_enabled,
        shop_timer_preset=shop_timer_preset,
        shop_refresh_no_repeat=shop_refresh_no_repeat,
        shop_archetype_synergy_slot=shop_archetype_synergy_slot,
        max_table_turns_per_round=max_table_turns_per_round,
        terminal_rank_rewards=terminal_rank_rewards,
    )

    if init_weights_path is not None:
        loaded = ActorCriticNet.load(init_weights_path)
        h1 = loaded.h1
        h2 = loaded.h2
        learner_net = ActorCriticNet(
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            h1=h1,
            h2=h2,
            seed=seed,
            scope=scope,
            step_count=loaded.step_count,
            iters=0,
            extra_meta={
                "blessing_pool_mode": blessing_pool_mode,
                "blessing_pool_tiering": blessing_pool_tiering,
                "table_turn_mode": table_turn_mode,
                "shop_time_limit_enabled": config.shop_time_limit_enabled,
                "shop_timer_preset": shop_timer_preset or "custom",
                "shop_refresh_no_repeat": shop_refresh_no_repeat,
                "shop_archetype_synergy_slot": shop_archetype_synergy_slot,
                "terminal_rank_rewards": list(terminal_rank_rewards),
                "opponent_deck_dropout": opponent_deck_dropout,
                "init_weights": str(init_weights_path),
            },
        )
        learner_net.load_weights(loaded.clone_weights())
    else:
        learner_net = ActorCriticNet(
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            h1=h1,
            h2=h2,
            seed=seed,
            scope=scope,
            step_count=0,
            iters=0,
            extra_meta={
                "blessing_pool_mode": blessing_pool_mode,
                "blessing_pool_tiering": blessing_pool_tiering,
                "table_turn_mode": table_turn_mode,
                "shop_time_limit_enabled": config.shop_time_limit_enabled,
                "shop_timer_preset": shop_timer_preset or "custom",
                "shop_refresh_no_repeat": shop_refresh_no_repeat,
                "shop_archetype_synergy_slot": shop_archetype_synergy_slot,
                "terminal_rank_rewards": list(terminal_rank_rewards),
                "opponent_deck_dropout": opponent_deck_dropout,
            },
        )

    arch = {
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "h1": h1,
        "h2": h2,
        "arch_type": learner_net.arch_type,
    }
    cfg_kwargs = _config_to_kwargs(config)
    milestone_pool: List[Dict[str, np.ndarray]] = (
        [learner_net.clone_weights()] if (init_weights_path is not None and max_snapshots > 0) else []
    )
    recent_pool: List[Dict[str, np.ndarray]] = (
        list(milestone_pool) if int(snapshot_every) <= 1 else []
    )
    snapshot_pool: List[Dict[str, np.ndarray]] = list(milestone_pool)
    history: List[Dict[str, Any]] = []
    best_score: Tuple[float, float] = (-1e9, -1e9)
    best_weights: Dict[str, np.ndarray] = learner_net.clone_weights()
    best_eval: Dict[str, Dict[str, float]] = {}
    t_start = time.monotonic()

    executor: Optional[ProcessPoolExecutor] = (
        ProcessPoolExecutor(max_workers=int(workers)) if int(workers) > 1 else None
    )

    def _run_batch(ep_seeds: List[int]) -> Tuple[List[RolloutSample], List[Dict[str, Any]]]:
        learner_w = learner_net.clone_weights()
        if executor is None:
            batch_samples: List[RolloutSample] = []
            ep_infos: List[Dict[str, Any]] = []
            for es in ep_seeds:
                s_list, info = _collect_single_episode(
                    seed=es,
                    learner_net=learner_net,
                    snapshot_weights_list=snapshot_pool,
                    config=config,
                    db=db,
                    scope=scope,
                    table_backend=table_backend,
                    opponent_deck_dropout=opponent_deck_dropout,
                    gamma=gamma,
                    gae_lambda=gae_lambda,
                )
                batch_samples.extend(s_list)
                ep_infos.append(info)
            return batch_samples, ep_infos

        tasks = [
            (
                es,
                learner_w,
                snapshot_pool,
                arch,
                cfg_kwargs,
                str(resolved_db_path),
                scope,
                table_backend,
                opponent_deck_dropout,
                gamma,
                gae_lambda,
            )
            for es in ep_seeds
        ]
        batch_samples = []
        ep_infos = []
        for s_list, info in executor.map(_worker_collect_episode, tasks):
            batch_samples.extend(s_list)
            ep_infos.append(info)
        return batch_samples, ep_infos

    try:
        for it in range(1, max(0, int(iters)) + 1):
            it_t0 = time.monotonic()
            ep_seeds = [seed + it * 10007 + e * 97 for e in range(episodes_per_iter)]
            samples, ep_infos = _run_batch(ep_seeds)

            # 标准化优势值（零均值单位方差）
            if samples:
                adv_arr = np.asarray([s.advantage for s in samples], dtype=np.float64)
                adv_mean = float(np.mean(adv_arr))
                adv_std = float(np.std(adv_arr))
                if adv_std > 1e-8:
                    for i, smp in enumerate(samples):
                        smp.advantage = float((adv_arr[i] - adv_mean) / adv_std)
                else:
                    for smp in samples:
                        smp.advantage = 0.0

            frac = float(it - 1) / float(max(1, int(iters) - 1)) if int(iters) > 1 else 0.0
            cur_ent_coef = (
                float(ent_coef + (ent_coef_end - ent_coef) * frac)
                if ent_coef_end is not None
                else float(ent_coef)
            )
            cur_lr = (
                float(lr + (lr_end - lr) * frac)
                if lr_end is not None
                else float(lr)
            )

            ppo_metrics = learner_net.ppo_update(
                samples,
                clip_eps=clip_eps,
                vf_coef=vf_coef,
                ent_coef=cur_ent_coef,
                epochs=epochs,
                minibatch_size=minibatch_size,
                lr=cur_lr,
                max_grad_norm=max_grad_norm,
                seed=seed + it * 131,
            )

            learner_net.step_count += len(samples)
            learner_net.iters = it

            # 更新分层历史快照联赛池（snapshot_every > 1 时保留长跨度里程碑 + 近期滑动窗口）
            if max_snapshots > 0:
                snap_copy = learner_net.clone_weights()
                if int(snapshot_every) > 1:
                    max_milestones = max(1, max_snapshots // 2)
                    max_recent = max(1, max_snapshots - max_milestones)
                    if it % int(snapshot_every) == 0:
                        milestone_pool.append(snap_copy)
                        if len(milestone_pool) > max_milestones:
                            milestone_pool = milestone_pool[-max_milestones:]
                    recent_pool.append(snap_copy)
                    if len(recent_pool) > max_recent:
                        recent_pool = recent_pool[-max_recent:]
                    snapshot_pool = milestone_pool + recent_pool
                else:
                    recent_pool.append(snap_copy)
                    if len(recent_pool) > max_snapshots:
                        recent_pool = recent_pool[-max_snapshots:]
                    snapshot_pool = list(recent_pool)

            eval_res: Dict[str, Dict[str, float]] = {}
            should_eval = eval_matches > 0 and (
                it == iters or (eval_every > 0 and it % eval_every == 0)
            )
            improved_best = False
            if should_eval:
                eval_res = evaluate_against_bots(
                    learner_net,
                    db,
                    config=config,
                    scope=scope,
                    table_backend=table_backend,
                    matches=eval_matches,
                    seed=seed + 50000,
                )
                heur_rank = eval_res.get("heuristic", {}).get("avg_rank", 4.0)
                heur_wr = eval_res.get("heuristic", {}).get("win_rate", 0.0)
                rand_wr = eval_res.get("random", {}).get("win_rate", 0.0)
                score_key = (-heur_rank, heur_wr + 0.25 * rand_wr)
                if score_key >= best_score:
                    best_score = score_key
                    best_weights = learner_net.clone_weights()
                    best_eval = eval_res
                    improved_best = True
            elif it == iters:
                best_weights = learner_net.clone_weights()

            # 刷新最佳即落盘；若尚无评估基线则按 save_every 落盘，防长训中途中断丢进度
            if out_path is not None and (
                improved_best
                or (save_every > 0 and it % save_every == 0 and not best_eval)
            ):
                if improved_best and best_eval:
                    learner_net.extra_meta["best_eval"] = best_eval
                learner_net.save(out_path)

            avg_rounds = float(np.mean([e["rounds"] for e in ep_infos])) if ep_infos else 0.0
            avg_reward = float(np.mean([e["learner_reward_mean"] for e in ep_infos])) if ep_infos else 0.0
            it_sec = time.monotonic() - it_t0

            rec: Dict[str, Any] = {
                "iter": it,
                "episodes": len(ep_infos),
                "samples": len(samples),
                "avg_rounds": avg_rounds,
                "avg_learner_reward": avg_reward,
                "snapshot_pool_size": len(snapshot_pool),
                "elapsed_sec": float(it_sec),
                **ppo_metrics,
            }
            if eval_res:
                rec["eval"] = eval_res
            history.append(rec)

            if verbose:
                eval_str = ""
                if eval_res:
                    rw = eval_res["random"]["win_rate"]
                    rr = eval_res["random"]["avg_rank"]
                    hw = eval_res["heuristic"]["win_rate"]
                    hr = eval_res["heuristic"]["avg_rank"]
                    star = " *BEST*" if improved_best else ""
                    eval_str = (
                        f" | eval rand={rw:.2f}(r{rr:.2f}) heur={hw:.2f}(r{hr:.2f}){star}"
                    )
                print(
                    f"[M3-B] iter={it}/{iters} samples={len(samples)} "
                    f"pi={ppo_metrics['policy_loss']:.4f} vf={ppo_metrics['value_loss']:.4f} "
                    f"ent={ppo_metrics['entropy']:.4f} kl={ppo_metrics['approx_kl']:.4f} "
                    f"clip={ppo_metrics['clip_frac']:.3f} r={avg_reward:+.3f} "
                    f"t={it_sec:.2f}s{eval_str}",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    final_weights = learner_net.clone_weights()
    if eval_matches > 0 and best_eval:
        if out_path is not None:
            p_out = Path(out_path)
            learner_net.save(p_out.with_name(f"{p_out.stem}_final{p_out.suffix}"))
        learner_net.load_weights(best_weights)
        learner_net.extra_meta["best_eval"] = best_eval

    saved_path: Optional[str] = None
    if out_path is not None:
        p = learner_net.save(out_path)
        saved_path = str(p)

    return {
        "scope": scope,
        "table_backend": table_backend,
        "blessing_pool_mode": blessing_pool_mode,
        "table_turn_mode": table_turn_mode,
        "shop_time_limit_enabled": shop_time_limit_enabled,
        "iters": iters,
        "total_steps": learner_net.step_count,
        "total_elapsed_sec": float(time.monotonic() - t_start),
        "history": history,
        "best_eval": best_eval,
        "saved_path": saved_path,
        "net": learner_net,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="《巫术乱斗》M3-B 零偏置自博弈 Masked PPO 训练器")
    parser.add_argument("--iters", type=int, default=4, help="训练迭代轮数")
    parser.add_argument("--episodes-per-iter", type=int, default=8, help="每轮自博弈局数")
    parser.add_argument("--workers", type=int, default=1, help="并行采集进程数")
    parser.add_argument("--scope", choices=("shop", "full"), default="shop", help="网络决策范围")
    parser.add_argument(
        "--table-backend",
        choices=("fast", "heuristic", "ismcts"),
        default="fast",
        help="scope=shop 时的牌桌决策后端",
    )
    parser.add_argument("--mode", type=str, default="full51", help="祝福池模式 (full51|m2|m1|all)")
    parser.add_argument("--pool-tiering", type=str, default="uniform", help="分轮池模式 (uniform|official_r1_r2)")
    parser.add_argument("--turn-mode", type=str, default="turn_sync", help="牌桌回合模式")
    parser.add_argument(
        "--shop-timer-preset",
        choices=("normal90", "strict60", "off"),
        default=None,
        help="商店限时与动画耗时预设",
    )
    parser.add_argument("--no-repeat-refresh", action="store_true", help="开启刷新不重复上一手未锁祝福")
    parser.add_argument("--synergy-slot", action="store_true", help="开启 R2+ 第 2 格流派定向联动保底槽")
    parser.add_argument("--max-table-turns", type=int, default=19, help="单轮牌桌最大出牌次数")
    parser.add_argument(
        "--rank-rewards",
        type=str,
        default="1.0,0.25,-0.35,-0.90",
        help="4 名次终局奖励，逗号分隔，如 1.5,0.15,-0.55,-1.10",
    )
    parser.add_argument("--init-weights", type=str, default=None, help="可选热启动权重路径(.npz)")
    parser.add_argument("--save-every", type=int, default=0, help="每隔 N 轮定期落盘权重")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--eval-matches", type=int, default=8, help="每类基线对手评估局数")
    parser.add_argument("--eval-every", type=int, default=2, help="每隔多少轮评估一次")
    parser.add_argument("--lr", type=float, default=3e-4, help="Adam 学习率")
    parser.add_argument("--lr-end", type=float, default=None, help="可选线性退火终止学习率")
    parser.add_argument("--h1", type=int, default=128, help="第一隐藏层宽度")
    parser.add_argument("--h2", type=int, default=64, help="第二隐藏层宽度")
    parser.add_argument("--ent-coef", type=float, default=0.02, help="策略熵正则系数")
    parser.add_argument("--ent-coef-end", type=float, default=None, help="可选线性退火终止熵系数")
    parser.add_argument("--max-snapshots", type=int, default=8, help="历史快照联赛池大小")
    parser.add_argument(
        "--snapshot-every",
        type=int,
        default=1,
        help="分层快照里程碑间隔（>1 时保留长跨度里程碑 + 近期快照混合联赛池）",
    )
    parser.add_argument("--dropout", type=float, default=0.5, help="对手牌库信息 dropout 概率")
    parser.add_argument("--out", type=str, default="models/m3b_shop_v1.npz", help="模型权重输出路径")
    args = parser.parse_args()

    rank_rewards_tuple = tuple(float(x.strip()) for x in args.rank_rewards.split(","))
    if len(rank_rewards_tuple) != 4:
        raise ValueError(f"--rank-rewards 必须恰好 4 个数字，收到: {args.rank_rewards!r}")

    res = train_self_play(
        iters=args.iters,
        episodes_per_iter=args.episodes_per_iter,
        workers=args.workers,
        scope=args.scope,
        table_backend=args.table_backend,
        blessing_pool_mode=args.mode,
        blessing_pool_tiering=args.pool_tiering,
        table_turn_mode=args.turn_mode,
        shop_time_limit_enabled=True,
        shop_timer_preset=args.shop_timer_preset,
        shop_refresh_no_repeat=bool(args.no_repeat_refresh),
        shop_archetype_synergy_slot=bool(args.synergy_slot),
        max_table_turns_per_round=int(args.max_table_turns),
        terminal_rank_rewards=rank_rewards_tuple,  # type: ignore[arg-type]
        init_weights_path=args.init_weights,
        save_every=int(args.save_every),
        seed=args.seed,
        h1=args.h1,
        h2=args.h2,
        ent_coef=args.ent_coef,
        ent_coef_end=args.ent_coef_end,
        max_snapshots=args.max_snapshots,
        snapshot_every=args.snapshot_every,
        lr=args.lr,
        lr_end=args.lr_end,
        opponent_deck_dropout=args.dropout,
        eval_matches=args.eval_matches,
        eval_every=args.eval_every,
        out_path=args.out,
        verbose=True,
    )
    print(
        f"[M3-B DONE] scope={res['scope']} steps={res['total_steps']} "
        f"saved={res['saved_path']} elapsed={res['total_elapsed_sec']:.2f}s"
    )


if __name__ == "__main__":
    _main()
