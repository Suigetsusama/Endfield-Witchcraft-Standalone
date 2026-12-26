from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from core.shop_advisor import BlessingDB
from sim.agents import HeuristicBot
from sim.config import SimRulesConfig
from sim.env import WitchcraftBrawlEnv
from sim.ismcts import ISMCTSBot, ISMCTSConfig, _fast_rollout_action, _mask_casual_obs
from sim.rl_features import (
    ACTION_DIM,
    BLESSING_ID_TO_IDX,
    GLOBAL_SCALAR_DIM,
    LEGACY_51_BLESSING_ID_LIST,
    NUM_ACTION_TYPES,
    NUM_PENDING_CHOICES,
    NUM_PHASES,
    SHOP_ITEM_SCALAR_DIM,
    STATE_DIM,
    encode_legal_actions,
    encode_state,
)
from sim.state import Action, PlayerObservation, PlayerSimState

_PARAM_NAMES: Tuple[str, ...] = (
    "pi_W1",
    "pi_b1",
    "pi_W2",
    "pi_b2",
    "pi_W3",
    "pi_b3",
    "vf_W1",
    "vf_b1",
    "vf_W2",
    "vf_b2",
    "vf_W3",
    "vf_b3",
)


@dataclass
class RolloutSample:
    """单步 Masked PPO 训练样本。"""

    state_vec: np.ndarray  # [STATE_DIM]
    legal_action_vecs: np.ndarray  # [K, ACTION_DIM]
    chosen_idx: int
    old_logp: float
    advantage: float
    return_val: float


SampleLike = Union[RolloutSample, Mapping[str, Any]]


def _extract_sample(sample: SampleLike) -> Tuple[np.ndarray, np.ndarray, int, float, float, float]:
    if isinstance(sample, RolloutSample):
        return (
            np.asarray(sample.state_vec, dtype=np.float64),
            np.asarray(sample.legal_action_vecs, dtype=np.float64),
            int(sample.chosen_idx),
            float(sample.old_logp),
            float(sample.advantage),
            float(sample.return_val),
        )
    return (
        np.asarray(sample["state_vec"], dtype=np.float64),
        np.asarray(sample["legal_action_vecs"], dtype=np.float64),
        int(sample["chosen_idx"]),
        float(sample["old_logp"]),
        float(sample["advantage"]),
        float(sample["return_val"]),
    )


def _log_softmax_1d(logits: np.ndarray) -> np.ndarray:
    max_l = float(np.max(logits))
    shifted = logits - max_l
    lse = max_l + float(np.log(np.sum(np.exp(shifted))))
    return logits - lse


class ActorCriticNet:
    """纯 NumPy 动作条件化 Actor-Critic MLP + 精确反传 + Masked PPO/Adam。"""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        h1: int = 128,
        h2: int = 64,
        seed: int = 0,
        *,
        scope: str = "shop",
        arch_type: str = "mlp",
        step_count: int = 0,
        iters: int = 0,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        if arch_type not in ("mlp", "set_ctx"):
            raise ValueError(f"Unsupported arch_type: {arch_type!r}")
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.actor_in_dim = self.state_dim + self.action_dim
        self.h1 = int(h1)
        self.h2 = int(h2)
        self.scope = str(scope)
        self.arch_type = str(arch_type)
        self.step_count = int(step_count)
        self.iters = int(iters)
        self.extra_meta: Dict[str, Any] = dict(extra_meta or {})

        rng = np.random.default_rng(seed)

        def _xavier(fan_in: int, fan_out: int, scale: float = 1.0) -> np.ndarray:
            std = scale * np.sqrt(2.0 / float(fan_in + fan_out))
            return (rng.standard_normal((fan_in, fan_out)) * std).astype(np.float64)

        pi_w2_in = (3 * self.h1) if self.arch_type == "set_ctx" else self.h1
        self.params: Dict[str, np.ndarray] = {
            # Actor: [state; action] -> H1 -> (optional [h1; mean; max]) -> H2 -> 1
            "pi_W1": _xavier(self.actor_in_dim, self.h1),
            "pi_b1": np.zeros(self.h1, dtype=np.float64),
            "pi_W2": _xavier(pi_w2_in, self.h2),
            "pi_b2": np.zeros(self.h2, dtype=np.float64),
            "pi_W3": _xavier(self.h2, 1, scale=0.1),
            "pi_b3": np.zeros(1, dtype=np.float64),
            # Critic: [state] -> H1 -> H2 -> 1
            "vf_W1": _xavier(self.state_dim, self.h1),
            "vf_b1": np.zeros(self.h1, dtype=np.float64),
            "vf_W2": _xavier(self.h1, self.h2),
            "vf_b2": np.zeros(self.h2, dtype=np.float64),
            "vf_W3": _xavier(self.h2, 1, scale=0.1),
            "vf_b3": np.zeros(1, dtype=np.float64),
        }

        # Adam optimizer state
        self._adam_m: Dict[str, np.ndarray] = {
            k: np.zeros_like(v) for k, v in self.params.items()
        }
        self._adam_v: Dict[str, np.ndarray] = {
            k: np.zeros_like(v) for k, v in self.params.items()
        }
        self._adam_t: int = 0

    def clone_weights(self) -> Dict[str, np.ndarray]:
        return {k: self.params[k].copy() for k in _PARAM_NAMES}

    def load_weights(self, weights: Mapping[str, np.ndarray]) -> None:
        for k in _PARAM_NAMES:
            arr = np.asarray(weights[k], dtype=np.float64)
            if arr.shape != self.params[k].shape:
                raise ValueError(
                    f"Weight shape mismatch for {k}: expected {self.params[k].shape}, got {arr.shape}"
                )
            self.params[k] = arr.copy()

    def copy(self) -> ActorCriticNet:
        cloned = ActorCriticNet(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            h1=self.h1,
            h2=self.h2,
            seed=0,
            scope=self.scope,
            arch_type=self.arch_type,
            step_count=self.step_count,
            iters=self.iters,
            extra_meta=self.extra_meta,
        )
        cloned.load_weights(self.params)
        return cloned

    # ------------------------------------------------------------------
    # Forward passes
    # ------------------------------------------------------------------

    def _actor_forward(self, x: np.ndarray) -> np.ndarray:
        h1 = np.tanh(x @ self.params["pi_W1"] + self.params["pi_b1"])
        if self.arch_type == "set_ctx":
            ctx_mean = np.mean(h1, axis=0, keepdims=True)
            ctx_max = np.max(h1, axis=0, keepdims=True)
            h1_in = np.concatenate(
                (h1, np.broadcast_to(ctx_mean, h1.shape), np.broadcast_to(ctx_max, h1.shape)),
                axis=1,
            )
            h2 = np.tanh(h1_in @ self.params["pi_W2"] + self.params["pi_b2"])
        else:
            h2 = np.tanh(h1 @ self.params["pi_W2"] + self.params["pi_b2"])
        out = h2 @ self.params["pi_W3"] + self.params["pi_b3"]
        return out[:, 0]

    def _critic_forward(self, s: np.ndarray) -> np.ndarray:
        h1 = np.tanh(s @ self.params["vf_W1"] + self.params["vf_b1"])
        h2 = np.tanh(h1 @ self.params["vf_W2"] + self.params["vf_b2"])
        out = h2 @ self.params["vf_W3"] + self.params["vf_b3"]
        return out[:, 0]

    def action_logits(
        self,
        state_vec: np.ndarray,
        action_vecs: np.ndarray,
    ) -> np.ndarray:
        s = np.asarray(state_vec, dtype=np.float64).reshape(-1)
        acts = np.asarray(action_vecs, dtype=np.float64)
        k = acts.shape[0]
        if k == 0:
            return np.zeros(0, dtype=np.float64)
        s_rep = np.broadcast_to(s, (k, self.state_dim))
        x = np.concatenate((s_rep, acts), axis=1)
        return self._actor_forward(x)

    def value(self, state_vec: np.ndarray) -> float:
        s = np.asarray(state_vec, dtype=np.float64).reshape(1, self.state_dim)
        return float(self._critic_forward(s)[0])

    def policy_and_value(
        self,
        state_vec: np.ndarray,
        action_vecs: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        logits = self.action_logits(state_vec, action_vecs)
        log_probs = _log_softmax_1d(logits)
        probs = np.exp(log_probs)
        val = self.value(state_vec)
        return probs, log_probs, logits, val

    def forward(
        self,
        state_vec: np.ndarray,
        action_vecs: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """统一前向接口：返回 (probs, log_probs, logits, state_value)。"""
        return self.policy_and_value(state_vec, action_vecs)

    # ------------------------------------------------------------------
    # Exact loss + manual backpropagation
    # ------------------------------------------------------------------

    def compute_loss_and_grads(
        self,
        samples: Sequence[SampleLike],
        *,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.02,
    ) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        """批量计算 Masked PPO 目标损失与解析梯度（供 ppo_update 与数值梯度校验共用）。"""
        n = len(samples)
        if n == 0:
            zero_grads = {k: np.zeros_like(v) for k, v in self.params.items()}
            return (
                {
                    "policy_loss": 0.0,
                    "value_loss": 0.0,
                    "entropy": 0.0,
                    "total_loss": 0.0,
                    "approx_kl": 0.0,
                    "clip_frac": 0.0,
                },
                zero_grads,
            )

        states = np.empty((n, self.state_dim), dtype=np.float64)
        chosen_idxs = np.empty(n, dtype=np.int64)
        old_logps = np.empty(n, dtype=np.float64)
        advantages = np.empty(n, dtype=np.float64)
        returns = np.empty(n, dtype=np.float64)
        counts = np.empty(n, dtype=np.int64)
        x_chunks: List[np.ndarray] = []

        for i, raw in enumerate(samples):
            s_vec, acts, c_idx, o_lp, adv, ret = _extract_sample(raw)
            states[i] = s_vec
            k = acts.shape[0]
            if k <= 0:
                raise ValueError(f"Sample {i} has no legal actions.")
            if not (0 <= c_idx < k):
                raise ValueError(f"Sample {i} chosen_idx {c_idx} out of range [0, {k}).")
            counts[i] = k
            chosen_idxs[i] = c_idx
            old_logps[i] = o_lp
            advantages[i] = adv
            returns[i] = ret
            s_rep = np.broadcast_to(s_vec, (k, self.state_dim))
            x_chunks.append(np.concatenate((s_rep, acts), axis=1))

        X = np.concatenate(x_chunks, axis=0)  # [sum_K, S+A]
        inv_n = 1.0 / float(n)

        # ---- Critic forward ----
        vf_z1 = states @ self.params["vf_W1"] + self.params["vf_b1"]
        vf_h1 = np.tanh(vf_z1)
        vf_z2 = vf_h1 @ self.params["vf_W2"] + self.params["vf_b2"]
        vf_h2 = np.tanh(vf_z2)
        vf_pred = (vf_h2 @ self.params["vf_W3"] + self.params["vf_b3"])[:, 0]

        vf_diff = vf_pred - returns
        value_loss = 0.5 * float(np.mean(vf_diff * vf_diff))

        # ---- Critic backward ----
        d_vf_pred = (vf_coef * inv_n) * vf_diff[:, None]  # [n, 1]
        g_vf_W3 = vf_h2.T @ d_vf_pred
        g_vf_b3 = np.sum(d_vf_pred, axis=0)
        d_vf_h2 = d_vf_pred @ self.params["vf_W3"].T
        d_vf_z2 = d_vf_h2 * (1.0 - vf_h2 * vf_h2)
        g_vf_W2 = vf_h1.T @ d_vf_z2
        g_vf_b2 = np.sum(d_vf_z2, axis=0)
        d_vf_h1 = d_vf_z2 @ self.params["vf_W2"].T
        d_vf_z1 = d_vf_h1 * (1.0 - vf_h1 * vf_h1)
        g_vf_W1 = states.T @ d_vf_z1
        g_vf_b1 = np.sum(d_vf_z1, axis=0)

        # ---- Actor forward ----
        pi_z1 = X @ self.params["pi_W1"] + self.params["pi_b1"]
        pi_h1 = np.tanh(pi_z1)
        argmax_list: List[np.ndarray] = []
        if self.arch_type == "set_ctx":
            h1_in = np.empty((pi_h1.shape[0], 3 * self.h1), dtype=np.float64)
            cur = 0
            for i in range(n):
                k = int(counts[i])
                seg = pi_h1[cur : cur + k]
                m = np.mean(seg, axis=0, keepdims=True)
                mx_idx = np.argmax(seg, axis=0)
                mx = seg[mx_idx, np.arange(self.h1)][None, :]
                argmax_list.append(mx_idx)
                h1_in[cur : cur + k, : self.h1] = seg
                h1_in[cur : cur + k, self.h1 : 2 * self.h1] = m
                h1_in[cur : cur + k, 2 * self.h1 :] = mx
                cur += k
            pi_z2 = h1_in @ self.params["pi_W2"] + self.params["pi_b2"]
        else:
            h1_in = pi_h1
            pi_z2 = pi_h1 @ self.params["pi_W2"] + self.params["pi_b2"]
        pi_h2 = np.tanh(pi_z2)
        all_logits = (pi_h2 @ self.params["pi_W3"] + self.params["pi_b3"])[:, 0]

        d_logits = np.zeros_like(all_logits)
        policy_loss_sum = 0.0
        entropy_sum = 0.0
        kl_sum = 0.0
        clip_count = 0

        cursor = 0
        lo = 1.0 - clip_eps
        hi = 1.0 + clip_eps
        for i in range(n):
            k = int(counts[i])
            seg = all_logits[cursor : cursor + k]
            log_p = _log_softmax_1d(seg)
            p = np.exp(log_p)

            c_idx = int(chosen_idxs[i])
            new_lp = float(log_p[c_idx])
            log_ratio = float(np.clip(new_lp - old_logps[i], -20.0, 20.0))
            ratio = float(np.exp(log_ratio))
            adv = float(advantages[i])

            surr1 = ratio * adv
            ratio_clipped = float(np.clip(ratio, lo, hi))
            surr2 = ratio_clipped * adv
            if surr1 <= surr2:
                policy_loss_sum -= surr1
                d_logp = -ratio * adv * inv_n
            else:
                policy_loss_sum -= surr2
                d_logp = 0.0

            if abs(ratio - 1.0) > clip_eps:
                clip_count += 1
            kl_sum += (ratio - 1.0) - log_ratio

            # Entropy H = -sum(p * log_p); d(-H)/dz_j = p_j * (log_p_j + H)
            ent = -float(np.sum(p * log_p))
            entropy_sum += ent

            grad_seg = -d_logp * p
            grad_seg[c_idx] += d_logp
            if ent_coef != 0.0:
                grad_seg += (ent_coef * inv_n) * p * (log_p + ent)
            d_logits[cursor : cursor + k] = grad_seg

            cursor += k

        policy_loss = policy_loss_sum * inv_n
        entropy = entropy_sum * inv_n
        approx_kl = kl_sum * inv_n
        clip_frac = float(clip_count) * inv_n
        total_loss = policy_loss + vf_coef * value_loss - ent_coef * entropy

        # ---- Actor backward ----
        d_pi_out = d_logits[:, None]
        g_pi_W3 = pi_h2.T @ d_pi_out
        g_pi_b3 = np.sum(d_pi_out, axis=0)
        d_pi_h2 = d_pi_out @ self.params["pi_W3"].T
        d_pi_z2 = d_pi_h2 * (1.0 - pi_h2 * pi_h2)
        g_pi_W2 = h1_in.T @ d_pi_z2
        g_pi_b2 = np.sum(d_pi_z2, axis=0)
        d_h1_in = d_pi_z2 @ self.params["pi_W2"].T
        if self.arch_type == "set_ctx":
            d_pi_h1 = np.empty_like(pi_h1)
            cur = 0
            cols = np.arange(self.h1)
            for i in range(n):
                k = int(counts[i])
                d_seg = d_h1_in[cur : cur + k]
                d_self = d_seg[:, : self.h1].copy()
                d_mean = np.sum(d_seg[:, self.h1 : 2 * self.h1], axis=0, keepdims=True) / float(k)
                d_max = np.sum(d_seg[:, 2 * self.h1 :], axis=0)
                d_self += d_mean
                np.add.at(d_self, (argmax_list[i], cols), d_max)
                d_pi_h1[cur : cur + k] = d_self
                cur += k
        else:
            d_pi_h1 = d_h1_in
        d_pi_z1 = d_pi_h1 * (1.0 - pi_h1 * pi_h1)
        g_pi_W1 = X.T @ d_pi_z1
        g_pi_b1 = np.sum(d_pi_z1, axis=0)

        grads: Dict[str, np.ndarray] = {
            "pi_W1": g_pi_W1,
            "pi_b1": g_pi_b1,
            "pi_W2": g_pi_W2,
            "pi_b2": g_pi_b2,
            "pi_W3": g_pi_W3,
            "pi_b3": g_pi_b3,
            "vf_W1": g_vf_W1,
            "vf_b1": g_vf_b1,
            "vf_W2": g_vf_W2,
            "vf_b2": g_vf_b2,
            "vf_W3": g_vf_W3,
            "vf_b3": g_vf_b3,
        }
        metrics: Dict[str, float] = {
            "policy_loss": float(policy_loss),
            "value_loss": float(value_loss),
            "entropy": float(entropy),
            "total_loss": float(total_loss),
            "approx_kl": float(approx_kl),
            "clip_frac": float(clip_frac),
        }
        return metrics, grads

    def _adam_step(
        self,
        grads: Mapping[str, np.ndarray],
        *,
        lr: float,
        max_grad_norm: float = 0.5,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        sq_norm = 0.0
        for k in _PARAM_NAMES:
            g = grads[k]
            sq_norm += float(np.sum(g * g))
        grad_norm = float(np.sqrt(sq_norm))
        clip_scale = 1.0
        if max_grad_norm > 0.0 and grad_norm > max_grad_norm:
            clip_scale = max_grad_norm / (grad_norm + 1e-12)

        self._adam_t += 1
        bc1 = 1.0 - beta1 ** self._adam_t
        bc2 = 1.0 - beta2 ** self._adam_t
        step_size = lr * float(np.sqrt(bc2)) / bc1

        for k in _PARAM_NAMES:
            g = grads[k] * clip_scale
            m = self._adam_m[k]
            v = self._adam_v[k]
            m *= beta1
            m += (1.0 - beta1) * g
            v *= beta2
            v += (1.0 - beta2) * (g * g)
            self.params[k] -= step_size * (m / (np.sqrt(v) + eps))

    def ppo_update(
        self,
        batch: Sequence[SampleLike],
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.02,
        epochs: int = 4,
        minibatch_size: int = 128,
        lr: float = 3e-4,
        max_grad_norm: float = 0.5,
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """执行真实 Masked PPO 多轮小批量更新，返回全部有限统计指标。"""
        n = len(batch)
        if n == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_frac": 0.0,
            }

        rng = np.random.default_rng(seed if seed is not None else (self._adam_t + 17))
        mb = max(1, min(int(minibatch_size), n))

        acc_pi = 0.0
        acc_vf = 0.0
        acc_ent = 0.0
        acc_kl = 0.0
        acc_clip = 0.0
        updates = 0

        for _ep in range(max(1, int(epochs))):
            perm = rng.permutation(n)
            for start in range(0, n, mb):
                idxs = perm[start : start + mb]
                sub = [batch[int(j)] for j in idxs]
                metrics, grads = self.compute_loss_and_grads(
                    sub,
                    clip_eps=clip_eps,
                    vf_coef=vf_coef,
                    ent_coef=ent_coef,
                )
                self._adam_step(grads, lr=lr, max_grad_norm=max_grad_norm)
                acc_pi += metrics["policy_loss"]
                acc_vf += metrics["value_loss"]
                acc_ent += metrics["entropy"]
                acc_kl += metrics["approx_kl"]
                acc_clip += metrics["clip_frac"]
                updates += 1

        inv_u = 1.0 / float(max(1, updates))
        return {
            "policy_loss": float(acc_pi * inv_u),
            "value_loss": float(acc_vf * inv_u),
            "entropy": float(acc_ent * inv_u),
            "approx_kl": float(acc_kl * inv_u),
            "clip_frac": float(acc_clip * inv_u),
        }

    def numerical_grad_check(
        self,
        samples: Sequence[SampleLike],
        *,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.02,
        eps: float = 1e-6,
        max_coords_per_tensor: int = 8,
        seed: int = 0,
    ) -> float:
        """用中心有限差分校验 Actor 与 Critic 解析梯度，返回最大相对误差。"""
        _metrics, grads = self.compute_loss_and_grads(
            samples, clip_eps=clip_eps, vf_coef=vf_coef, ent_coef=ent_coef
        )
        rng = np.random.default_rng(seed)
        max_rel_err = 0.0

        for name in _PARAM_NAMES:
            arr = self.params[name]
            g_arr = grads[name]
            flat_size = arr.size
            if flat_size <= max_coords_per_tensor:
                coords = list(range(flat_size))
            else:
                coords = [int(i) for i in rng.choice(flat_size, size=max_coords_per_tensor, replace=False)]

            for flat_idx in coords:
                idx = np.unravel_index(flat_idx, arr.shape)
                orig = float(arr[idx])

                arr[idx] = orig + eps
                loss_pos, _ = self.compute_loss_and_grads(
                    samples, clip_eps=clip_eps, vf_coef=vf_coef, ent_coef=ent_coef
                )
                arr[idx] = orig - eps
                loss_neg, _ = self.compute_loss_and_grads(
                    samples, clip_eps=clip_eps, vf_coef=vf_coef, ent_coef=ent_coef
                )
                arr[idx] = orig

                num_g = (loss_pos["total_loss"] - loss_neg["total_loss"]) / (2.0 * eps)
                ana_g = float(g_arr[idx])
                denom = max(1e-8, abs(num_g) + abs(ana_g))
                rel_err = abs(num_g - ana_g) / denom
                if rel_err > max_rel_err:
                    max_rel_err = rel_err

        return float(max_rel_err)

    # ------------------------------------------------------------------
    # Atomic .npz persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "h1": self.h1,
            "h2": self.h2,
            "scope": self.scope,
            "arch_type": self.arch_type,
            "step_count": self.step_count,
            "iters": self.iters,
            "extra_meta": self.extra_meta,
        }
        payload: Dict[str, Any] = {k: self.params[k] for k in _PARAM_NAMES}
        payload["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))

        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            with tmp_path.open("wb") as fh:
                np.savez(fh, **payload)
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return target

    @staticmethod
    def _upgrade_legacy_51_weights(
        raw_weights: Dict[str, np.ndarray],
        old_state_dim: int,
        old_action_dim: int,
    ) -> Dict[str, np.ndarray]:
        """将旧版 51 祝福权重 (177/136) 按祝福 ID 精确零损失投影到 55 祝福基础维度 (181/140)。"""
        s_off = GLOBAL_SCALAR_DIM + NUM_PHASES + NUM_PENDING_CHOICES  # 29
        a_off = NUM_ACTION_TYPES + SHOP_ITEM_SCALAR_DIM  # 24
        old_n = len(LEGACY_51_BLESSING_ID_LIST)  # 51
        new_n = len(BLESSING_ID_TO_IDX)  # 55
        s_tail = old_state_dim - (s_off + old_n)  # 97
        a_tail = old_action_dim - (a_off + old_n)  # 61
        target_sd = s_off + new_n + s_tail  # 181
        target_ad = a_off + new_n + a_tail  # 140

        upgraded: Dict[str, np.ndarray] = {k: np.asarray(v, dtype=np.float64).copy() for k, v in raw_weights.items()}

        # 1) vf_W1: [old_state_dim, h1] -> [target_sd, h1]
        old_vf = upgraded["vf_W1"]
        new_vf = np.zeros((target_sd, old_vf.shape[1]), dtype=np.float64)
        new_vf[:s_off] = old_vf[:s_off]
        for old_i, bid in enumerate(LEGACY_51_BLESSING_ID_LIST):
            new_vf[s_off + BLESSING_ID_TO_IDX[bid]] = old_vf[s_off + old_i]
        new_vf[s_off + new_n : s_off + new_n + s_tail] = old_vf[s_off + old_n : s_off + old_n + s_tail]
        upgraded["vf_W1"] = new_vf

        # 2) pi_W1: [old_state_dim + old_action_dim, h1] -> [target_sd + target_ad, h1]
        old_pi = upgraded["pi_W1"]
        new_pi = np.zeros((target_sd + target_ad, old_pi.shape[1]), dtype=np.float64)
        # state part
        new_pi[:s_off] = old_pi[:s_off]
        for old_i, bid in enumerate(LEGACY_51_BLESSING_ID_LIST):
            new_pi[s_off + BLESSING_ID_TO_IDX[bid]] = old_pi[s_off + old_i]
        new_pi[s_off + new_n : s_off + new_n + s_tail] = old_pi[s_off + old_n : s_off + old_n + s_tail]
        # action part
        old_a0 = old_state_dim
        new_a0 = target_sd
        new_pi[new_a0 : new_a0 + a_off] = old_pi[old_a0 : old_a0 + a_off]
        for old_i, bid in enumerate(LEGACY_51_BLESSING_ID_LIST):
            new_pi[new_a0 + a_off + BLESSING_ID_TO_IDX[bid]] = old_pi[old_a0 + a_off + old_i]
        new_pi[new_a0 + a_off + new_n : new_a0 + a_off + new_n + a_tail] = old_pi[
            old_a0 + a_off + old_n : old_a0 + a_off + old_n + a_tail
        ]
        upgraded["pi_W1"] = new_pi
        return upgraded

    @staticmethod
    def _pad_state_tail_weights(
        raw_weights: Dict[str, np.ndarray],
        old_state_dim: int,
        action_dim: int,
        new_state_dim: int,
    ) -> Dict[str, np.ndarray]:
        """将旧版状态尾维零损失零填充扩展至当前 STATE_DIM（例如 181 -> 189）。"""
        upgraded: Dict[str, np.ndarray] = {k: np.asarray(v, dtype=np.float64).copy() for k, v in raw_weights.items()}

        old_vf = upgraded["vf_W1"]
        new_vf = np.zeros((new_state_dim, old_vf.shape[1]), dtype=np.float64)
        new_vf[:old_state_dim] = old_vf[:old_state_dim]
        upgraded["vf_W1"] = new_vf

        old_pi = upgraded["pi_W1"]
        new_pi = np.zeros((new_state_dim + action_dim, old_pi.shape[1]), dtype=np.float64)
        new_pi[:old_state_dim] = old_pi[:old_state_dim]
        new_pi[new_state_dim : new_state_dim + action_dim] = old_pi[
            old_state_dim : old_state_dim + action_dim
        ]
        upgraded["pi_W1"] = new_pi
        return upgraded

    @classmethod
    def load(cls, path: Union[str, Path]) -> ActorCriticNet:
        src = Path(path)
        with np.load(src, allow_pickle=False) as data:
            meta_raw = data["meta_json"].item()
            if isinstance(meta_raw, bytes):
                meta_raw = meta_raw.decode("utf-8")
            meta = json.loads(str(meta_raw))
            raw_weights = {k: data[k] for k in _PARAM_NAMES}
            sd = int(meta["state_dim"])
            ad = int(meta["action_dim"])
            extra_meta = dict(meta.get("extra_meta", {}))
            if sd == 177 and ad == 136 and ACTION_DIM == 140:
                raw_weights = cls._upgrade_legacy_51_weights(raw_weights, sd, ad)
                sd, ad = 181, 140
                extra_meta["upgraded_from_51"] = True
            if sd < STATE_DIM and ad == ACTION_DIM:
                raw_weights = cls._pad_state_tail_weights(raw_weights, sd, ad, STATE_DIM)
                extra_meta["upgraded_state_from"] = sd
                sd = STATE_DIM
            net = cls(
                state_dim=sd,
                action_dim=ad,
                h1=int(meta["h1"]),
                h2=int(meta["h2"]),
                seed=0,
                scope=str(meta.get("scope", "shop")),
                arch_type=str(meta.get("arch_type", "mlp")),
                step_count=int(meta.get("step_count", 0)),
                iters=int(meta.get("iters", 0)),
                extra_meta=extra_meta,
            )
            net.load_weights(raw_weights)
        return net


def _make_public_fast_env(obs: PlayerObservation, config: SimRulesConfig) -> Any:
    """构建仅包含公开观测的轻量 shim，供无 env 或 casual_mode 下的 _fast_rollout_action 使用。"""
    self_p = PlayerSimState(
        seat=obs.seat,
        name=obs.name,
        alive=obs.alive,
        hp_carrot=obs.hp_carrot,
        hp_max=obs.hp_max,
        gold=obs.gold,
        base_point_limit=obs.base_point_limit,
        perm_extra_points=obs.perm_extra_points,
        deck_cards=list(obs.deck_cards),
        blessing_ids=list(obs.blessing_ids),
        blessing_params=dict(obs.blessing_params),
        hand=list(obs.hand),
        remaining_deck=list(obs.remaining_deck),
        discarded=list(obs.discarded),
        round_limit=obs.round_limit,
        round_extra_points=obs.round_extra_points,
        round_score_bonus=obs.round_score_bonus,
        decision_done=obs.decision_done,
        is_busted=obs.is_busted,
        pending_choice=obs.pending_choice,
    )
    players: List[PlayerSimState] = [self_p]
    for opp in obs.opponents:
        vis = int(opp.visible_score or 0)
        players.append(
            PlayerSimState(
                seat=opp.seat,
                name=opp.name,
                alive=opp.alive,
                hp_carrot=opp.hp_carrot,
                hp_max=opp.hp_max,
                gold=opp.gold,
                base_point_limit=opp.point_limit,
                round_limit=opp.point_limit,
                round_extra_points=opp.extra_points,
                round_score_bonus=opp.round_score_bonus,
                score_override=vis,
                score_override_hand_len=0,
                hand=[],
                blessing_ids=list(opp.blessing_ids),
                blessing_params=dict(opp.blessing_params),
                decision_done=opp.decision_done,
                is_busted=opp.is_busted,
            )
        )
    players.sort(key=lambda pl: pl.seat)
    return SimpleNamespace(
        config=config,
        state=SimpleNamespace(round_num=obs.round_num, players=players),
    )


class RLBot:
    """实现 Policy 协议的强化学习智能体，支持 shop/full 作用域及多种牌桌后端。"""

    def __init__(
        self,
        net: ActorCriticNet,
        db: BlessingDB,
        scope: str = "shop",
        table_backend: str = "heuristic",
        env: Optional[WitchcraftBrawlEnv] = None,
        ismcts_sims: int = 32,
        deterministic: bool = False,
        casual_mode: bool = False,
        temperature: float = 1.0,
    ) -> None:
        if scope not in ("shop", "full"):
            raise ValueError(f"Unsupported RLBot scope: {scope!r}")
        if table_backend not in ("heuristic", "ismcts", "fast"):
            raise ValueError(f"Unsupported table_backend: {table_backend!r}")

        self.net = net
        self.db = db
        self.scope = scope
        self.table_backend = table_backend
        self.env = env
        self.ismcts_sims = int(ismcts_sims)
        self.deterministic = bool(deterministic)
        self.casual_mode = bool(casual_mode)
        self.temperature = max(0.05, float(temperature))

        self._config = env.config if env is not None else SimRulesConfig()
        self._heur_bot: Optional[HeuristicBot] = None
        self._ismcts_bot: Optional[ISMCTSBot] = None

    def _get_heur_bot(self) -> HeuristicBot:
        if self._heur_bot is None:
            self._heur_bot = HeuristicBot(self.db, env=self.env)
        return self._heur_bot

    def _get_ismcts_bot(self) -> ISMCTSBot:
        if self._ismcts_bot is None:
            v_fn = (
                (lambda o: float(self.net.value(encode_state(o, self.db))))
                if self.scope == "full"
                else None
            )
            self._ismcts_bot = ISMCTSBot(
                self.db,
                config=self._config,
                ismcts_config=ISMCTSConfig(num_simulations=self.ismcts_sims),
                env=self.env,
                casual_mode=self.casual_mode,
                value_fn=v_fn,
            )
        return self._ismcts_bot

    def select_action_with_info(
        self,
        obs: PlayerObservation,
        legal_actions: Sequence[Action],
        rng: Any,
    ) -> Tuple[Action, np.ndarray, np.ndarray, int, float, float]:
        """执行网络决策并返回 (action, state_vec, act_vecs, chosen_idx, logp, value)。"""
        eff_obs = _mask_casual_obs(obs) if self.casual_mode else obs
        s_vec = encode_state(eff_obs, self.db)
        a_vecs = encode_legal_actions(eff_obs, legal_actions, self.db)
        probs, log_probs, logits, val = self.net.policy_and_value(s_vec, a_vecs)

        if self.deterministic or len(legal_actions) == 1:
            chosen_idx = int(np.argmax(probs))
        else:
            if abs(self.temperature - 1.0) > 1e-6:
                scaled = np.asarray(logits, dtype=np.float64) / self.temperature
                scaled = scaled - float(np.max(scaled))
                exp_s = np.exp(scaled)
                sample_probs = exp_s / max(1e-12, float(np.sum(exp_s)))
            else:
                sample_probs = probs
            u = float(rng.random())
            cdf = 0.0
            chosen_idx = len(legal_actions) - 1
            for i in range(len(legal_actions)):
                cdf += float(sample_probs[i])
                if u <= cdf:
                    chosen_idx = i
                    break

        return (
            legal_actions[chosen_idx],
            s_vec,
            a_vecs,
            chosen_idx,
            float(log_probs[chosen_idx]),
            float(val),
        )

    def select_action(
        self,
        obs: PlayerObservation,
        legal_actions: list[Action],
        rng: Any,
    ) -> Action:
        if len(legal_actions) == 1:
            return legal_actions[0]

        eff_obs = _mask_casual_obs(obs) if self.casual_mode else obs
        # scope="full" + table_backend="ismcts" 启用 AlphaZero 范式：ISMCTS 搜索 + 网络自学 V(s) 叶节点估值
        if eff_obs.phase == "TABLE" and self.table_backend == "ismcts":
            return self._get_ismcts_bot().select_action(eff_obs, legal_actions, rng)
        use_net = (self.scope == "full") or (eff_obs.phase == "SHOP")
        if use_net:
            action, _s, _a, _c, _lp, _v = self.select_action_with_info(
                eff_obs, legal_actions, rng
            )
            return action

        if self.table_backend == "heuristic":
            return self._get_heur_bot().select_action(eff_obs, legal_actions, rng)

        # table_backend == "fast"
        if self.env is not None and not self.casual_mode:
            return _fast_rollout_action(self.env, eff_obs.seat, legal_actions, rng)
        shim_env = _make_public_fast_env(eff_obs, self._config)
        return _fast_rollout_action(shim_env, eff_obs.seat, legal_actions, rng)
