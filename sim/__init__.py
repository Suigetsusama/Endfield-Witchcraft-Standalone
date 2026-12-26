from __future__ import annotations

from importlib import import_module
from typing import Any

from sim.agents import HeuristicBot, Policy, RandomBot, run_match
from sim.blessings_engine import (
    ALL_ENCHANTMENTS,
    DEFAULT_REGISTRY,
    FULL_IMPLEMENTED_BLESSINGS,
    IMPLEMENTED_BLESSINGS,
    M1_IMPLEMENTED_BLESSINGS,
    M2_IMPLEMENTED_BLESSINGS,
    M2_NEW_BLESSINGS,
    M2E_NEW_BLESSINGS,
    OMEN_NEW_BLESSINGS,
    BlessingRegistry,
)
from sim.config import SimRulesConfig, failure_penalty
from sim.env import WitchcraftBrawlEnv, observation_to_game_state
from sim.shop_engine import (
    BLESSING_TO_ARCHETYPE,
    OFFICIAL_ARCHETYPE_POOLS,
    OFFICIAL_R1_SLOT0_BLESSINGS,
    OFFICIAL_R1_SLOT1_BLESSINGS,
    OFFICIAL_R1_SLOT2_BLESSINGS,
    OFFICIAL_R1_STARTER_BLESSINGS,
    ShopEngine,
)
from sim.state import (
    Action,
    ActionType,
    MatchSimState,
    PendingChoice,
    PlayerObservation,
    PlayerSimState,
    PublicOpponentView,
)

# replay_calibrator / ismcts 采用惰性导入：避免 `python -m sim.<module>`
# 在 runpy 执行前就因包初始化导入自身而触发 RuntimeWarning。
_LAZY_CALIBRATOR_ATTRS = frozenset(
    {
        "CalibrationMetrics",
        "CalibrationReport",
        "collect_sim_metrics",
        "compare_metrics",
        "extract_real_metrics",
        "format_calibration_report",
    }
)
_LAZY_ISMCTS_ATTRS = frozenset(
    {
        "ISMCTSBot",
        "ISMCTSConfig",
        "ISMCTSResult",
        "TableISMCTSSolver",
        "determinize_table_env",
    }
)
_LAZY_RL_FEATURES_ATTRS = frozenset(
    {
        "ACTION_DIM",
        "STATE_DIM",
        "encode_action",
        "encode_state",
    }
)
_LAZY_RL_AGENT_ATTRS = frozenset(
    {
        "ActorCriticNet",
        "RLBot",
    }
)
_LAZY_COACH_ATTRS = frozenset(
    {
        "CoachActionOption",
        "CoachAdvice",
        "WitchcraftGoCoach",
        "format_action_cn",
    }
)
_LAZY_PERSONA_ATTRS = frozenset(
    {
        "ALL_SUPPORTED_DIFFICULTY_KEYS",
        "CatBot",
        "GodBot",
        "LEGACY_DIFFICULTY_KEYS",
        "MasterBot",
        "MortalBot",
        "PERSONA_DIFFICULTY_KEYS",
        "PERSONA_META",
        "build_persona_bot",
        "difficulty_badge_color",
        "difficulty_short_badge",
        "normalize_difficulty_key",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_CALIBRATOR_ATTRS:
        module = import_module("sim.replay_calibrator")
        return getattr(module, name)
    if name in _LAZY_ISMCTS_ATTRS:
        module = import_module("sim.ismcts")
        return getattr(module, name)
    if name in _LAZY_RL_FEATURES_ATTRS:
        module = import_module("sim.rl_features")
        return getattr(module, name)
    if name in _LAZY_RL_AGENT_ATTRS:
        module = import_module("sim.rl_agent")
        return getattr(module, name)
    if name in _LAZY_COACH_ATTRS:
        module = import_module("sim.coach")
        return getattr(module, name)
    if name in _LAZY_PERSONA_ATTRS:
        module = import_module("sim.personas")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ACTION_DIM",
    "ALL_ENCHANTMENTS",
    "ALL_SUPPORTED_DIFFICULTY_KEYS",
    "Action",
    "ActionType",
    "ActorCriticNet",
    "BLESSING_TO_ARCHETYPE",
    "BlessingRegistry",
    "CalibrationMetrics",
    "CalibrationReport",
    "CatBot",
    "CoachActionOption",
    "CoachAdvice",
    "DEFAULT_REGISTRY",
    "FULL_IMPLEMENTED_BLESSINGS",
    "GodBot",
    "HeuristicBot",
    "IMPLEMENTED_BLESSINGS",
    "ISMCTSBot",
    "ISMCTSConfig",
    "ISMCTSResult",
    "LEGACY_DIFFICULTY_KEYS",
    "M1_IMPLEMENTED_BLESSINGS",
    "M2_IMPLEMENTED_BLESSINGS",
    "M2_NEW_BLESSINGS",
    "M2E_NEW_BLESSINGS",
    "MasterBot",
    "MatchSimState",
    "MortalBot",
    "OFFICIAL_ARCHETYPE_POOLS",
    "OFFICIAL_R1_SLOT0_BLESSINGS",
    "OFFICIAL_R1_SLOT1_BLESSINGS",
    "OFFICIAL_R1_SLOT2_BLESSINGS",
    "OFFICIAL_R1_STARTER_BLESSINGS",
    "OMEN_NEW_BLESSINGS",
    "PERSONA_DIFFICULTY_KEYS",
    "PERSONA_META",
    "PendingChoice",
    "PlayerObservation",
    "PlayerSimState",
    "Policy",
    "PublicOpponentView",
    "RLBot",
    "RandomBot",
    "STATE_DIM",
    "ShopEngine",
    "SimRulesConfig",
    "TableISMCTSSolver",
    "WitchcraftBrawlEnv",
    "WitchcraftGoCoach",
    "build_persona_bot",
    "collect_sim_metrics",
    "compare_metrics",
    "determinize_table_env",
    "difficulty_badge_color",
    "difficulty_short_badge",
    "encode_action",
    "encode_state",
    "extract_real_metrics",
    "failure_penalty",
    "format_action_cn",
    "format_calibration_report",
    "normalize_difficulty_key",
    "observation_to_game_state",
    "run_match",
]
