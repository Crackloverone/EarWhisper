"""提词策略效果自学习（轻量 ε-greedy + 滑动窗口接回成功率）。

策略效果指标：一条耳语发出后，用户在限定窗口内恢复对齐推进（接回成功）记 1，否则记 0。
策略得分取近期窗口成功率与 Laplace 平滑的先验均值，避免少量样本噪声把策略永久拉黑。
数据存于独立 ``training.db.hint_policy_stats``，不写老库。
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

from .training_store import TrainingStore

ALL_STRATEGIES = (
    "ladder_keywords",   # 防依赖阶梯·大纲/关键词
    "ladder_bridge",     # 防依赖阶梯·短桥接/半句骨架
    "brain",             # 提词大脑·灵魂搭档
    "condensed",         # 精炼关键词
    "script_direct",     # 原句直提保底
)


class PolicyLearner:
    def __init__(self, store: Optional[TrainingStore], context_key: str = "self_test",
                 epsilon: float = 0.08, window: int = 30, min_trials: int = 2):
        self.store = store
        self.context_key = str(context_key or "self_test")
        self.epsilon = max(0.0, min(0.5, float(epsilon)))
        self.window = max(10, int(window))
        self.min_trials = max(1, int(min_trials))

    @staticmethod
    def _score(stats: dict[str, Any]) -> tuple[float, int, float]:
        trials = int(stats.get("trials") or 0)
        succ = int(stats.get("successes") or 0)
        recent = list(stats.get("recent") or [])[-40:]
        recent_rate = (sum(recent) / len(recent)) if recent else (succ / trials if trials else 0.5)
        prior = (succ + 1.0) / (trials + 2.0)
        blended = 0.6 * recent_rate + 0.4 * prior
        return blended, trials, recent_rate

    def rank(self, candidates: Optional[Iterable[str]] = None) -> list[tuple[str, float]]:
        cand = list(dict.fromkeys(candidates or ALL_STRATEGIES))
        table: dict[str, dict[str, Any]] = {}
        if self.store is not None:
            try:
                table = self.store.policy_table(self.context_key)
            except Exception:
                table = {}
        scored = []
        for c in cand:
            st = table.get(c) or {}
            score, trials, _r = self._score(st)
            # 样本不足的策略加一点探索红利，让新策略先拿到 min_trials 次机会
            bonus = 0.12 if trials < self.min_trials else 0.0
            scored.append((c, round(min(1.0, score + bonus), 4)))
        scored.sort(key=lambda kv: (-kv[1], ALL_STRATEGIES.index(kv[0]) if kv[0] in ALL_STRATEGIES else 99))
        return scored

    def choose(self, candidates: Optional[Iterable[str]] = None, explore_roll: float = 0.99) -> str:
        ranked = self.rank(candidates)
        if not ranked:
            return "script_direct"
        cand = [c for c, _s in ranked]
        if explore_roll < self.epsilon and len(cand) > 1:
            # 确定性伪探索（按传入 roll 切片选择），便于测试复现
            idx = int((explore_roll / max(1e-6, self.epsilon)) * len(cand)) % len(cand)
            return cand[idx]
        return ranked[0][0]

    def record(self, strategy: str, success: bool) -> None:
        if self.store is None or not strategy:
            return
        try:
            self.store.record_strategy_outcome(self.context_key, strategy, bool(success), window=self.window)
        except Exception:
            pass
