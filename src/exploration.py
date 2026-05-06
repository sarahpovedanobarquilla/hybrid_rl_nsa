from dataclasses import dataclass

@dataclass
class ExplorationInfo:
    base_epsilon: float
    novelty_score: float
    effective_epsilon: float


def hybrid_epsilon(
    base_epsilon: float,
    novelty_score: float,
    novelty_weight: float,
    max_epsilon: float = 1.0,
) -> ExplorationInfo:
    effective = min(max_epsilon, base_epsilon + novelty_weight * novelty_score)
    return ExplorationInfo(
        base_epsilon=base_epsilon,
        novelty_score=novelty_score,
        effective_epsilon=effective,
    )