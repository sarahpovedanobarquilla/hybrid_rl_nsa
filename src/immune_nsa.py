from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class NSAStats:
    novelty_score: float
    min_distance: float
    active_fraction: float
    num_detectors: int


class NegativeSelectionModule:
    """
    Módulo inspirado en NSA para estimar novedad del estado.

    Idea:
    - Mantenemos un conjunto de detectores en el espacio de estados.
    - Si un estado está lejos de los detectores activos, lo consideramos novedoso.
    - Si vemos estados novedosos, añadimos nuevos detectores o reemplazamos existentes.
    - Si el estado ya es familiar, ajustamos el detector más cercano.
    """

    def __init__(
        self,
        state_dim: int,
        max_detectors: int = 32,
        distance_threshold: float = 0.25,
        detector_lr: float = 0.05,
        seed: int = 0,
    ):
        self.state_dim = state_dim
        self.max_detectors = max_detectors
        self.distance_threshold = distance_threshold
        self.detector_lr = detector_lr

        # Empezamos sin detectores activos.
        # Así el sistema aprende a partir de estados reales.
        self.detectors = np.zeros((max_detectors, state_dim), dtype=np.float32)
        self.is_active = np.zeros(max_detectors, dtype=bool)

        # Guardamos el generador por si luego quieres usarlo
        self.rng = np.random.default_rng(seed)

    def _active_detectors(self) -> np.ndarray:
        return self.detectors[self.is_active]

    def novelty(self, state: np.ndarray) -> NSAStats:
        active = self._active_detectors()

        # Si aún no hay detectores activos, tratamos el estado como totalmente novedoso
        if len(active) == 0:
            return NSAStats(
                novelty_score=1.0,
                min_distance=float("inf"),
                active_fraction=0.0,
                num_detectors=0,
            )

        distances = np.linalg.norm(active - state[None, :], axis=1)
        min_distance = float(np.min(distances))

        # Novedad normalizada de forma suave
        novelty_score = min(1.0, max(0.0, min_distance / (self.distance_threshold + 1e-8)))
        active_fraction = float(self.is_active.mean())

        return NSAStats(
            novelty_score=novelty_score,
            min_distance=min_distance,
            active_fraction=active_fraction,
            num_detectors=int(self.is_active.sum()),
        )

    def update(self, state: np.ndarray) -> Dict[str, float]:
        """
        Actualización adaptativa:
        - si no hay detectores activos, activamos el primero con el estado actual
        - si el estado es muy distinto de los detectores activos, añadimos o reemplazamos detector
        - si no, movemos ligeramente el detector más cercano hacia el estado
        """
        active_idx = np.where(self.is_active)[0]

        if len(active_idx) == 0:
            self.detectors[0] = state.copy()
            self.is_active[0] = True
            return {"added_detector": 1.0, "updated_existing": 0.0}

        active = self.detectors[active_idx]
        distances = np.linalg.norm(active - state[None, :], axis=1)
        closest_local_idx = int(np.argmin(distances))
        closest_global_idx = int(active_idx[closest_local_idx])
        min_distance = float(distances[closest_local_idx])

        # Estado suficientemente novedoso: añadir detector nuevo o reemplazar uno existente
        if min_distance > self.distance_threshold:
            inactive_idx = np.where(~self.is_active)[0]

            if len(inactive_idx) > 0:
                new_idx = int(inactive_idx[0])
                self.detectors[new_idx] = state.copy()
                self.is_active[new_idx] = True
            else:
                # Si ya están todos ocupados, reemplazamos uno activo aleatorio
                replace_idx = int(self.rng.choice(active_idx))
                self.detectors[replace_idx] = state.copy()

            return {"added_detector": 1.0, "updated_existing": 0.0}

        # Estado familiar: ajustamos el detector más cercano hacia el estado
        self.detectors[closest_global_idx] = (
            (1.0 - self.detector_lr) * self.detectors[closest_global_idx]
            + self.detector_lr * state
        )

        return {"added_detector": 0.0, "updated_existing": 1.0}