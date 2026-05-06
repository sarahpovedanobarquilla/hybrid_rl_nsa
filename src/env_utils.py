from typing import Tuple

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np


class FlatMiniGridObservation(gym.ObservationWrapper):
    """
    Convierte la observación dict de MiniGrid en un vector float plano.
    Usamos el campo 'image', que suele tener shape (7, 7, 3).
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        image_space = self.observation_space["image"]
        flat_dim = int(np.prod(image_space.shape))
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=255.0,
            shape=(flat_dim,),
            dtype=np.float32,
        )

    def observation(self, observation):
        image = observation["image"].astype(np.float32)
        flat = image.flatten() / 255.0
        return flat


def make_env(env_id: str, seed: int):
    env = gym.make(env_id)
    env = FlatMiniGridObservation(env)
    obs, info = env.reset(seed=seed)
    return env, obs.shape[0]


def get_state(obs: np.ndarray) -> np.ndarray:
    return np.asarray(obs, dtype=np.float32)