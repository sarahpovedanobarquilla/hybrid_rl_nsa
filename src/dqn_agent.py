
from typing import Optional, Dict, Any, Tuple
import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from src.q_network import QNetwork
from src.exploration import hybrid_epsilon
from src.immune_nsa import NegativeSelectionModule


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        lr: float,
        gamma: float,
        target_update_freq: int,
        device: torch.device,
        use_nsa: bool = False,
        nsa_module: Optional[NegativeSelectionModule] = None,
        novelty_weight: float = 0.0,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.target_update_freq = target_update_freq
        self.device = device

        self.q_net = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_q_net = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

        self.use_nsa = use_nsa
        self.nsa_module = nsa_module
        self.novelty_weight = novelty_weight

        self.update_steps = 0
    
    def select_action(self, state: np.ndarray, epsilon: float) -> Tuple[int, Dict[str, Any]]:
        novelty_score = 0.0
        effective_epsilon = epsilon
        min_distance = 0.0
        active_fraction = 0.0
        num_detectors = 0

        if self.use_nsa and self.nsa_module is not None:
            stats = self.nsa_module.novelty(state)
            novelty_score = stats.novelty_score
            min_distance = stats.min_distance
            active_fraction = stats.active_fraction
            num_detectors = stats.num_detectors

            eps_info = hybrid_epsilon(
                base_epsilon=epsilon,
                novelty_score=novelty_score,
                novelty_weight=self.novelty_weight,
                max_epsilon=1.0,
            )
            effective_epsilon = eps_info.effective_epsilon

        if random.random() < effective_epsilon:
            action = random.randrange(self.action_dim)
        else:
            state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                q_values = self.q_net(state_t)
            action = int(torch.argmax(q_values, dim=1).item())

        info = {
            "novelty_score": novelty_score,
            "effective_epsilon": effective_epsilon,
            "min_distance": min_distance,
            "active_fraction": active_fraction,
            "num_detectors": num_detectors,
        }
        return action, info

    def update(self, batch):
        states, actions, rewards, next_states, dones = batch

        states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.q_net(states_t).gather(1, actions_t)

        with torch.no_grad():
            next_q_values = self.target_q_net(next_states_t).max(dim=1, keepdim=True)[0]
            targets = rewards_t + self.gamma * (1.0 - dones_t) * next_q_values

        loss = F.mse_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.update_steps += 1
        if self.update_steps % self.target_update_freq == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())

        return {
            "loss": float(loss.item()),
            "avg_q": float(q_values.mean().item()),
            "avg_target": float(targets.mean().item()),
        }