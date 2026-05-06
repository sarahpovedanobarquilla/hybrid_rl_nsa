import time
from typing import Dict, Any

import numpy as np

from src.env_utils import make_env, get_state
from src.replay_buffer import ReplayBuffer
from src.immune_nsa import NegativeSelectionModule
from src.dqn_agent import DQNAgent
from src.logger import CSVLogger
from src.utils import get_device, set_seed, ensure_dir


def train(config: Dict[str, Any]) -> None:
    seed = config["seed"]
    set_seed(seed)

    env_id = config["env_id"]
    experiment_name = config["experiment_name"]

    num_episodes = config["training"]["num_episodes"]
    max_steps = config["training"]["max_steps_per_episode"]
    batch_size = config["training"]["batch_size"]
    buffer_capacity = config["training"]["buffer_capacity"]
    min_buffer_size = config["training"]["min_buffer_size"]
    train_freq = config["training"]["train_freq"]

    hidden_dim = config["agent"]["hidden_dim"]
    lr = config["agent"]["lr"]
    gamma = config["agent"]["gamma"]
    target_update_freq = config["agent"]["target_update_freq"]

    eps = config["exploration"]["eps_start"]
    eps_end = config["exploration"]["eps_end"]
    eps_decay = config["exploration"]["eps_decay"]

    use_nsa = config["hybrid"]["use_nsa"]
    novelty_weight = config["hybrid"]["novelty_weight"]

    env, state_dim = make_env(env_id, seed)
    action_dim = env.action_space.n
    device = get_device()

    replay_buffer = ReplayBuffer(buffer_capacity, state_dim)

    nsa_module = None
    if use_nsa:
        nsa_module = NegativeSelectionModule(
            state_dim=state_dim,
            max_detectors=config["nsa"]["max_detectors"],
            distance_threshold=config["nsa"]["distance_threshold"],
            detector_lr=config["nsa"]["detector_lr"],
            seed=seed,
        )

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        lr=lr,
        gamma=gamma,
        target_update_freq=target_update_freq,
        device=device,
        use_nsa=use_nsa,
        nsa_module=nsa_module,
        novelty_weight=novelty_weight,
    )

    log_dir = f"logs/{experiment_name}"
    ensure_dir(log_dir)

    logger = CSVLogger(
        filepath=f"{log_dir}/seed_{seed}.csv",
        fieldnames=[
            "episode",
            "episode_return",
            "success",
            "episode_length",
            "epsilon",
            "effective_epsilon_mean",
            "novelty_mean",
            "min_distance_mean",
            "active_fraction_mean",
            "num_detectors_mean",
            "loss_mean",
            "avg_q_mean",
            "nsa_added_ratio",
            "nsa_updated_ratio",
            "episode_time_sec",
            "total_time_sec",
        ],
    )

    global_start = time.time()

    for episode in range(1, num_episodes + 1):
        obs, info = env.reset(seed=seed + episode)
        state = get_state(obs)

        done = False
        truncated = False
        episode_return = 0.0
        episode_length = 0

        losses = []
        avg_qs = []
        novelty_scores = []
        effective_epsilons = []
        min_distances = []
        active_fractions = []
        detector_counts = []
        added_flags = []
        updated_flags = []

        ep_start = time.time()

        for step in range(max_steps):
            action, action_info = agent.select_action(state, eps)
            next_obs, reward, done, truncated, info = env.step(action)
            next_state = get_state(next_obs)

            replay_buffer.add(state, action, reward, next_state, done or truncated)

            if use_nsa and nsa_module is not None:
                upd = nsa_module.update(state)
                added_flags.append(upd["added_detector"])
                updated_flags.append(upd["updated_existing"])
            else:
                added_flags.append(0.0)
                updated_flags.append(0.0)

            novelty_scores.append(action_info["novelty_score"])
            effective_epsilons.append(action_info["effective_epsilon"])
            min_distances.append(action_info["min_distance"])
            active_fractions.append(action_info["active_fraction"])
            detector_counts.append(action_info["num_detectors"])

            if len(replay_buffer) >= min_buffer_size and (step % train_freq == 0):
                batch = replay_buffer.sample(batch_size)
                update_info = agent.update(batch)
                losses.append(update_info["loss"])
                avg_qs.append(update_info["avg_q"])

            state = next_state
            episode_return += reward
            episode_length += 1

            if done or truncated:
                break

        eps = max(eps_end, eps * eps_decay)

        success_flag = 1 if episode_return > 0 else 0

        logger.log({
            "episode": episode,
            "episode_return": episode_return,
            "episode_length": episode_length,
            "epsilon": eps,
            "effective_epsilon_mean": float(np.mean(effective_epsilons)) if effective_epsilons else eps,
            "novelty_mean": float(np.mean(novelty_scores)) if novelty_scores else 0.0,
            "min_distance_mean": float(np.mean(min_distances)) if min_distances else 0.0,
            "active_fraction_mean": float(np.mean(active_fractions)) if active_fractions else 0.0,
            "num_detectors_mean": float(np.mean(detector_counts)) if detector_counts else 0.0,
            "loss_mean": float(np.mean(losses)) if losses else 0.0,
            "avg_q_mean": float(np.mean(avg_qs)) if avg_qs else 0.0,
            "nsa_added_ratio": float(np.mean(added_flags)) if added_flags else 0.0,
            "nsa_updated_ratio": float(np.mean(updated_flags)) if updated_flags else 0.0,
            "episode_time_sec": time.time() - ep_start,
            "total_time_sec": time.time() - global_start,
        })

        if episode % 20 == 0:
            success_flag = 1 if episode_return > 0 else 0
            print(
                f"[{experiment_name}] Episode {episode}/{num_episodes} | "
                f"Return={episode_return:.2f} | Success={success_flag} | "
                f"Eps={eps:.3f} | Novelty={np.mean(novelty_scores) if novelty_scores else 0.0:.3f}"
            )

    env.close()