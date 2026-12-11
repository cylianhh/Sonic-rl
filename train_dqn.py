import argparse
import json
import os

import numpy as np
import stable_retro as retro

from agent_dqn import (
    ACTION_NAMES,
    ACTIONS_MAP,
    BEST_CHECKPOINT_PATH,
    DEFAULT_CHECKPOINT_PATH,
    FRAME_SKIP,
    DQNAgent,
    FrameStack,
    step_skip,
)
from reward import SonicReward
from collections import deque

EPISODE_HISTORY_PATH = "episode_history.jsonl"
SAVE_INTERVAL = 5            # sauvegarde (poids seulement) toutes les 5 épisodes
EVAL_INTERVAL = 10           # un épisode d'évaluation (quasi glouton) tous les 10 épisodes

MAX_STEPS_PER_EP = 6000 // FRAME_SKIP        # ~100 s de jeu
STAGNATION_PENALTY_STEPS = 100 // FRAME_SKIP  # ~1,7 s sans nouveau record de x
STAGNATION_TRUNCATE_STEPS = 420 // FRAME_SKIP  # ~7 s sans nouveau record de x
STAGNATION_PENALTY = 0.3

REWARD_SCALE = 0.1           # on normalise au lieu de clipper
STEP_REWARD_CLIP = 100.0     # simple garde-fou (ne coupe plus les bonus)


def detect_level_finished(env, available_vars, start_act=None, start_zone=None):
    if "act" in available_vars and start_act is not None:
        if env.data.lookup_value("act") != start_act:
            return True
    if "zone" in available_vars and start_zone is not None:
        if env.data.lookup_value("zone") != start_zone:
            return True
    if "level_end_bonus" in available_vars and env.data.lookup_value("level_end_bonus") > 0:
        return True
    return False


def get_game_state(env, available_vars):
    """Récupère les variables utiles du jeu selon env.data.list_variables()."""
    x = env.data.lookup_value("x") if "x" in available_vars else 0
    rings = env.data.lookup_value("rings") if "rings" in available_vars else 0
    lives = env.data.lookup_value("lives") if "lives" in available_vars else 3
    score = env.data.lookup_value("score") if "score" in available_vars else 0
    return x, rings, lives, score


def run_episode(env, agent, stacker, reward_calc, available_vars, train=True):
    """Joue un épisode. train=False : évaluation (pas de stockage, pas d'apprentissage)."""
    obs, _ = env.reset()
    state = stacker.reset(obs)
    x, rings, lives, score = get_game_state(env, available_vars)
    reward_calc.reset(x, rings, lives, score=score)
    start_act = env.data.lookup_value("act") if "act" in available_vars else None
    start_zone = env.data.lookup_value("zone") if "zone" in available_vars else None

    best_x = x
    stagnant_steps = 0
    scaled_return = 0.0
    losses, mean_qs = [], []
    action_counts = np.zeros(len(ACTIONS_MAP), dtype=int)
    end_reason = "timeout"

    for _ in range(MAX_STEPS_PER_EP):
        action_idx = agent.select_action(state, eval_mode=not train)
        action_counts[action_idx] += 1

        next_obs, terminated, truncated = step_skip(env, ACTIONS_MAP[action_idx], FRAME_SKIP)
        next_state = stacker.step(next_obs)

        nx, nrings, nlives, nscore = get_game_state(env, available_vars)
        level_finished = detect_level_finished(env, available_vars, start_act, start_zone)

        if nx > best_x:
            best_x = nx
            stagnant_steps = 0
        else:
            stagnant_steps += 1

        shaping_reward = -STAGNATION_PENALTY if stagnant_steps > STAGNATION_PENALTY_STEPS else 0.0

        # touché avec des anneaux, sans perdre de vie
        hit_received = (nlives == lives and rings > 0 and nrings == 0)

        base_reward = reward_calc.calculate(
            x=nx,
            rings=nrings,
            lives=nlives,
            score=nscore,
            hit_received=hit_received,
            level_finished=level_finished,
            dead=terminated,
        )
        step_reward = (base_reward + shaping_reward) * REWARD_SCALE
        step_reward = max(-STEP_REWARD_CLIP, min(STEP_REWARD_CLIP, step_reward))
        scaled_return += step_reward

        stagnant_truncated = stagnant_steps >= STAGNATION_TRUNCATE_STEPS
        terminal = terminated or level_finished          # vraie fin : on ne bootstrap pas
        done = terminal or truncated or stagnant_truncated

        if train:
            agent.store(state, action_idx, step_reward, next_state, terminal)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
                mean_qs.append(agent.last_mean_q)

        state = next_state
        x, rings, lives, score = nx, nrings, nlives, nscore

        if done:
            if level_finished:
                end_reason = "niveau_termine"
            elif terminated:
                end_reason = "game_over"
            elif stagnant_truncated:
                end_reason = "stagnation"
            else:
                end_reason = "truncated"
            break

    stats = reward_calc.get_stats()
    stats["duree_secondes"] = round(stats["steps"] * FRAME_SKIP / 60, 2)
    stats["reward_normalise"] = round(scaled_return, 3)
    stats["fin"] = end_reason
    stats["mode"] = "train" if train else "eval"
    stats["loss_moyenne"] = round(float(np.mean(losses)), 4) if losses else None
    stats["q_max_moyen"] = round(float(np.mean(mean_qs)), 3) if mean_qs else None
    stats["actions"] = {name: int(c) for name, c in zip(ACTION_NAMES, action_counts)}
    return stats


def log_episode(agent, stats, batch_ep, batch_total):
    record = {"episode": agent.episodes_completed, "batch_episode": batch_ep,
              "batch_size": batch_total, "epsilon": round(agent.epsilon(), 4), **stats}
    with open(EPISODE_HISTORY_PATH, "a", encoding="utf-8") as history:
        history.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--fresh", action="store_true", help="ignore le checkpoint existant")
    args = parser.parse_args()

    env = retro.make(game="SonicTheHedgehog2-Genesis-v0", render_mode=None)
    reward_calc = SonicReward()
    agent = DQNAgent(n_actions=len(ACTIONS_MAP))
    stacker = FrameStack(k=4)
    print(f"Device : {agent.device}")

    if os.path.exists(DEFAULT_CHECKPOINT_PATH) and not args.fresh:
        agent.load(DEFAULT_CHECKPOINT_PATH)
        print(f"Checkpoint chargé : {agent.episodes_completed} épisode(s), "
              f"{agent.steps_done} décision(s), eps={agent.epsilon():.2f} "
              f"(le buffer repart vide)")
    else:
        print("Nouvel entraînement depuis zéro.")

    try:
        env.reset()
        available_vars = set(env.data.list_variables())
        recent = deque(maxlen=100)   # 1 = niveau terminé, 0 = non, sur les 100 derniers épisodes
        best_rate = 0                # meilleur taux atteint (en %, car la fenêtre fait 100 épisodes)

        for ep in range(1, args.episodes + 1):
            stats = run_episode(env, agent, stacker, reward_calc, available_vars, train=True)
            agent.episodes_completed += 1
            log_episode(agent, stats, ep, args.episodes)

            print(
                f"Ép. {agent.episodes_completed} ({ep}/{args.episodes}) | "
                f"Prog max: {stats['progression_max']} | Reward: {stats['reward_normalise']} | "
                f"Anneaux: {stats['anneaux_collectes']} | Fin: {stats['fin']} | "
                f"Q̄: {stats['q_max_moyen']} | Loss: {stats['loss_moyenne']} | "
                f"Eps: {agent.epsilon():.2f}"
            )
            print(f"      Actions : {stats['actions']}")

            recent.append(1 if stats["niveau_termine"] else 0)
            if len(recent) == 100 and sum(recent) > best_rate:
                best_rate = sum(recent)
                agent.save(BEST_CHECKPOINT_PATH)
                print(f"      Nouveau meilleur taux de réussite (100 derniers ép.) : {best_rate}%")

            if ep % SAVE_INTERVAL == 0:
                agent.save(DEFAULT_CHECKPOINT_PATH)

            if ep % EVAL_INTERVAL == 0:
                ev = run_episode(env, agent, stacker, reward_calc, available_vars, train=False)
                log_episode(agent, ev, ep, args.episodes)
                print(f"   >>> ÉVAL (quasi glouton) | Prog max: {ev['progression_max']} | "
                      f"Fin: {ev['fin']} | Actions: {ev['actions']}")

        agent.save(DEFAULT_CHECKPOINT_PATH)
    except KeyboardInterrupt:
        print("\nInterruption détectée : sauvegarde du checkpoint en cours...")
        agent.save(DEFAULT_CHECKPOINT_PATH)
    finally:
        env.close()


if __name__ == "__main__":
    main()