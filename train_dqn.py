import json
import os

import stable_retro as retro
from agent_dqn import ACTIONS_MAP, DEFAULT_CHECKPOINT_PATH, DQNAgent, FrameStack
from reward import SonicReward


EPISODE_HISTORY_PATH = "episode_history.jsonl"


def get_game_state(env):
    """Adaptez les clés selon env.data.list_variables()."""
    x = env.data.lookup_value("x") if "x" in env.data.list_variables() else 0
    rings = env.data.lookup_value("rings") if "rings" in env.data.list_variables() else 0
    lives = env.data.lookup_value("lives") if "lives" in env.data.list_variables() else 3
    return x, rings, lives


def main():
    env = retro.make(game="SonicTheHedgehog2-Genesis-v0", render_mode=None)
    reward_calc = SonicReward()
    agent = DQNAgent(n_actions=len(ACTIONS_MAP))
    stacker = FrameStack(k=4)
    if os.path.exists(DEFAULT_CHECKPOINT_PATH):
        agent.load(DEFAULT_CHECKPOINT_PATH)
        print(
            f"Checkpoint chargé : {agent.episodes_completed} épisode(s), "
            f"{len(agent.memory)} expérience(s) en mémoire."
        )
    elif os.path.exists("dqn_sonic2_ep50.pt"):
        agent.load("dqn_sonic2_ep50.pt")
        print("Ancien modèle entraîné chargé ; le buffer d'expériences repartira vide.")

    episodes = 500
    max_steps_per_ep = 4500  # ~75s à 60 FPS

    try:
        for ep in range(1, episodes + 1):
            obs, _ = env.reset()
            state = stacker.reset(obs)
            x, rings, lives = get_game_state(env)
            reward_calc.reset(x, rings, lives)

            for step in range(max_steps_per_ep):
                action_idx = agent.select_action(state)
                action_vec = ACTIONS_MAP[action_idx]

                next_obs, _, terminated, truncated, _ = env.step(action_vec)
                next_state = stacker.step(next_obs)

                nx, nrings, nlives = get_game_state(env)
                done = terminated or truncated

                step_reward = reward_calc.calculate(
                    x=nx,
                    rings=nrings,
                    lives=nlives,
                    hit_received=(nlives < lives and nrings == 0),
                    level_finished=False,
                    dead=done,
                )

                agent.store(state, action_idx, step_reward, next_state, done)
                agent.train_step()

                state = next_state
                x, rings, lives = nx, nrings, nlives

                if done:
                    break

            stats = reward_calc.get_stats()
            agent.episodes_completed += 1
            episode_record = {
                "episode": agent.episodes_completed,
                "batch_episode": ep,
                "batch_size": episodes,
                **stats,
            }
            with open(EPISODE_HISTORY_PATH, "a", encoding="utf-8") as history:
                history.write(json.dumps(episode_record, ensure_ascii=False) + "\n")

            print(
                f"Épisode {agent.episodes_completed} "
                f"(salve {ep}/{episodes}) | Reward: {stats['reward_total']} | "
                f"Prog max: {stats['progression_max']} | Anneaux: {stats['anneaux_collectes']} | "
                f"Eps: {agent.epsilon():.2f}"
            )

        agent.save(DEFAULT_CHECKPOINT_PATH)
    finally:
        env.close()


if __name__ == "__main__":
    main()