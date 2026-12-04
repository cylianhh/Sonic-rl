"""Diagnostic : joue un épisode avec l'agent et affiche x, action et Q-values.

Usage : python diagnose.py [checkpoint.pt] [--eps 0.0] [--steps 1500]

Lecture :
- Q presque égaux + x figé      -> Q plat (problème de récompense / d'exploration)
- une action domine nettement   -> réseau confiant (vérifier si c'est la bonne)
"""
import argparse

import numpy as np
import stable_retro as retro

from agent_dqn import (
    ACTION_NAMES,
    ACTIONS_MAP,
    DEFAULT_CHECKPOINT_PATH,
    FRAME_SKIP,
    DQNAgent,
    FrameStack,
    step_skip,
)

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", nargs="?", default=DEFAULT_CHECKPOINT_PATH)
parser.add_argument("--eps", type=float, default=0.0, help="epsilon d'évaluation")
parser.add_argument("--steps", type=int, default=1500)
args = parser.parse_args()

env = retro.make(game="SonicTheHedgehog2-Genesis-v0", render_mode=None)
agent = DQNAgent(n_actions=len(ACTIONS_MAP))
agent.load(args.checkpoint, load_memory=False)

stacker = FrameStack(4)
obs, _ = env.reset()
state = stacker.reset(obs)
counts = np.zeros(len(ACTIONS_MAP), dtype=int)
best_x = env.data.lookup_value("x")
last_progress_step = 0

for t in range(args.steps):
    q = agent.q_values(state)
    a = agent.select_action(state, eval_mode=True, eval_eps=args.eps)
    counts[a] += 1

    obs, terminated, truncated = step_skip(env, ACTIONS_MAP[a], FRAME_SKIP)
    state = stacker.step(obs)

    x = env.data.lookup_value("x")
    if x > best_x:
        best_x, last_progress_step = x, t

    if t % 15 == 0:
        print(f"t={t:4d} x={x:5d} y={env.data.lookup_value('y'):4d} "
              f"anneaux={env.data.lookup_value('rings'):3d} action={ACTION_NAMES[a]:<12} "
              f"Q={np.round(q, 2)} écart(max-min)={q.max() - q.min():.2f}")

    if terminated or truncated:
        print("Fin d'épisode (mort / game over).")
        break

print("\nRépartition des actions :", dict(zip(ACTION_NAMES, counts.tolist())))
print(f"x max atteint : {best_x} (dernier progrès au pas {last_progress_step})")
env.close()