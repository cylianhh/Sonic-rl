import os
import sys

import torch

from agent_dqn import ACTIONS_MAP, DEFAULT_CHECKPOINT_PATH, DQNAgent

path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CHECKPOINT_PATH

if not os.path.exists(path):
    print("Aucun fichier de checkpoint trouvé :", path)
    raise SystemExit(1)

print(f"Taille du fichier : {os.path.getsize(path) / 1e6:.1f} Mo")

raw = torch.load(path, map_location="cpu", weights_only=False)
print("Clés présentes :", list(raw.keys()) if isinstance(raw, dict) else type(raw))
print("Version du format :", raw.get("version", 1) if isinstance(raw, dict) else "?")
if isinstance(raw, dict) and "memory" in raw:
    print("Replay buffer sauvegardé :", len(raw["memory"]), "transitions")
del raw

agent = DQNAgent(n_actions=len(ACTIONS_MAP))
agent.load(path, load_memory=False)
print("Épisodes complétés :", agent.episodes_completed)
print("Décisions d'entraînement :", agent.steps_done)
print("Mises à jour du réseau :", agent.learn_steps)
print("Meilleure progression :", agent.best_progress)
print("Epsilon actuel :", round(agent.epsilon(), 4))