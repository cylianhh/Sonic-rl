import random
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

DEFAULT_CHECKPOINT_PATH = "dqn_sonic2_training.pt" # "dqn_sonic2_v2.pt"
BEST_CHECKPOINT_PATH = "dqn_sonic2_v2_best.pt"
CHECKPOINT_VERSION = 2

FRAME_SKIP = 4

# Actions simplifiées sur le vecteur de 12 boutons (indices issus de sonic_controller.py)
ACTIONS_MAP = [
    [0] * 12,                              # 0 : Rien
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 1 : Droite (RIGHT=7)
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 2 : Saut (JUMP=1)
    [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 3 : Droite + Saut
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 4 : Gauche (LEFT=6)
]

ACTION_NAMES = ["Rien", "Droite", "Saut", "Droite+Saut", "Gauche"]
EXPLORATION_WEIGHTS = [0.05, 0.35, 0.10, 0.40, 0.10]

def preprocess_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0

def step_skip(env, action, skip=FRAME_SKIP):
    """Répète `action` pendant `skip` frames.

    Retourne (observation, terminated, truncated), où l'observation est le max
    pixel à pixel des 2 dernières frames (évite le clignotement des sprites).
    """
    obs = None
    prev_obs = None
    terminated = truncated = False
    for _ in range(skip):
        prev_obs = obs
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    if prev_obs is not None:
        obs = np.maximum(prev_obs, obs)
    return obs, terminated, truncated

class FrameStack:
    def __init__(self, k=4):
        self.k = k
        self.frames = deque(maxlen=k)

    def reset(self, frame):
        p = preprocess_frame(frame)
        for _ in range(self.k):
            self.frames.append(p)
        return np.stack(self.frames, axis=0)

    def step(self, frame):
        self.frames.append(preprocess_frame(frame))
        return np.stack(self.frames, axis=0)

def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

class DQNNetwork(nn.Module):
    def __init__(self, in_channels, n_actions):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 84, 84)
            n_flatten = self.features(dummy).shape[1]

        self.head = nn.Sequential(
            nn.Linear(n_flatten, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        return self.head(self.features(x))


class DQNAgent:
    def __init__(
        self,
        n_actions,
        lr=1e-4,
        gamma=0.99,
        buffer_size=30000,
        batch_size=32,
        learning_starts=5000,
        eps_decay_steps=120000,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.device = pick_device()

        self.policy_net = DQNNetwork(4, n_actions).to(self.device)
        self.target_net = DQNNetwork(4, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

        self.buffer_size = buffer_size
        self.memory = []
        self.mem_pos = 0

        self.eps_start = 1.0
        self.eps_end = 0.05
        self.eps_decay_steps = eps_decay_steps

        self.steps_done = 0      # décisions prises en entraînement
        self.learn_steps = 0     # mises à jour du réseau
        self.episodes_completed = 0
        self.best_progress = 0
        self.target_update_freq = 1000  # en mises à jour du réseau
        self.last_mean_q = 0.0

    def epsilon(self):
        frac = min(1.0, self.steps_done / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def q_values(self, state):
        with torch.no_grad():
            t_state = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.policy_net(t_state)[0].cpu().numpy()


    def select_action(self, state, eval_mode=False, eval_eps=0.05):
        """eval_mode=True : politique quasi gloutonne (petit epsilon pour éviter les points fixes)."""
        if eval_mode:
            eps = eval_eps
        else:
            eps = self.epsilon()
            self.steps_done += 1

        if random.random() < eps:
            if eval_mode:
                return random.randrange(self.n_actions)
            return random.choices(range(self.n_actions), weights=EXPLORATION_WEIGHTS)[0]

        return int(self.q_values(state).argmax())

    def store(self, s, a, r, s_next, terminal):
        """`terminal` = vraie fin (mort/niveau fini), PAS une simple troncature."""
        state = np.rint(np.clip(s, 0.0, 1.0) * 255).astype(np.uint8)
        next_frame = np.rint(np.clip(s_next[-1], 0.0, 1.0) * 255).astype(np.uint8)
        item = (state, int(a), float(r), next_frame, bool(terminal))
        if len(self.memory) < self.buffer_size:
            self.memory.append(item)
        else:
            self.memory[self.mem_pos] = item
        self.mem_pos = (self.mem_pos + 1) % self.buffer_size

    def train_step(self):
        if len(self.memory) < max(self.learning_starts, self.batch_size):
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_frames, dones = zip(*batch)

        states_np = np.array(states)  # (B, 4, 84, 84) uint8
        # état suivant = on décale la pile d'une frame et on ajoute la nouvelle
        next_np = np.concatenate(
            [states_np[:, 1:], np.array(next_frames)[:, None]], axis=1
        )

        states_t = torch.from_numpy(states_np).to(self.device).float() / 255.0
        next_states_t = torch.from_numpy(next_np).to(self.device).float() / 255.0
        actions_t = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device)

        q_all = self.policy_net(states_t)
        q_sa = q_all.gather(1, actions_t).squeeze(1)

        # Double DQN : le réseau courant choisit l'action, le réseau cible l'évalue
        with torch.no_grad():
            best_actions = self.policy_net(next_states_t).argmax(dim=1, keepdim=True)
            max_next_q = self.target_net(next_states_t).gather(1, best_actions).squeeze(1)
            target_q = rewards_t + self.gamma * max_next_q * (1.0 - dones_t)

        loss = F.smooth_l1_loss(q_sa, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        self.last_mean_q = float(q_all.detach().max(dim=1)[0].mean().item())
        return float(loss.item())

    def save(self, path=DEFAULT_CHECKPOINT_PATH, include_memory=False):
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")

        checkpoint = {
            "version": CHECKPOINT_VERSION,
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps_done": self.steps_done,
            "learn_steps": self.learn_steps,
            "episodes_completed": self.episodes_completed,
            "best_progress": self.best_progress,
        }
        if include_memory:
            checkpoint["mem_pos"] = self.mem_pos
            checkpoint["memory"] = [
                (torch.from_numpy(s), a, r, torch.from_numpy(nf), d)
                for s, a, r, nf, d in self.memory
            ]
        try:
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(checkpoint_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def load(self, path=DEFAULT_CHECKPOINT_PATH, load_memory=False):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        if "policy_net" not in checkpoint:  # simple state_dict
            self.policy_net.load_state_dict(checkpoint)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            return

        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])

        if checkpoint.get("version", 1) < CHECKPOINT_VERSION:
            print("Attention : checkpoint ancien format -> poids chargés, compteurs/buffer ignorés.")
            return

        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.steps_done = checkpoint["steps_done"]
        self.learn_steps = checkpoint.get("learn_steps", 0)
        self.episodes_completed = checkpoint["episodes_completed"]
        self.best_progress = checkpoint.get("best_progress", 0)

        if load_memory and "memory" in checkpoint:
            self.memory = [
                (s.cpu().numpy(), a, r, nf.cpu().numpy(), d)
                for s, a, r, nf, d in checkpoint["memory"]
            ]
            self.mem_pos = checkpoint.get("mem_pos", 0) % self.buffer_size
