import random
from collections import deque
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Actions simplifiées sur le vecteur de 12 boutons (indices issus de sonic_controller.py)
ACTIONS_MAP = [
    [0] * 12,                          # 0 : Rien
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], # 1 : Droite (RIGHT=7)
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], # 2 : Saut (JUMP=1)
    [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], # 3 : Droite + Saut
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0], # 4 : Gauche (LEFT=6)
]


def preprocess_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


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
    def __init__(self, n_actions, lr=1e-4, gamma=0.99, buffer_size=50000, batch_size=32):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = DQNNetwork(4, n_actions).to(self.device)
        self.target_net = DQNNetwork(4, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = deque(maxlen=buffer_size)

        self.eps_start = 1.0
        self.eps_end = 0.05
        self.eps_decay = 100000
        self.steps_done = 0
        self.target_update_freq = 1000

    def epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * np.exp(
            -1.0 * self.steps_done / self.eps_decay
        )

    def select_action(self, state, eval_mode=False):
        eps = 0.0 if eval_mode else self.epsilon()
        if not eval_mode:
            self.steps_done += 1

        if random.random() < eps:
            return random.randrange(self.n_actions)

        with torch.no_grad():
            t_state = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.policy_net(t_state)
            return int(q_values.argmax(dim=1).item())

    def store(self, s, a, r, s_next, done):
        self.memory.append((s, a, r, s_next, done))

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)

        # Q(s, a) courant
        q_sa = self.policy_net(states).gather(1, actions).squeeze(1)

        # Cible Q-learning : r + gamma * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1)[0]
            target_q = rewards + self.gamma * max_next_q * (1.0 - dones)

        loss = nn.functional.smooth_l1_loss(q_sa, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def save(self, path="dqn_sonic2.pt"):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path="dqn_sonic2.pt"):
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))