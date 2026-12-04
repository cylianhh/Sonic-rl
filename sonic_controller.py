import os
import sys

import numpy as np
import pygame
import stable_retro as retro

from agent_dqn import (
    ACTION_NAMES,
    ACTIONS_MAP,
    DEFAULT_CHECKPOINT_PATH,
    FRAME_SKIP,
    DQNAgent,
    FrameStack,
)

# Usage : python sonic_controller.py [chemin_checkpoint.pt]
CHECKPOINT = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CHECKPOINT_PATH

# En mode IA, on relance la partie si Sonic ne progresse plus pendant ce nombre de frames
AUTO_RESET_STAGNATION_FRAMES = 420

pygame.init()

# Dimensions de la fenêtre (image originale : 320 x 224)
SCALE = 3
WIDTH = 320 * SCALE
GAME_HEIGHT = 224 * SCALE
INFO_HEIGHT = 64
HEIGHT = GAME_HEIGHT + INFO_HEIGHT

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Sonic 2 - Contrôle manuel / IA")

clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 20)

env = retro.make(game="SonicTheHedgehog2-Genesis-v0", render_mode=None)
observation, info = env.reset()

mode = "MANUEL"
running = True

# Indices des boutons dans Stable-Retro
LEFT, RIGHT, UP, DOWN, JUMP, START = 6, 7, 4, 5, 1, 3

# Agent DQN (poids seulement : pas besoin du replay buffer pour jouer)
stacker = FrameStack(k=4)
state = stacker.reset(observation)
agent = DQNAgent(n_actions=len(ACTIONS_MAP))
if os.path.exists(CHECKPOINT):
    agent.load(CHECKPOINT, load_memory=False)
    print(f"Checkpoint chargé : {CHECKPOINT} ({agent.episodes_completed} épisodes)")
else:
    print(f"Aucun checkpoint trouvé ({CHECKPOINT}) : agent non entraîné.")

# État du mode IA
ai_counter = 0          # frames écoulées depuis le début du bloc de FRAME_SKIP
ai_action_idx = 0
last_q = np.zeros(len(ACTIONS_MAP))
prev_obs = observation
best_x = env.data.lookup_value("x")
stuck_frames = 0


def get_manual_action():
    keys = pygame.key.get_pressed()
    action = [0] * 12
    if keys[pygame.K_LEFT] or keys[pygame.K_q]:
        action[LEFT] = 1
    if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        action[RIGHT] = 1
    if keys[pygame.K_UP] or keys[pygame.K_z]:
        action[UP] = 1
    if keys[pygame.K_DOWN] or keys[pygame.K_s]:
        action[DOWN] = 1
    if keys[pygame.K_SPACE]:
        action[JUMP] = 1
    if keys[pygame.K_RETURN]:
        action[START] = 1
    return action


def render_game(observation, x):
    image = pygame.surfarray.make_surface(np.transpose(observation, (1, 0, 2)))
    image = pygame.transform.scale(image, (WIDTH, GAME_HEIGHT))

    screen.fill((0, 0, 0))
    screen.blit(image, (0, INFO_HEIGHT))

    line1 = f"Mode : {mode} | x={x} | TAB : changer de mode | ESC : quitter"
    screen.blit(font.render(line1, True, (255, 255, 255)), (10, 5))
    if mode == "IA":
        q_txt = " ".join(f"{n}:{q:.1f}" for n, q in zip(ACTION_NAMES, last_q))
        line2 = f"Action : {ACTION_NAMES[ai_action_idx]} | Q = {q_txt}"
        screen.blit(font.render(line2, True, (255, 220, 0)), (10, 34))
    pygame.display.flip()


try:
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_TAB:
                    if mode == "MANUEL":
                        mode = "IA"
                        state = stacker.reset(observation)
                        ai_counter = 0
                        prev_obs = observation
                        best_x = env.data.lookup_value("x")
                        stuck_frames = 0
                    else:
                        mode = "MANUEL"

        if not running:
            break

        if mode == "MANUEL":
            action = get_manual_action()
        else:
            # Une décision toutes les FRAME_SKIP frames, comme à l'entraînement
            if ai_counter % FRAME_SKIP == 0:
                ai_action_idx = agent.select_action(state, eval_mode=True)
                last_q = agent.q_values(state)
            action = ACTIONS_MAP[ai_action_idx]
            ai_counter += 1

        observation, reward, terminated, truncated, info = env.step(action)

        if mode == "IA" and ai_counter % FRAME_SKIP == 0:
            state = stacker.step(np.maximum(prev_obs, observation))
        prev_obs = observation

        x = env.data.lookup_value("x")
        stagnation_reset = False
        if mode == "IA":
            if x > best_x:
                best_x = x
                stuck_frames = 0
            else:
                stuck_frames += 1
            if stuck_frames >= AUTO_RESET_STAGNATION_FRAMES:
                print(f"Stagnation détectée à x={x} (record {best_x}) -> nouvelle partie.")
                stagnation_reset = True

        if terminated or truncated or stagnation_reset:
            observation, info = env.reset()
            state = stacker.reset(observation)
            prev_obs = observation
            ai_counter = 0
            best_x = env.data.lookup_value("x")
            stuck_frames = 0
            x = best_x

        render_game(observation, x)
        clock.tick(60)

finally:
    env.close()
    pygame.quit()