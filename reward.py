class SonicReward:
    """Récompense brute (non normalisée). La mise à l'échelle est faite dans train_dqn.py."""

    PROGRESS_REWARD = 0.1      # par pixel gagné vers la droite
    BACKWARD_PENALTY = 0.05    # par pixel perdu
    IDLE_PENALTY = 0.02        # par pas immobile
    SCORE_FACTOR = 0.02        # par point de score
    SCORE_CAP = 10.0           # plafond par pas
    RING_REWARD = 2.0          # symétrique avec RING_LOSS : plus de "farm" d'anneaux
    RING_LOSS = 5.0
    HIT_PENALTY = 15.0
    LIFE_PENALTY = 50.0
    LEVEL_BONUS = 500.0
    GAME_OVER_PENALTY = 400.0

    def __init__(self):
        self.reset(0, 0, 0, score=0)

    def reset(self, x, rings, lives, score=0):
        """Initialise les valeurs pour un nouvel épisode."""
        self.initial_x = x
        self.previous_x = x
        self.previous_rings = rings
        self.previous_lives = lives
        self.previous_score = score

        # Statistiques
        self.steps = 0
        self.total_reward = 0.0

        self.rings_collected = 0
        self.rings_lost = 0
        self.hits_received = 0
        self.lives_lost = 0
        self.score_gained = 0

        self.max_x = x

        self.level_finished = False
        self.dead = False

    def calculate(self, x, rings, lives,
                  score=0,
                  hit_received=False,
                  level_finished=False,
                  dead=False):

        reward = 0.0

        # 1. Progression horizontale
        delta_x = x - self.previous_x
        if delta_x > 0:
            reward += self.PROGRESS_REWARD * delta_x
        elif delta_x < 0:
            reward += self.BACKWARD_PENALTY * delta_x
        else:
            reward -= self.IDLE_PENALTY

        # 2. Score / ennemis vaincus
        delta_score = score - self.previous_score
        if delta_score > 0:
            reward += min(self.SCORE_FACTOR * delta_score, self.SCORE_CAP)
            self.score_gained += delta_score

        # 3. Vies perdues (calculé avant les anneaux : un reset d'anneaux après
        #    une mort n'est pas une "perte d'anneaux" à pénaliser deux fois)
        delta_lives = self.previous_lives - lives

        # 4. Anneaux collectés ou perdus
        delta_rings = rings - self.previous_rings
        if delta_rings > 0:
            reward += self.RING_REWARD * delta_rings
            self.rings_collected += delta_rings
        elif delta_rings < 0 and delta_lives <= 0:
            lost = -delta_rings
            reward -= self.RING_LOSS * lost
            self.rings_lost += lost

        # 5. Coup reçu (touché avec des anneaux, sans mourir)
        if hit_received:
            reward -= self.HIT_PENALTY
            self.hits_received += 1

        # 6. Vie perdue
        if delta_lives > 0:
            reward -= self.LIFE_PENALTY * delta_lives
            self.lives_lost += delta_lives

        # 7. Fin du niveau
        if level_finished and not self.level_finished:
            reward += self.LEVEL_BONUS
            self.level_finished = True

        # 8. Game over
        if dead and not self.dead:
            reward -= self.GAME_OVER_PENALTY
            self.dead = True

        # Mise à jour des statistiques
        self.steps += 1
        self.total_reward += reward
        self.max_x = max(self.max_x, x)

        self.previous_x = x
        self.previous_rings = rings
        self.previous_lives = lives
        self.previous_score = score

        return reward

    def get_stats(self):
        """Retourne les statistiques de l'épisode (steps = décisions de l'agent)."""
        return {
            "progression": self.previous_x - self.initial_x,
            "progression_max": self.max_x - self.initial_x,
            "anneaux_collectes": self.rings_collected,
            "anneaux_perdus": self.rings_lost,
            "coups_recus": self.hits_received,
            "vies_perdues": self.lives_lost,
            "score_gagne": self.score_gained,
            "steps": self.steps,
            "reward_total": round(self.total_reward, 2),
            "niveau_termine": self.level_finished,
            "game_over": self.dead,
        }