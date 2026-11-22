class BasicSonicAI:
    """
    Première IA heuristique pour Sonic 2.

    Elle avance continuellement, saute périodiquement
    et tente de sauter lorsqu'elle semble bloquée.
    """

    RIGHT = 7
    JUMP = 1

    def __init__(self):
        self.reset(None)

    def reset(self, env):
        """Réinitialise les variables internes de l'IA."""

        self.frame_count = 0
        self.stuck_frames = 0
        self.jump_remaining = 0

        self.previous_x = None

        if env is not None:
            self.previous_x = env.data.lookup_value("x")

    def get_action(self, env):
        """Détermine la prochaine action de Sonic."""

        action = [0] * 12

        # 1. Avancer vers la droite
        action[self.RIGHT] = 1

        # 2. Récupérer la position actuelle
        x = env.data.lookup_value("x")

        # 3. Détecter si Sonic est bloqué
        if x == self.previous_x:
            self.stuck_frames += 1
        else:
            self.stuck_frames = 0

        self.previous_x = x

        # 4. Compter les frames
        self.frame_count += 1

        # 5. Saut périodique
        if self.frame_count % 100 < 10:
            action[self.JUMP] = 1

        # 6. Saut supplémentaire si Sonic est bloqué
        if self.stuck_frames >= 40:
            self.jump_remaining = 20
            self.stuck_frames = 0

        # 7. Continuer le saut si nécessaire
        if self.jump_remaining > 0:
            action[self.JUMP] = 1
            self.jump_remaining -= 1

        return action
