from reward import SonicReward

reward = SonicReward()


def test(description, **kwargs):
    # arguments NOMMÉS : plus de confusion entre score / level_finished / dead
    result = reward.calculate(**kwargs)
    print(f"{description:<40} : {result:+.2f}")


print("=== Progression ===")
reward.reset(x=100, rings=0, lives=3)
test("Avancer de 100 px", x=200, rings=0, lives=3)
test("Reculer de 20 px", x=180, rings=0, lives=3)
test("Immobile", x=180, rings=0, lives=3)

print("\n=== Anneaux (symétriques : plus de farm) ===")
reward.reset(x=100, rings=5, lives=3)
test("Perdre 5 anneaux (touché)", x=100, rings=0, lives=3, hit_received=True)
test("Récupérer 5 anneaux", x=100, rings=5, lives=3)

print("\n=== Vie perdue (pas de double pénalité d'anneaux) ===")
reward.reset(x=100, rings=3, lives=3)
test("Mort : reset anneaux + vie perdue", x=100, rings=0, lives=2)

print("\n=== Fin de niveau / game over ===")
reward.reset(x=100, rings=0, lives=3)
test("Terminer le niveau", x=100, rings=0, lives=3, level_finished=True)
reward.reset(x=100, rings=0, lives=1)
test("Game over", x=100, rings=0, lives=0, dead=True)

print("\nStatistiques finales :")
for key, value in reward.get_stats().items():
    print(f"{key:<20}: {value}")