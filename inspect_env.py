import stable_retro as retro


def main():
    env = retro.make(game="SonicTheHedgehog2-Genesis-v0", render_mode=None)
    try:
        env.reset()
        variables = sorted(env.data.list_variables())
        print("Nombre de variables :", len(variables))
        for name in variables:
            print(f"  {name:<25} = {env.data.lookup_value(name)}")
    finally:
        env.close()


if __name__ == "__main__":
    main()