import argparse
from experiments import run_experiments


def main():
    p = argparse.ArgumentParser(description="AgroMind - RL para riego")
    p.add_argument("--mode", choices=["experiments"], default="experiments")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--seed-agent", type=int, default=0)
    args = p.parse_args()

    if args.mode == "experiments":
        run_experiments(episodes=args.episodes, seed_agent=args.seed_agent)


if __name__ == "__main__":
    main()