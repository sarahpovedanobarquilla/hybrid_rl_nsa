import argparse

from src.trainer import train
from src.utils import load_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path al archivo YAML de configuración")
    parser.add_argument("--seed", type=int, default=None, help="Semilla opcional para sobrescribir la del config")
    args = parser.parse_args()

    config = load_yaml(args.config)
    if args.seed is not None:
        config["seed"] = args.seed

    train(config)


if __name__ == "__main__":
    main()