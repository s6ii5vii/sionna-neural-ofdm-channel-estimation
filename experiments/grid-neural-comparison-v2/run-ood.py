"""Train on the v2 channel once per seed and score shifted channels without retraining."""

from pathlib import Path
import sys

from channel_estimation.ood import main


if __name__ == "__main__":
    raise SystemExit(main([str(Path(__file__).with_name("config.yaml")), *sys.argv[1:]]))
