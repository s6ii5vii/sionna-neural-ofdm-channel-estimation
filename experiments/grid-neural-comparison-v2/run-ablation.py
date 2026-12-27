"""Compare the CNN and the learned LMMSE across training-set and model sizes."""

from pathlib import Path
import sys

from channel_estimation.ablation import main


if __name__ == "__main__":
    raise SystemExit(main([str(Path(__file__).with_name("config.yaml")), *sys.argv[1:]]))
