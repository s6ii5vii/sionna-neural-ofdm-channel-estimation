"""Train the v4 hybrid estimator and score the v3 mismatch grid."""

from pathlib import Path
import sys

from channel_estimation.hybrid import main


if __name__ == "__main__":
    raise SystemExit(main([str(Path(__file__).with_name("config.yaml")), *sys.argv[1:]]))
