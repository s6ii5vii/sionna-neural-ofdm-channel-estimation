"""Train once per seed and regime, then score the v3 mismatch conditions."""

from pathlib import Path
import sys

from channel_estimation.mismatch import main


if __name__ == "__main__":
    raise SystemExit(main([str(Path(__file__).with_name("config.yaml")), *sys.argv[1:]]))
