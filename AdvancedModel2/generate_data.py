"""Regenerate AdvancedModel trajectories with pendulum supervision."""

from pathlib import Path

from AdvancedModel.generate_data import main
from SimpleModel.generate_data import STATE_NAMES


if __name__ == "__main__":
    main(state_names=STATE_NAMES, output=Path("AdvancedModel2/runs/data.npz"))
