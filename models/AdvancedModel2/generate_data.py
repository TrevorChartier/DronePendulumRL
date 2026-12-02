"""Regenerate AdvancedModel trajectories with pendulum supervision."""

from pathlib import Path

from models.AdvancedModel2.bounds import within_bounds
from models.AdvancedModel.generate_data import main
from models.SimpleModel.generate_data import STATE_NAMES


if __name__ == "__main__":
    main(state_names=STATE_NAMES, output=Path("models/AdvancedModel2/runs/data.npz"), check_state=within_bounds)
