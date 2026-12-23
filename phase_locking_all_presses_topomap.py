#!/usr/bin/env python3
"""Create descriptive topomaps from pooled all-presses phase-locking values."""

import argparse
import os
from pathlib import Path

import pandas as pd

from meg_data import load_sensor_info
from sensor_topomaps import plot_sensor_test_topomaps


script_folder = Path(__file__).resolve().parent
participant_phase_locking_table_file = (
    script_folder / "participant_phase_locking_all_presses_table.csv"
)
default_data_root = (
    Path(os.environ["MEG_DATA_ROOT"])
    if os.environ.get("MEG_DATA_ROOT")
    else Path(
        r"//rdp.arc.ucl.ac.uk/ritd-ag-project-rd01pz-dbush99/"
        r"Katja Button Press Data/s05"
    )
)
reference_subject_id = "05"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot the mean participant phase-locking value from all button "
            "presses at each MEG sensor without running a statistical test."
        )
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=participant_phase_locking_table_file,
        help="Participant-by-sensor pooled phase-locking CSV file.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=default_data_root,
        help="MEG folder used to load sensor locations.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_folder,
        help="Directory for the magnetometer and gradiometer topomaps.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Average participant rows for each sensor, skipping any missing values.
    participant_phase_locking_table = pd.read_csv(args.input_file)
    sensor_means = participant_phase_locking_table.mean(axis=0, numeric_only=True)
    if sensor_means.empty:
        raise ValueError("No numeric sensor columns were found in the input table")

    results = pd.DataFrame({
        "sensor": sensor_means.index,
        "mean_phase_locking": sensor_means.to_numpy(dtype=float),
    })
    sensor_info = load_sensor_info(
        args.data_root,
        results["sensor"].tolist(),
        reference_subject_id=reference_subject_id,
    )

    plot_sensor_test_topomaps(
        results,
        sensor_info,
        args.output_dir / "participant_phase_locking_all_presses_topomap.png",
        mean_column="mean_phase_locking",
        colorbar_label="Mean resultant length",
        title_prefix="Mean pooled phase-locking across presses",
        p_value_column=None,
        vlim=(0.3, 0.7),
    )
    print("Participants averaged:", len(participant_phase_locking_table))
    print("Sensors plotted:", len(results))


if __name__ == "__main__":
    main()
