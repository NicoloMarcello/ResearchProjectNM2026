"""Save participant phase-locking values pooled across all button presses.

For each included participant, this script filters MEG epochs to the theta band,
extracts phase at every valid button-press time across all trials, and uses
scipy.stats.directional_stats to calculate one mean resultant length per sensor.
The output has one row per participant and one column per MEG sensor.
Larger values indicate more concentrated press phases across the participant's trials.
The values are descriptive and are not significance tests.
"""

import argparse
import os

import mne
import numpy as np
import pandas as pd
from scipy.stats import directional_stats

from meg_data import load_button_press_times, load_epochs, meg_sensor_names


# Use MEG_DATA_ROOT or --data-root to override this MEG export folder.
data_root = os.environ.get("MEG_DATA_ROOT") or r"\\rdp.arc.ucl.ac.uk\ritd-ag-project-rd01pz-dbush99\Katja Button Press Data"


# Keep the button-press timing file and output table alongside this script by default.
script_folder = os.path.dirname(os.path.abspath(__file__))
button_press_times_file = os.path.join(
    script_folder, "UPPT002_button_press_times.npz"
)
output_file = os.path.join(
    script_folder, "participant_phase_locking_all_presses_table.csv"
)

# Define the theta frequency band and analysis settings.
theta_freq_band = [2.0, 5.0]                 # theta band edges in Hz
excluded_subjects = ["11"]                   # participants excluded from analysis
channel_batch_size = 8                       # channels loaded for each MNE processing batch


# Calculate one pooled mean resultant length per sensor for one participant.
def participant_phase_locking_all_presses(
    id,
    UPPT002_times,
    n_trials,
    cue_onset_after_epoch_start_s,
    data_root,
):
    # Load this participant's epochs through the shared MEG data helper.
    epochs = load_epochs(data_root, id, preload=False, verbose="ERROR")
    MEG_sens = meg_sensor_names(epochs)
    if len(epochs) != n_trials:
        raise ValueError(
            "Participant " + id + " has " + str(len(epochs))
            + " MEG epochs but " + str(n_trials) + " timing rows"
        )

    # Convert every finite cue-relative button-press time to an epoch sample.
    press_times = UPPT002_times[:n_trials]
    cue_onset_epoch_s = epochs.times[0] + cue_onset_after_epoch_start_s
    event_times = press_times + cue_onset_epoch_s
    sample_indices = np.zeros(press_times.shape, dtype=int)
    valid_press = np.isfinite(event_times)
    sample_indices[valid_press] = np.rint(
        (event_times[valid_press] - epochs.times[0]) * epochs.info["sfreq"]
    ).astype(int)
    valid_press &= (
        (sample_indices >= 0) & (sample_indices < len(epochs.times))
    )
    n_valid_presses = int(valid_press.sum())

    # Preserve missing output values when this participant has no valid presses.
    participant_resultant_length = np.full(len(MEG_sens), np.nan)
    if n_valid_presses == 0:
        return participant_resultant_length, MEG_sens, n_valid_presses

    # Read the required MEG sensor data once.
    MEG_data = epochs.get_data(picks=MEG_sens)

    # Filter and transform a small channel batch at a time to limit working memory.
    for start in range(0, len(MEG_sens), channel_batch_size):
        channel_batch = MEG_sens[start:start + channel_batch_size]
        channel_indices = mne.pick_channels(
            epochs.ch_names, include=channel_batch, ordered=True
        )

        # Slice this channel batch from the participant data already in memory.
        channel_data = MEG_data[:, start:start + len(channel_batch), :]
        batch_info = mne.pick_info(epochs.info, channel_indices, copy=True)

        # Wrap the loaded data with matching sensor metadata for MNE processing.
        epochs_batch = mne.EpochsArray(
            channel_data,
            batch_info,
            events=epochs.events,
            tmin=epochs.tmin,
            baseline=None,
            verbose="ERROR",
        )

        # Filter to theta and form the complex analytic signal to extract phase.
        epochs_batch.filter(
            l_freq=theta_freq_band[0],
            h_freq=theta_freq_band[1],
            verbose="ERROR",
        ).apply_hilbert(envelope=False, verbose="ERROR")
        analytic = epochs_batch.get_data()

        # Collect phases from every valid press, regardless of trial completeness.
        phase_by_sensor = np.full(
            (len(channel_batch), n_valid_presses), np.nan
        )
        event_cursor = 0
        for trial in range(n_trials):
            trial_press = valid_press[trial]
            if not trial_press.any():
                continue

            samples = sample_indices[trial, trial_press]
            event_count = len(samples)
            phase_by_sensor[:, event_cursor:event_cursor + event_count] = (
                np.angle(analytic[trial][:, samples])
            )
            event_cursor += event_count

        # Compute one vector length from all finite press phases per sensor.
        for local_sensor, sensor_phases in enumerate(phase_by_sensor):
            valid_phase = sensor_phases[np.isfinite(sensor_phases)]
            if not len(valid_phase):
                continue

            phase_vectors = np.stack(
                (np.cos(valid_phase), np.sin(valid_phase)), axis=-1
            )
            directional_summary = directional_stats(
                phase_vectors, axis=0, normalize=False
            )
            participant_resultant_length[start + local_sensor] = (
                directional_summary.mean_resultant_length
            )

        # Release this batch's temporary arrays before processing the next channel set.
        del analytic
        del epochs_batch
        del channel_data
        del phase_by_sensor

    # Release the full participant array before returning sensor values.
    del MEG_data

    return participant_resultant_length, MEG_sens, n_valid_presses


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Save pooled theta phase-locking values across all valid button "
            "presses for each included participant and MEG sensor."
        )
    )
    parser.add_argument(
        "--data-root",
        default=data_root,
        help="MEG export directory (defaults to the configured UCL MEG folder).",
    )
    parser.add_argument(
        "--button-press-times-file",
        default=button_press_times_file,
        help="NPZ file containing cue-relative button-press times.",
    )
    parser.add_argument(
        "--output-file",
        default=output_file,
        help="Wide participant-by-sensor CSV output file.",
    )
    args = parser.parse_args()

    if not args.data_root:
        parser.error("Set MEG_DATA_ROOT or pass --data-root")
    if os.path.abspath(args.output_file) == os.path.abspath(
        args.button_press_times_file
    ):
        raise ValueError("The output file cannot overwrite the timing NPZ file")

    press_data = load_button_press_times(args.button_press_times_file)
    UPPT002_times = press_data["times"]
    subject_ID = press_data["subject_ids"]
    n_trials_by_subject = press_data["trial_counts"]
    cue_onset_after_epoch_start_s = (
        press_data["cue_onset_after_epoch_start_s"]
    )

    # Keep two-digit subject labels and omit subject 11, as in phase_real.ipynb.
    sub_ID = [id for id in subject_ID if id not in excluded_subjects]
    subject_index = {id: index for index, id in enumerate(subject_ID)}
    if not sub_ID:
        raise ValueError("No participants remain after applying excluded_subjects.")

    participant_means = []
    group_sensors = None
    for id in sub_ID:
        data_index = subject_index[id]
        n_trials = int(n_trials_by_subject[data_index])
        participant_mean, MEG_sens, n_valid_presses = (
            participant_phase_locking_all_presses(
                id,
                UPPT002_times[data_index],
                n_trials,
                cue_onset_after_epoch_start_s,
                args.data_root,
            )
        )

        # Keep sensor order fixed so every participant contributes to the same columns.
        if group_sensors is None:
            group_sensors = MEG_sens
        elif MEG_sens != group_sensors:
            raise ValueError("MEG sensor order differs for participant " + id)

        participant_means.append(participant_mean)
        print(
            "Participant", id,
            "- trials:", n_trials,
            "- valid button presses:", n_valid_presses,
        )

    # Rows are participants and columns are MEG sensors, matching the slope table layout.
    participant_phase_locking_all_presses_table = pd.DataFrame(
        participant_means, index=sub_ID, columns=group_sensors
    )
    participant_phase_locking_all_presses_table.to_csv(
        args.output_file, index=False
    )
    print(
        "Saved pooled participant phase-locking table to",
        args.output_file,
    )


if __name__ == "__main__":
    main()
