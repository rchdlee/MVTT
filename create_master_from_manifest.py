import glob
import json
import os
from datetime import datetime
import numpy as np
import pandas as pd


def parse_time_str(time_str):
    """Converts 'hh:mm:ss' or 'hh:mm:ss.ms' string to a datetime object."""
    time_str = str(time_str).strip()
    if "." in time_str:
        time_str = time_str.split(".")[0]
    return datetime.strptime(time_str, "%H:%M:%S")


def calculate_elapsed_seconds(event_time_str, t0_time_str):
    """Calculates relative elapsed time in seconds from t0."""
    t_event = parse_time_str(event_time_str)
    t_zero = parse_time_str(t0_time_str)

    delta = (t_event - t_zero).total_seconds()

    # Handle overnight clock rollover across midnight
    if delta < -43200:
        delta += 86400

    return delta


def compute_volume_conversion_factor(squares_csv_path):
    """Calculates conversion factor (uL per pixel^2) using calibration squares."""
    squares_df = pd.read_csv(squares_csv_path)
    squares_df.columns = [c.strip() for c in squares_df.columns]

    if "Area" not in squares_df.columns:
        raise KeyError(f"'Area' column missing in {squares_csv_path}")

    mean_square_px_area = squares_df["Area"].mean()
    cm2_per_px2 = 10.0 / mean_square_px_area
    px2_to_ul_factor = cm2_per_px2 * 25.0

    return px2_to_ul_factor


def process_manifest_and_generate_master(
    root_experiment_dir, max_hours=2.0
):
    """Reads experiment_manifest.csv and extracts aggregated void metrics per mouse per run."""
    manifest_path = os.path.join(root_experiment_dir, "experiment_manifest.csv")

    if not os.path.exists(manifest_path):
        print(f"Error: Manifest file not found at {manifest_path}")
        return

    manifest_df = pd.read_csv(manifest_path)
    manifest_df.columns = [c.strip() for c in manifest_df.columns]

    master_rows = []
    max_seconds = max_hours * 3600.0

    print(f"Loaded manifest with {len(manifest_df)} runs.\n")

    for idx, row in manifest_df.iterrows():
        # Skip blank or completely empty rows in the manifest
        if (
            pd.isna(row["Run_Folder_Path"])
            or str(row["Run_Folder_Path"]).strip() == ""
        ):
            continue

        run_path = str(row["Run_Folder_Path"]).strip()
        cohort = str(row["Cohort"]).strip()
        timepoint = str(row["Timepoint"]).strip()

        # Parse Order safely (default to 0 if NaN or missing)
        if pd.isna(row["Order"]) or str(row["Order"]).strip().lower() in [
            "nan",
            "none",
            "",
        ]:
            order = 0
        else:
            order = int(float(row["Order"]))

        # Parse comma-separated included mice
        included_mice_str = str(row["Included_Mice"])
        if pd.isna(row["Included_Mice"]) or included_mice_str.lower() in [
            "nan",
            "none",
            "",
        ]:
            included_mice = []
        else:
            included_mice = [
                m.strip() for m in included_mice_str.split(",") if m.strip()
            ]

        print(
            f"Processing [{cohort} | {timepoint} (Order {order})]: {os.path.basename(run_path)}"
        )

        if not os.path.exists(run_path):
            print(f"  Warning: Run folder does not exist: {run_path}. Skipping.")
            continue

        # 1. Calibration Squares
        squares_files = glob.glob(os.path.join(run_path, "*_squares.csv"))
        if not squares_files:
            print(f"  Warning: *_squares.csv missing in {run_path}. Skipping.")
            continue
        px2_to_ul = compute_volume_conversion_factor(squares_files[0])

        # 2. Metadata (t0 time)
        json_files = glob.glob(os.path.join(run_path, "*_metadata.json"))
        if not json_files:
            print(
                f"  Warning: *_metadata.json missing in {run_path}. Skipping."
            )
            continue
        with open(json_files[0], "r") as f:
            meta_data = json.load(f)

        if "first_mouse_enter_time" not in meta_data:
            print(
                f"  Warning: 'first_mouse_enter_time' missing in {json_files[0]}. Skipping."
            )
            continue
        t0_str = meta_data["first_mouse_enter_time"]

        # 3. Event Data CSV
        event_csv_files = glob.glob(os.path.join(run_path, "*_eventdata.csv"))
        if not event_csv_files:
            print(
                f"  Warning: *_eventdata.csv missing in {run_path}. Skipping."
            )
            continue

        event_data_df = pd.read_csv(event_csv_files[0])
        event_data_df.columns = [c.strip() for c in event_data_df.columns]

        data_dir = os.path.join(run_path, "data")

        # 4. Process each included mouse
        for mouse_id in included_mice:
            mouse_events = event_data_df[
                event_data_df["Mouse"] == mouse_id
            ].copy()

            if mouse_events.empty:
                print(
                    f"  Notice: Zero events recorded for mouse {mouse_id} in {os.path.basename(run_path)}"
                )
                # Assign NaN for spot volume metrics when 0 events occur
                master_rows.append(
                    {
                        "Cohort": cohort,
                        "Mouse_ID": mouse_id,
                        "Timepoint": timepoint,
                        "Timepoint_Order": order,
                        "Total_Void_Volume_uL": 0.0,
                        "Void_Count": 0,
                        "Mean_Spot_Volume_uL": np.nan,
                        "Median_Spot_Volume_uL": np.nan,
                        "First_Void_Latency_s": np.nan,
                    }
                )
                continue

            mouse_events = mouse_events.sort_values(
                by="Event Number"
            ).reset_index(drop=True)

            mouse_folder = os.path.join(data_dir, mouse_id)
            meas_csv_path = os.path.join(
                mouse_folder, f"{mouse_id}_measurements.csv"
            )

            if not os.path.exists(meas_csv_path):
                print(
                    f"  Warning: Measurements file missing for {mouse_id}: {meas_csv_path}"
                )
                continue

            meas_df = pd.read_csv(meas_csv_path)
            meas_df.columns = [c.strip() for c in meas_df.columns]

            # Merge Area and compute uL volume
            mouse_events["Area_px"] = meas_df["Area"].values[
                : len(mouse_events)
            ]
            mouse_events["Volume_uL"] = mouse_events["Area_px"] * px2_to_ul

            # Time relative to t0
            mouse_events["Elapsed_Seconds"] = mouse_events[
                "Actual Event Time (s)"
            ].apply(lambda x: calculate_elapsed_seconds(x, t0_str))

            # Filter within 2-hour window
            valid_events = mouse_events[
                (mouse_events["Elapsed_Seconds"] >= 0)
                & (mouse_events["Elapsed_Seconds"] <= max_seconds)
            ].copy()

            if valid_events.empty:
                total_vol = 0.0
                void_count = 0
                mean_vol = np.nan
                median_vol = np.nan
                latency = np.nan
            else:
                total_vol = valid_events["Volume_uL"].sum()
                void_count = len(valid_events)
                mean_vol = valid_events["Volume_uL"].mean()
                median_vol = valid_events["Volume_uL"].median()
                latency = valid_events["Elapsed_Seconds"].min()

            master_rows.append(
                {
                    "Cohort": cohort,
                    "Mouse_ID": mouse_id,
                    "Timepoint": timepoint,
                    "Timepoint_Order": order,
                    "Total_Void_Volume_uL": round(total_vol, 2),
                    "Void_Count": void_count,
                    "Mean_Spot_Volume_uL": (
                        round(mean_vol, 2) if not np.isnan(mean_vol) else np.nan
                    ),
                    "Median_Spot_Volume_uL": (
                        round(median_vol, 2)
                        if not np.isnan(median_vol)
                        else np.nan
                    ),
                    "First_Void_Latency_s": (
                        round(latency, 1) if not np.isnan(latency) else np.nan
                    ),
                }
            )

    # 5. Build Master Dataframe & Export CSV
    master_df = pd.DataFrame(master_rows)

    if not master_df.empty:
        # Sort logically by Cohort, Mouse, and Timepoint Order
        master_df = master_df.sort_values(
            by=["Cohort", "Mouse_ID", "Timepoint_Order"]
        ).reset_index(drop=True)

        output_csv_path = os.path.join(
            root_experiment_dir, "master_void_metrics.csv"
        )
        master_df.to_csv(output_csv_path, index=False)
        print(f"\nSuccessfully saved master metrics to: {output_csv_path}")
        print(master_df.head(10))
    else:
        print("\nNo valid data parsed from manifest.")


# --- Execution ---
if __name__ == "__main__":
    # root_dir = r"D:\PAGVGAT_RL\C_TeTxLC"
    root_dir = r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\PAG VGAT Folder_mvt\B_hM4d(Gi)\Cohort BM2"
    process_manifest_and_generate_master(root_dir, max_hours=2.0)