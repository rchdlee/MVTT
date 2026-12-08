import glob
import json
import os
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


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

    # Handle overnight rollover across midnight
    if delta < -43200:
        delta += 86400

    return delta


def compute_volume_conversion_factor(squares_csv_path):
    """Calculates the conversion factor (uL per pixel^2) using calibration squares.

    Calibration square = 10 cm^2
    Volume (uL) = Area (cm^2) * 25
    """
    squares_df = pd.read_csv(squares_csv_path)
    squares_df.columns = [c.strip() for c in squares_df.columns]

    if "Area" not in squares_df.columns:
        raise KeyError(f"'Area' column missing in {squares_csv_path}")

    # 1. Average pixel area across calibration squares
    mean_square_px_area = squares_df["Area"].mean()

    # 2. Ratio: cm^2 per pixel^2
    cm2_per_px2 = 10.0 / mean_square_px_area

    # 3. Final scaling factor: uL per pixel^2
    # Void Volume (uL) = (Pixel_Area * cm2_per_px2) * 25
    px2_to_ul_factor = cm2_per_px2 * 25.0

    print(f"  [Calibration] Mean square area: {mean_square_px_area:.2f} px²")
    print(
        f"  [Calibration] Conversion factor: {px2_to_ul_factor:.6f} µL/px²"
    )

    return px2_to_ul_factor

def plot_mouse_void_dynamics_ul(
    mouse_id,
    event_df,
    output_base_path,
    max_hours=2.0,
    max_cum_vol=1250.0,  # Fixed Y-max for top cumulative plot (uL)
    max_spot_vol=300.0,  # Fixed Y-max for bottom raster plot (uL)
):
    """Generates stacked Cumulative Volume Step Plot + Raster Plot in microliters (uL)

    with fixed Y-axis limits and horizontal plateau extension to the end of the run.
    """
    times_min = event_df["Elapsed_Seconds"] / 60.0
    volumes_ul = event_df["Volume_uL"]

    # Calculate cumulative void volume (uL)
    cumulative_volume = np.cumsum(volumes_ul)

    # Total duration bound in minutes
    max_minutes = max_hours * 60.0

    # Prepend t=0 baseline AND append t=max_minutes final plateau point
    step_times = np.concatenate([[0.0], times_min.values, [max_minutes]])
    step_cum_vol = np.concatenate(
        [[0.0], cumulative_volume.values, [cumulative_volume.iloc[-1]]]
    )

    # Set up stacked 2-panel figure sharing x-axis
    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(8, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
        dpi=300,
    )
    fig.patch.set_facecolor("white")

    # --- Top Panel: Cumulative Volume Step Plot ---
    ax_top.step(
        step_times,
        step_cum_vol,
        where="post",
        color="#1f77b4",
        linewidth=1.5,
        label="Cumulative Volume",
    )

    # # Only place scatter markers on actual event points (excluding padded start/end bounds)
    # ax_top.scatter(
    #     times_min,
    #     cumulative_volume,
    #     color="#1f77b4",
    #     s=20,
    #     zorder=3,
    #     alpha=0.8,
    # )

    ax_top.set_ylabel("Cumulative Volume (µL)", fontsize=11)
    ax_top.set_title(
        f"Voiding Dynamics — Mouse {mouse_id}",
        fontsize=13,
        pad=10,
    )
    ax_top.grid(True, linestyle="--", alpha=0.4)

    # Fixed Y limits for Top Plot (0 to 1250 uL)
    ax_top.set_ylim(0, max_cum_vol)

    # --- Bottom Panel: Event Raster / Stem Plot ---
    for t_min, vol in zip(times_min, volumes_ul):
        ax_bottom.vlines(
            x=t_min,
            ymin=0,
            ymax=vol,
            colors="#d62728",
            linewidth=1.0,
            alpha=0.85,
        )

    ax_bottom.set_ylabel("Spot Volume (µL)", fontsize=10, )
    ax_bottom.set_xlabel(
        "Time Since Entrance (min)", fontsize=11
    )
    ax_bottom.grid(True, linestyle="--", alpha=0.4)

    # Fixed Y limits for Bottom Plot (0 to 400 uL)
    ax_bottom.set_ylim(0, max_spot_vol)

    # Lock X-axis to 0 -> 120 minutes
    ax_top.set_xlim(0, max_minutes)

    plt.tight_layout()

    # Export PNG and SVG formats
    png_path = f"{output_base_path}_temporal.png"
    svg_path = f"{output_base_path}_temporal.svg"

    plt.savefig(png_path, bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.savefig(svg_path, bbox_inches="tight", pad_inches=0.05)
    plt.close()


def plot_mouse_void_volume_violin(
    mouse_id, event_df, output_base_path, max_spot_vol=400.0
):
    """Generates a violin plot with overlaid data points for void spot volume distributions (uL)."""
    volumes_ul = event_df["Volume_uL"]

    fig, ax = plt.subplots(figsize=(3.5, 5.5), dpi=300)
    fig.patch.set_facecolor("white")

    # 1. Violin Plot (Density Distribution)
    # cut=0 prevents kernel density estimation from smoothing below 0 uL
    sns.violinplot(
        y=volumes_ul,
        ax=ax,
        color="#87CEEB",  # Sky blue fill
        inner=None,  # Hide interior boxplot to keep overlaid points clear
        cut=0,
        linewidth=1.2,
    )

    # 2. Overlaid Jitter Points (Individual Void Events)
    # Adds subtle horizontal jitter so overlapping volume values are distinct
    np.random.seed(42)  # Consistent jitter placement across re-runs
    jitter = np.random.normal(0, 0.04, size=len(volumes_ul))

    ax.scatter(
        jitter,
        volumes_ul,
        color="#1f77b4",
        edgecolor="black",
        linewidth=0.5,
        s=35,
        alpha=0.8,
        zorder=3,
        label="Single Void Event",
    )

    # 3. Median & Interquartile Range Indicators
    median_val = np.median(volumes_ul)
    q25, q75 = np.percentile(volumes_ul, [25, 75])

    ax.hlines(
        y=median_val,
        xmin=-0.15,
        xmax=0.15,
        colors="#d62728",
        linewidth=2.0,
        zorder=4,
        label=f"Median ({median_val:.1f} µL)",
    )

    # Axis Formatting
    ax.set_title(
        f"Void Volumes\nMouse {mouse_id}",
        fontsize=12,
        pad=10,
    )
    ax.set_ylabel("Void Volume (µL)", fontsize=11)
    ax.set_xticks([])  # Single mouse, no x-ticks needed
    ax.set_ylim(0, max_spot_vol)
    ax.grid(True, linestyle="--", alpha=0.4, axis="y")

    # Summary Stats annotation in figure
    total_voids = len(volumes_ul)
    mean_val = np.mean(volumes_ul)
    # ax.text(
    #     0.95,
    #     0.95,
    #     f"n = {total_voids}\nMean = {mean_val:.1f} µL\nMed = {median_val:.1f} µL",
    #     transform=ax.transAxes,
    #     verticalalignment="top",
    #     horizontalalignment="right",
    #     fontsize=8.5,
    #     bbox=dict(
    #         boxstyle="round,pad=0.3",
    #         facecolor="white",
    #         edgecolor="#cccccc",
    #         alpha=0.9,
    #     ),
    # )

    plt.tight_layout()

    # Save PNG and SVG formats
    png_path = f"{output_base_path}_violin.png"
    svg_path = f"{output_base_path}_violin.svg"

    plt.savefig(png_path, bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.savefig(svg_path, bbox_inches="tight", pad_inches=0.05)
    plt.close()


def process_single_run_folder(run_folder_path, max_hours=2.0):
    """Parses root metadata, eventdata, calibration squares, and measurements

    to plot volume dynamics in microliters (uL).
    """
    print(f"\n--- Processing Run: {os.path.basename(run_folder_path)} ---")

    # 1. Parse Calibration Squares CSV
    squares_files = glob.glob(os.path.join(run_folder_path, "*_squares.csv"))
    if not squares_files:
        print(f"Error: No '*_squares.csv' file found in {run_folder_path}")
        return

    try:
        px2_to_ul = compute_volume_conversion_factor(squares_files[0])
    except Exception as e:
        print(f"Error processing calibration squares: {e}")
        return

    # 2. Parse _metadata.json
    json_files = glob.glob(os.path.join(run_folder_path, "*_metadata.json"))
    if not json_files:
        print(f"Error: No '*_metadata.json' file found in {run_folder_path}")
        return

    with open(json_files[0], "r") as f:
        meta_data = json.load(f)

    if "first_mouse_enter_time" not in meta_data:
        print(
            f"Error: 'first_mouse_enter_time' key missing in {json_files[0]}"
        )
        return

    t0_str = meta_data["first_mouse_enter_time"]

    # 3. Parse _eventdata.csv
    event_csv_files = glob.glob(
        os.path.join(run_folder_path, "*_eventdata.csv")
    )
    if not event_csv_files:
        print(f"Error: No '*_eventdata.csv' file found in {run_folder_path}")
        return

    event_data_df = pd.read_csv(event_csv_files[0])
    event_data_df.columns = [c.strip() for c in event_data_df.columns]

    # Setup figures output folder
    output_dir = os.path.join(run_folder_path, "figures")
    os.makedirs(output_dir, exist_ok=True)

    data_dir = os.path.join(run_folder_path, "data")
    if not os.path.exists(data_dir):
        print(f"Error: 'data' folder missing in {run_folder_path}")
        return

    # 4. Process each mouse present in eventdata
    unique_mice = event_data_df["Mouse"].dropna().unique()

    for mouse_id in unique_mice:
        mouse_id_str = str(mouse_id).strip()
        mouse_events = event_data_df[
            event_data_df["Mouse"] == mouse_id
        ].copy()

        # Sort by Event Number
        mouse_events = mouse_events.sort_values(by="Event Number").reset_index(
            drop=True
        )

        # Locate C1_measurements.csv inside data/C1/
        mouse_folder = os.path.join(data_dir, mouse_id_str)
        meas_csv_path = os.path.join(
            mouse_folder, f"{mouse_id_str}_measurements.csv"
        )

        if not os.path.exists(meas_csv_path):
            print(f"Warning: Measurements file missing: {meas_csv_path}")
            continue

        meas_df = pd.read_csv(meas_csv_path)
        meas_df.columns = [c.strip() for c in meas_df.columns]

        if "Area" not in meas_df.columns:
            print(f"Error: 'Area' column missing in {meas_csv_path}")
            continue

        # Convert Pixel Area to Void Volume (uL)
        mouse_events["Area_px"] = meas_df["Area"].values[: len(mouse_events)]
        mouse_events["Volume_uL"] = mouse_events["Area_px"] * px2_to_ul

        # Calculate elapsed seconds from t0
        mouse_events["Elapsed_Seconds"] = mouse_events[
            "Actual Event Time (s)"
        ].apply(lambda x: calculate_elapsed_seconds(x, t0_str))

        # Filter events within 2-hour window
        max_seconds = max_hours * 3600.0
        valid_events = mouse_events[
            (mouse_events["Elapsed_Seconds"] >= 0)
            & (mouse_events["Elapsed_Seconds"] <= max_seconds)
        ].copy()

        if valid_events.empty:
            print(
                f"No events found for {mouse_id_str} within the 2-hour window."
            )
            continue

        valid_events = valid_events.sort_values(
            by="Elapsed_Seconds"
        ).reset_index(drop=True)

        # # Plot and save
        # out_base_path = os.path.join(
        #     output_dir, f"{mouse_id_str}_temporal_summary"
        # )
        # plot_mouse_void_dynamics_ul(
        #     mouse_id=mouse_id_str,
        #     event_df=valid_events,
        #     output_base_path=out_base_path,
        #     max_hours=max_hours,
        # )
        # print(f"  Generated temporal figure (µL) for {mouse_id_str}")

        # Inside process_single_run_folder loop for each mouse:
        out_base_path = os.path.join(output_dir, f"{mouse_id_str}")

        # 1. Existing temporal stack plot
        plot_mouse_void_dynamics_ul(
            mouse_id=mouse_id_str,
            event_df=valid_events,
            output_base_path=f"{out_base_path}_temporal",
            max_hours=max_hours,
        )

        # 2. New void volume distribution violin plot
        plot_mouse_void_volume_violin(
            mouse_id=mouse_id_str,
            event_df=valid_events,
            output_base_path=f"{out_base_path}_violin",
            max_spot_vol=400.0,  
        )

def batch_process_runs(run_folder_paths):
    """Entry point to process a list of run folder paths."""
    for run_path in run_folder_paths:
        print(f"\n--- Processing Run: {os.path.basename(run_path)} ---")
        process_single_run_folder(run_path , max_hours=2.0)

# --- Execution ---
if __name__ == "__main__":
    runs = [
        r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260716_Baseline2",
        r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260724_POD07",
        r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260731_POD14",
        r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260807_POD21",
        r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260814_POD28",
        r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260821_POD35",
        r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20260828_CF2_Baseline2",
        r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20260915_CF2_POD07",
        r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20260922_CF2_POD14",
        r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20260929_CF2_POD21",
        r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20261006_CF2_POD28",
    ]

    batch_process_runs(runs)

# # --- Execution ---
# if __name__ == "__main__":
#     video_run_folder = r"D:\PAGVGAT_RL\CF1_new\20260821_CF1_POD35"
#     # video_run_folder = r"D:\PAGVGAT_RL\CF1_new\20260716_CF1_Baseline2"
#     process_single_run_folder(video_run_folder, max_hours=2.0)

