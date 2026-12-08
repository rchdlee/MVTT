import glob
import os
import tempfile
import zipfile
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from read_roi import read_roi_file, read_roi_zip


def compute_linear_conversion_factor(squares_csv_path):
    """Calculates 1D conversion factor (cm per pixel) from 10 cm^2 calibration squares."""
    squares_df = pd.read_csv(squares_csv_path)
    squares_df.columns = [c.strip() for c in squares_df.columns]
    mean_square_px_area = squares_df["Area"].mean()
    return np.sqrt(10.0 / mean_square_px_area)


def get_roi_centroid(roi_dict):
    """Extracts true centroid (x, y) coordinates across ImageJ ROI types."""
    if not isinstance(roi_dict, dict):
        return None, None

    # Ellipse / Oval axis keys
    if all(k in roi_dict for k in ["ex1", "ey1", "ex2", "ey2"]):
        cx = (roi_dict["ex1"] + roi_dict["ex2"]) / 2.0
        cy = (roi_dict["ey1"] + roi_dict["ey2"]) / 2.0
        return float(cx), float(cy)

    # Freehand / Polygon vertex lists
    x_coords = roi_dict.get("x", [])
    y_coords = roi_dict.get("y", [])
    if len(x_coords) > 0 and len(y_coords) > 0:
        left_offset = roi_dict.get("left", 0)
        top_offset = roi_dict.get("top", 0)
        x_array = np.array(x_coords, dtype=float)
        y_array = np.array(y_coords, dtype=float)

        if roi_dict.get("type") in ["freehand", "polygon", "traced"]:
            if np.min(x_array) < left_offset and left_offset > 0:
                x_array += left_offset
            if np.min(y_array) < top_offset and top_offset > 0:
                y_array += top_offset

        return float(np.mean(x_array)), float(np.mean(y_array))

    # Bounding box parameters
    left = roi_dict.get("left", None)
    top = roi_dict.get("top", None)
    width = roi_dict.get("width", None)
    height = roi_dict.get("height", None)
    if all(v is not None for v in [left, top, width, height]):
        return float(left + (width / 2.0)), float(top + (height / 2.0))

    return None, None


def extract_arena_bbox(run_data_dir, mouse_id):
    """Extracts bounding box [left, top, width, height] of the arena boundary ROI."""
    cage_bounds_dir = os.path.join(run_data_dir, "cage_bounds")
    cage_bounds_zip = os.path.join(run_data_dir, "cage_bounds.zip")

    roi_dict = None

    if os.path.exists(cage_bounds_zip):
        with zipfile.ZipFile(cage_bounds_zip, "r") as z:
            file_list = z.namelist()
            target_roi, target_zip = f"{mouse_id}.roi", f"{mouse_id}.zip"

            if target_roi in file_list:
                roi_bytes = z.read(target_roi)
                with tempfile.NamedTemporaryFile(
                    suffix=".roi", delete=False
                ) as tmp:
                    tmp.write(roi_bytes)
                    tmp_path = tmp.name
                try:
                    roi_data = read_roi_file(tmp_path)
                    roi_dict = roi_data[list(roi_data.keys())[0]]
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

            elif target_zip in file_list:
                zip_bytes = z.read(target_zip)
                with tempfile.NamedTemporaryFile(
                    suffix=".zip", delete=False
                ) as tmp:
                    tmp.write(zip_bytes)
                    tmp_path = tmp.name
                try:
                    roi_data = read_roi_zip(tmp_path)
                    roi_dict = roi_data[list(roi_data.keys())[0]]
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

    elif os.path.exists(cage_bounds_dir):
        roi_file = os.path.join(cage_bounds_dir, f"{mouse_id}.roi")
        zip_file = os.path.join(cage_bounds_dir, f"{mouse_id}.zip")
        if os.path.exists(roi_file):
            roi_data = read_roi_file(roi_file)
            roi_dict = roi_data[list(roi_data.keys())[0]]
        elif os.path.exists(zip_file):
            roi_data = read_roi_zip(zip_file)
            roi_dict = roi_data[list(roi_data.keys())[0]]

    if roi_dict is not None:
        left = roi_dict.get("left", 0)
        top = roi_dict.get("top", 0)
        width = roi_dict.get("width", 0)
        height = roi_dict.get("height", 0)
        return left, top, width, height

    return None, None, None, None


def extract_spot_centroids(mouse_data_dir, mouse_id):
    """Extracts list of valid (x, y) centroids for all void spots in mouse_rois.zip."""
    rois_zip_path = os.path.join(mouse_data_dir, f"{mouse_id}_rois.zip")
    if not os.path.exists(rois_zip_path):
        return []
    roi_dict = read_roi_zip(rois_zip_path)
    centroids = []
    for _, content in roi_dict.items():
        cx, cy = get_roi_centroid(content)
        if cx is not None and cy is not None:
            centroids.append((cx, cy))
    return centroids


def plot_single_mouse_wall_distance(
    mouse_id,
    distances_wall_cm,
    output_base_path,
    bin_size_cm=1.0,
    max_distance_cm=10.0,
):
    """Plots probability density distribution (% of total void spots) vs distance from nearest wall (cm)."""
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)
    fig.patch.set_facecolor("white")

    if len(distances_wall_cm) == 0:
        print(
            f"Notice: No valid wall distance data for mouse {mouse_id}. Skipping plot."
        )
        plt.close()
        return

    bins = np.arange(0, max_distance_cm + bin_size_cm, bin_size_cm)
    counts, bin_edges = np.histogram(distances_wall_cm, bins=bins)
    total_voids = len(distances_wall_cm)
    probability = (counts / total_voids) * 100.0

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    # 1. Bar plot
    ax.bar(
        bin_centers,
        probability,
        width=bin_size_cm * 0.85,
        color="#2b5c8f",
        edgecolor="#142d48",
        linewidth=1.2,
        alpha=0.75,
        align="center",
        zorder=2,
    )

    # 2. Line overlay
    ax.plot(
        bin_centers,
        probability,
        color="#142d48",
        linewidth=2.0,
        linestyle="-",
        marker="o",
        markersize=4,
        zorder=3,
    )

    # Formatting
    ax.set_xlabel(
        "Distance from Nearest Arena Wall (cm)",
        fontsize=11,
        # fontweight="bold",
    )
    ax.set_ylabel(
        "Probability (% of Total Voids)", fontsize=11, 
    )
    ax.set_title(
        f"Wall Distance Distribution — Mouse {mouse_id}",
        fontsize=12,
        # fontweight="bold",
        pad=10,
    )

    ax.set_xlim(0, max_distance_cm)
    max_prob = max(probability) if len(probability) > 0 else 0
    ax.set_ylim(0, max(30.0, max_prob * 1.25))
    ax.grid(True, linestyle="--", alpha=0.3)

    # Summary box
    # ax.text(
    #     0.05,
    #     0.92,
    #     f"n = {total_voids} spots\nMean Wall Dist = {np.mean(distances_wall_cm):.1f} cm",
    #     transform=ax.transAxes,
    #     verticalalignment="top",
    #     fontsize=9,
    #     bbox=dict(
    #         boxstyle="round,pad=0.3",
    #         facecolor="white",
    #         edgecolor="#cccccc",
    #         alpha=0.9,
    #     ),
    # )

    plt.tight_layout()

    png_path = f"{output_base_path}_wall_dist.png"
    svg_path = f"{output_base_path}_wall_dist.svg"

    plt.savefig(png_path, bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.savefig(svg_path, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(
        f"  Generated single-mouse wall distance plot for Mouse {mouse_id}"
    )


def process_run_wall_distance_plots(
    run_folder_path, bin_size_cm=1.0, max_distance_cm=10.0
):
    """Processes a video run folder and creates individual wall distance distribution plots."""
    print(
        f"\n--- Processing Individual Wall Distributions: {os.path.basename(run_folder_path)} ---"
    )

    squares_files = glob.glob(os.path.join(run_folder_path, "*_squares.csv"))
    if not squares_files:
        print(f"Error: *_squares.csv missing in {run_folder_path}")
        return
    cm_per_px = compute_linear_conversion_factor(squares_files[0])
    print(f"  [Calibration] Linear scale: {cm_per_px:.6f} cm/px")

    data_dir = os.path.join(run_folder_path, "data")
    if not os.path.exists(data_dir):
        print(f"Error: 'data' folder missing in {run_folder_path}")
        return

    output_dir = os.path.join(run_folder_path, "figures_wall_distance")
    os.makedirs(output_dir, exist_ok=True)

    event_csv_files = glob.glob(
        os.path.join(run_folder_path, "*_eventdata.csv")
    )
    if not event_csv_files:
        print(f"Error: *_eventdata.csv missing in {run_folder_path}")
        return

    event_df = pd.read_csv(event_csv_files[0])
    event_df.columns = [c.strip() for c in event_df.columns]
    unique_mice = event_df["Mouse"].dropna().unique()

    for mouse_id in unique_mice:
        mouse_id_str = str(mouse_id).strip()
        mouse_data_dir = os.path.join(data_dir, mouse_id_str)

        left, top, width, height = extract_arena_bbox(data_dir, mouse_id_str)
        if width is None or height is None or width == 0 or height == 0:
            print(
                f"  Warning: Could not extract arena bounding box for {mouse_id_str}. Skipping."
            )
            continue

        right = left + width
        bottom = top + height

        spot_centroids = extract_spot_centroids(mouse_data_dir, mouse_id_str)
        if not spot_centroids:
            print(f"  Notice: No void spots found for mouse {mouse_id_str}")
            continue

        distances_wall_cm = []
        for sx, sy in spot_centroids:
            d_left = abs(sx - left)
            d_right = abs(sx - right)
            d_top = abs(sy - top)
            d_bottom = abs(sy - bottom)

            min_dist_px = min(d_left, d_right, d_top, d_bottom)
            min_dist_cm = min_dist_px * cm_per_px
            distances_wall_cm.append(min_dist_cm)

        out_base_path = os.path.join(output_dir, f"{mouse_id_str}")
        plot_single_mouse_wall_distance(
            mouse_id=mouse_id_str,
            distances_wall_cm=distances_wall_cm,
            output_base_path=out_base_path,
            bin_size_cm=bin_size_cm,
            max_distance_cm=max_distance_cm,
        )

def batch_process_runs(run_folder_paths):
    """Entry point to process a list of run folder paths."""
    for run_path in run_folder_paths:
        print(f"\n--- Processing Run: {os.path.basename(run_path)} ---")
        process_run_wall_distance_plots(
        run_folder_path=run_path, bin_size_cm=1.0, max_distance_cm=10.0
    )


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