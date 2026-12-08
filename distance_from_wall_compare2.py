import glob
import os
import tempfile
import zipfile
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from read_roi import read_roi_file, read_roi_zip

# --- Core Spatial Utility Functions ---


def compute_linear_conversion_factor(squares_csv_path):
    squares_df = pd.read_csv(squares_csv_path)
    squares_df.columns = [c.strip() for c in squares_df.columns]
    mean_square_px_area = squares_df["Area"].mean()
    return np.sqrt(10.0 / mean_square_px_area)


def get_roi_centroid(roi_dict):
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
    left, top = roi_dict.get("left", None), roi_dict.get("top", None)
    width, height = roi_dict.get("width", None), roi_dict.get("height", None)
    if all(v is not None for v in [left, top, width, height]):
        return float(left + (width / 2.0)), float(top + (height / 2.0))

    return None, None


def extract_arena_bbox(run_data_dir, mouse_id):
    """Extracts bounding box [left, top, width, height] of the arena ROI."""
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


# --- Distance from Wall Extraction ---


def calculate_mouse_wall_distance_probability(
    run_path, mouse_id, bin_size_cm=1.0, max_distance_cm=10.0
):
    """Calculates the probability distribution of distance from NEAREST WALL for a single mouse."""
    squares_files = glob.glob(os.path.join(run_path, "*_squares.csv"))
    if not squares_files:
        return None
    cm_per_px = compute_linear_conversion_factor(squares_files[0])

    data_dir = os.path.join(run_path, "data")
    mouse_data_dir = os.path.join(data_dir, mouse_id)

    left, top, width, height = extract_arena_bbox(data_dir, mouse_id)
    if width is None or height is None or width == 0 or height == 0:
        return None

    right = left + width
    bottom = top + height

    spot_centroids = extract_spot_centroids(mouse_data_dir, mouse_id)
    if not spot_centroids:
        return None

    distances_wall_cm = []
    for sx, sy in spot_centroids:
        # Distance to each of the 4 boundaries
        d_left = abs(sx - left)
        d_right = abs(sx - right)
        d_top = abs(sy - top)
        d_bottom = abs(sy - bottom)

        # Distance to the NEAREST wall
        min_dist_px = min(d_left, d_right, d_top, d_bottom)
        min_dist_cm = min_dist_px * cm_per_px
        distances_wall_cm.append(min_dist_cm)

    bins = np.arange(0, max_distance_cm + bin_size_cm, bin_size_cm)
    counts, _ = np.histogram(distances_wall_cm, bins=bins)

    total_voids = len(distances_wall_cm)
    if total_voids == 0:
        return None

    probability = (counts / total_voids) * 100.0
    return probability


def plot_wall_distance_comparison(
    root_dir,
    timepoints_to_compare,
    manifest_filename,
    cohort=None,
    bin_size_cm=1.0,
    max_distance_cm=10.0,
):
    """Generates a comparison plot for Distance from Nearest Wall across specified timepoints."""
    manifest_path = os.path.join(root_dir, manifest_filename)
    if not os.path.exists(manifest_path):
        print(f"Error: Manifest missing at {manifest_path}")
        return

    manifest_df = pd.read_csv(manifest_path)
    manifest_df.columns = [c.strip() for c in manifest_df.columns]

    bins = np.arange(0, max_distance_cm + bin_size_cm, bin_size_cm)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]

    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    fig.patch.set_facecolor("white")

    print(f"\n--- Generating Wall Distance Comparison ({manifest_filename}) ---")

    for idx, tp_name in enumerate(timepoints_to_compare):
        color = colors[idx % len(colors)]

        tp_mask = manifest_df["Timepoint"].str.strip() == tp_name
        if cohort:
            tp_mask &= manifest_df["Cohort"].str.strip() == cohort

        tp_rows = manifest_df[tp_mask]

        if tp_rows.empty:
            print(f"Warning: No manifest rows found for Timepoint '{tp_name}'")
            continue

        timepoint_mouse_profiles = []

        for _, row in tp_rows.iterrows():
            run_path = str(row["Run_Folder_Path"]).strip()
            included_str = str(row["Included_Mice"])

            if pd.isna(row["Included_Mice"]) or included_str.lower() in [
                "nan",
                "none",
                "",
            ]:
                continue

            included_mice = [
                m.strip() for m in included_str.split(",") if m.strip()
            ]

            for mouse_id in included_mice:
                prob = calculate_mouse_wall_distance_probability(
                    run_path=run_path,
                    mouse_id=mouse_id,
                    bin_size_cm=bin_size_cm,
                    max_distance_cm=max_distance_cm,
                )

                if prob is not None:
                    timepoint_mouse_profiles.append(prob)

        if not timepoint_mouse_profiles:
            print(f"Notice: No valid void profile data for '{tp_name}'")
            continue

        profiles_matrix = np.array(timepoint_mouse_profiles)
        n_mice = profiles_matrix.shape[0]

        mean_profile = np.mean(profiles_matrix, axis=0)
        sem_profile = (
            np.std(profiles_matrix, axis=0, ddof=1) / np.sqrt(n_mice)
            if n_mice > 1
            else np.zeros_like(mean_profile)
        )

        # Plot Mean Line
        ax.plot(
            bin_centers,
            mean_profile,
            color=color,
            linewidth=2.5,
            marker="o",
            markersize=5,
            label=f"{tp_name} (n={n_mice} mice)",
            zorder=3,
        )

        # Plot SEM Error Bands
        ax.fill_between(
            bin_centers,
            mean_profile - sem_profile,
            mean_profile + sem_profile,
            color=color,
            alpha=0.2,
            zorder=2,
        )

        print(f"  [{tp_name}] Processed {n_mice} mice.")

    # Formatting
    ax.set_xlabel(
        "Distance from Nearest Wall (cm)", fontsize=11, fontweight="bold"
    )
    ax.set_ylabel(
        "Void Spot Probability (% of Total)", fontsize=11, fontweight="bold"
    )

    title_str = "Void Distribution: Distance from Arena Wall"
    if cohort:
        title_str += f" ({cohort})"
    ax.set_title(title_str, fontsize=13, fontweight="bold", pad=12)

    ax.set_xlim(0, max_distance_cm)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)

    plt.tight_layout()

    # Save output
    output_dir = os.path.join(root_dir, "figures_wall_distance_summary")
    os.makedirs(output_dir, exist_ok=True)

    prefix = f"{cohort}_" if cohort else "All_Cohorts_"
    tp_str = "_vs_".join([t.replace(" ", "") for t in timepoints_to_compare])
    out_base = os.path.join(output_dir, f"{prefix}Wall_Dist_{tp_str}")

    plt.savefig(f"{out_base}.png", bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.savefig(f"{out_base}.svg", bbox_inches="tight", pad_inches=0.05)
    plt.close()

    print(f"\nSaved summary plot to:\n  {out_base}.png\n  {out_base}.svg")


# --- Execution ---
if __name__ == "__main__":
    root_experiment_dir = r"D:\PAGVGAT_RL\C_TeTxLC"

    # Example: Compare Baseline vs POD 28 using custom manifest file
    plot_wall_distance_comparison(
        root_dir=root_experiment_dir,
        timepoints_to_compare=["Baseline", "POD 28"],
        manifest_filename="experiment_manifest_compare2.csv",
        cohort=None,
        bin_size_cm=1.0,  # 1 cm bin steps
        max_distance_cm=10.0,  # 10 cm max distance to wall
    )