# import glob
# import json
# import os
# import zipfile
# import io
# import tempfile
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# from read_roi import read_roi_file, read_roi_zip


# def compute_linear_conversion_factor(squares_csv_path):
#     """Calculates 1D conversion factor (cm per pixel) from 10 cm^2 calibration squares."""
#     squares_df = pd.read_csv(squares_csv_path)
#     squares_df.columns = [c.strip() for c in squares_df.columns]

#     if "Area" not in squares_df.columns:
#         raise KeyError(f"'Area' column missing in {squares_csv_path}")

#     # Mean pixel area across calibration squares
#     mean_square_px_area = squares_df["Area"].mean()

#     # Linear scale factor: sqrt(10 cm^2 / mean_px_area) -> cm per pixel
#     cm_per_px = np.sqrt(10.0 / mean_square_px_area)
#     return cm_per_px


# def get_roi_centroid(roi_dict):
#     """Extracts true centroid (x, y) coordinates across all ImageJ ROI types."""
#     # 1. Check for explicit x, y vertex arrays (Polygons, Freehand, Traced)
#     x_coords = roi_dict.get("x", [])
#     y_coords = roi_dict.get("y", [])

#     if len(x_coords) > 0 and len(y_coords) > 0:
#         return float(np.mean(x_coords)), float(np.mean(y_coords))

#     # 2. Check for bounding box parameters (Rectangles, Ovals)
#     left = roi_dict.get("left", None)
#     top = roi_dict.get("top", None)
#     width = roi_dict.get("width", None)
#     height = roi_dict.get("height", None)

#     if (
#         left is not None
#         and top is not None
#         and width is not None
#         and height is not None
#     ):
#         return float(left + (width / 2.0)), float(top + (height / 2.0))

#     # 3. Check for x1, y1, x2, y2 (Lines)
#     if "x1" in roi_dict and "x2" in roi_dict:
#         return float((roi_dict["x1"] + roi_dict["x2"]) / 2.0), float(
#             (roi_dict["y1"] + roi_dict["y2"]) / 2.0
#         )

#     # 4. If all else fails, print a warning and return None (DO NOT default to 0,0)
#     print(
#         f"Warning: Could not parse ROI keys: {list(roi_dict.keys())} | Type: {roi_dict.get('type')}"
#     )
#     return None, None




# def extract_arena_center(run_data_dir, mouse_id):
#     """Finds the geometric center (X_center, Y_center) of the arena boundary ROI.

#     Handles both a 'cage_bounds' folder and a 'cage_bounds.zip' archive.
#     """
#     cage_bounds_dir = os.path.join(run_data_dir, "cage_bounds")
#     cage_bounds_zip = os.path.join(run_data_dir, "cage_bounds.zip")

#     # --- Scenario A: cage_bounds.zip exists ---
#     if os.path.exists(cage_bounds_zip):
#         with zipfile.ZipFile(cage_bounds_zip, "r") as z:
#             file_list = z.namelist()

#             # Check for mouse_id.roi or mouse_id.zip inside cage_bounds.zip
#             target_roi = f"{mouse_id}.roi"
#             target_zip = f"{mouse_id}.zip"

#             if target_roi in file_list:
#                 # Extract bytes and write to a temporary file for read_roi_file
#                 roi_bytes = z.read(target_roi)
#                 with tempfile.NamedTemporaryFile(
#                     suffix=".roi", delete=False
#                 ) as tmp:
#                     tmp.write(roi_bytes)
#                     tmp_path = tmp.name

#                 try:
#                     roi_data = read_roi_file(tmp_path)
#                     first_key = list(roi_data.keys())[0]
#                     centroid = get_roi_centroid(roi_data[first_key])
#                 finally:
#                     if os.path.exists(tmp_path):
#                         os.remove(tmp_path)  # Clean up temp file

#                 return centroid

#             elif target_zip in file_list:
#                 # Extract nested zip bytes to a temporary file for read_roi_zip
#                 zip_bytes = z.read(target_zip)
#                 with tempfile.NamedTemporaryFile(
#                     suffix=".zip", delete=False
#                 ) as tmp:
#                     tmp.write(zip_bytes)
#                     tmp_path = tmp.name

#                 try:
#                     roi_data = read_roi_zip(tmp_path)
#                     first_key = list(roi_data.keys())[0]
#                     centroid = get_roi_centroid(roi_data[first_key])
#                 finally:
#                     if os.path.exists(tmp_path):
#                         os.remove(tmp_path)

#                 return centroid
#             else:
#                 raise FileNotFoundError(
#                     f"Neither '{target_roi}' nor '{target_zip}' found inside {cage_bounds_zip}"
#                 )

#     # --- Scenario B: Uncompressed cage_bounds folder exists ---
#     elif os.path.exists(cage_bounds_dir):
#         roi_file = os.path.join(cage_bounds_dir, f"{mouse_id}.roi")
#         zip_file = os.path.join(cage_bounds_dir, f"{mouse_id}.zip")

#         if os.path.exists(roi_file):
#             roi_data = read_roi_file(roi_file)
#             first_key = list(roi_data.keys())[0]
#             return get_roi_centroid(roi_data[first_key])
#         elif os.path.exists(zip_file):
#             roi_data = read_roi_zip(zip_file)
#             first_key = list(roi_data.keys())[0]
#             return get_roi_centroid(roi_data[first_key])
#         else:
#             raise FileNotFoundError(
#                 f"Boundary file for '{mouse_id}' not found in {cage_bounds_dir}"
#             )

#     else:
#         raise FileNotFoundError(
#             f"Neither 'cage_bounds' folder nor 'cage_bounds.zip' exists in {run_data_dir}"
#         )


# def extract_spot_centroids(mouse_data_dir, mouse_id):
#     """Extracts list of (x, y) centroids for all void spots in mouse_rois.zip."""
#     rois_zip_path = os.path.join(mouse_data_dir, f"{mouse_id}_rois.zip")

#     if not os.path.exists(rois_zip_path):
#         print(f"Warning: Void ROIs zip missing at {rois_zip_path}")
#         return []

#     roi_dict = read_roi_zip(rois_zip_path)
#     centroids = []

#     for roi_name, roi_content in roi_dict.items():
#         cx, cy = get_roi_centroid(roi_content)
#         centroids.append((cx, cy))

#     return centroids


# def plot_single_mouse_spatial_distribution(
#     mouse_id,
#     distances_cm,
#     output_base_path,
#     bin_size_cm=2.0,
#     max_distance_cm=24.0,
# ):
#     """Plots probability density distribution (% of total void spots) vs distance from center (cm)."""
#     fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)
#     fig.patch.set_facecolor("white")

#     if len(distances_cm) == 0:
#         print(
#             f"Notice: No distance data for mouse {mouse_id}. Skipping plot."
#         )
#         return

#     # Define distance bins (0 to max_distance_cm in increments of bin_size_cm)
#     bins = np.arange(0, max_distance_cm + bin_size_cm, bin_size_cm)

#     # Compute histogram (counts per bin) and convert to percentage probability
#     counts, bin_edges = np.histogram(distances_cm, bins=bins)
#     total_voids = len(distances_cm)
#     probability = (counts / total_voids) * 100.0  # % of total voids

#     # Bin centers for plotting
#     bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

#     # 1. Bar Plot of Probability Distribution
#     ax.bar(
#         bin_centers,
#         probability,
#         width=bin_size_cm * 0.85,
#         color="#4C72B0",
#         edgecolor="#1A3B66",
#         linewidth=1.2,
#         alpha=0.75,
#         align="center",
#         zorder=2,
#         label="Observed Voids",
#     )

#     # 2. Smooth Density Line Overlay
#     ax.plot(
#         bin_centers,
#         probability,
#         color="#1A3B66",
#         linewidth=2.0,
#         linestyle="-",
#         marker="o",
#         markersize=4,
#         zorder=3,
#     )

#     # Formatting
#     ax.set_xlabel(
#         "Distance from Arena Center (cm)", fontsize=11, fontweight="bold"
#     )
#     ax.set_ylabel(
#         "Probability (% of Total Voids)", fontsize=11, fontweight="bold"
#     )
#     ax.set_title(
#         f"Spatial Void Distribution — Mouse {mouse_id}",
#         fontsize=12,
#         fontweight="bold",
#         pad=10,
#     )

#     ax.set_xlim(0, max_distance_cm)
#     ax.set_ylim(0, max(100.0, max(probability) * 1.15) if len(probability) > 0 else 100.0)
#     ax.set_ylim(0, min(100.0, max(probability) * 1.25) if len(probability) > 0 and max(probability) > 0 else 100.0)
#     ax.grid(True, linestyle="--", alpha=0.3)

#     # Stat annotation box
#     ax.text(
#         0.05,
#         0.92,
#         f"n = {total_voids} spots\nMean Dist = {np.mean(distances_cm):.1f} cm",
#         transform=ax.transAxes,
#         verticalalignment="top",
#         fontsize=9,
#         bbox=dict(
#             boxstyle="round,pad=0.3",
#             facecolor="white",
#             edgecolor="#cccccc",
#             alpha=0.9,
#         ),
#     )

#     plt.tight_layout()

#     # Save PNG and SVG formats
#     png_path = f"{output_base_path}_spatial_dist.png"
#     svg_path = f"{output_base_path}_spatial_dist.svg"

#     plt.savefig(png_path, bbox_inches="tight", pad_inches=0.05, dpi=300)
#     plt.savefig(svg_path, bbox_inches="tight", pad_inches=0.05)
#     plt.close()
#     print(f"  Generated spatial distribution figure for Mouse {mouse_id}")


# def process_run_spatial_distributions(run_folder_path, max_distance_cm=24.0):
#     """Parses run folder data to compute and plot spatial void spot distributions."""
#     print(
#         f"\n--- Processing Spatial Distributions: {os.path.basename(run_folder_path)} ---"
#     )

#     # 1. Linear Calibration Factor
#     squares_files = glob.glob(os.path.join(run_folder_path, "*_squares.csv"))
#     if not squares_files:
#         print(f"Error: *_squares.csv missing in {run_folder_path}")
#         return
#     cm_per_px = compute_linear_conversion_factor(squares_files[0])
#     print(f"  [Calibration] Linear scale: {cm_per_px:.6f} cm/px")

#     # 2. Path to data directory
#     data_dir = os.path.join(run_folder_path, "data")
#     if not os.path.exists(data_dir):
#         print(f"Error: 'data' folder missing in {run_folder_path}")
#         return

#     output_dir = os.path.join(run_folder_path, "figures")
#     os.makedirs(output_dir, exist_ok=True)

#     # 3. Parse Eventdata to get Mouse IDs
#     event_csv_files = glob.glob(
#         os.path.join(run_folder_path, "*_eventdata.csv")
#     )
#     if not event_csv_files:
#         print(f"Error: *_eventdata.csv missing in {run_folder_path}")
#         return

#     event_df = pd.read_csv(event_csv_files[0])
#     event_df.columns = [c.strip() for c in event_df.columns]
#     unique_mice = event_df["Mouse"].dropna().unique()

#     # 4. Process spatial distribution per mouse
#     for mouse_id in unique_mice:
#         mouse_id_str = str(mouse_id).strip()
#         mouse_data_dir = os.path.join(data_dir, mouse_id_str)

#         try:
#             # Pass data_dir directly to handle both folder or zip
#             center_x, center_y = extract_arena_center(data_dir, mouse_id_str)
#         except Exception as e:
#             print(
#                 f"  Warning: Could not extract arena center for {mouse_id_str}: {e}"
#             )
#             continue

#         # Get spot centroids
#         spot_centroids = extract_spot_centroids(mouse_data_dir, mouse_id_str)
#         if not spot_centroids:
#             print(f"  Notice: No void spots found for mouse {mouse_id_str}")
#             continue

#         # Calculate Euclidean distance to arena center (in cm)
#         for sx, sy in spot_centroids:
#             if sx is None or sy is None:
#                 continue  # Skip unparseable ROIs rather than placing them at (0,0)
#             dist_px = np.sqrt((sx - center_x) ** 2 + (sy - center_y) ** 2)
#             dist_cm = dist_px * cm_per_px
#             distances_cm.append(dist_cm)

#         # Plot spatial distribution
#         out_base_path = os.path.join(output_dir, f"{mouse_id_str}")
#         plot_single_mouse_spatial_distribution(
#             mouse_id=mouse_id_str,
#             distances_cm=distances_cm,
#             output_base_path=out_base_path,
#             bin_size_cm=2.0,
#             max_distance_cm=max_distance_cm,
#         )



# # --- Execution ---
# if __name__ == "__main__":
#     # video_run_folder = r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20260828_CF2_Baseline2"
#     video_run_folder = r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20261006_CF2_POD28"
#     process_run_spatial_distributions(video_run_folder, max_distance_cm=24.0)

import glob
import io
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

    if "Area" not in squares_df.columns:
        raise KeyError(f"'Area' column missing in {squares_csv_path}")

    mean_square_px_area = squares_df["Area"].mean()
    cm_per_px = np.sqrt(10.0 / mean_square_px_area)
    return cm_per_px


def get_roi_centroid(roi_dict):
    """Extracts true centroid (x, y) coordinates across all ImageJ ROI types,

    including freehand, polygon, oval, ellipse, and rectangular shapes.
    """
    if not isinstance(roi_dict, dict):
        return None, None

    # 1. Check for ImageJ Ellipse / Oval axis keys (ex1, ey1, ex2, ey2)
    if all(k in roi_dict for k in ["ex1", "ey1", "ex2", "ey2"]):
        cx = (roi_dict["ex1"] + roi_dict["ex2"]) / 2.0
        cy = (roi_dict["ey1"] + roi_dict["ey2"]) / 2.0
        return float(cx), float(cy)

    # 2. Check for freehand/polygon vertex coordinate lists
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

    # 3. Check for bounding box parameters (Rectangles, Standard Ovals)
    left = roi_dict.get("left", None)
    top = roi_dict.get("top", None)
    width = roi_dict.get("width", None)
    height = roi_dict.get("height", None)

    if (
        left is not None
        and top is not None
        and width is not None
        and height is not None
    ):
        return float(left + (width / 2.0)), float(top + (height / 2.0))

    # 4. Line ROIs
    if "x1" in roi_dict and "x2" in roi_dict:
        return float((roi_dict["x1"] + roi_dict["x2"]) / 2.0), float(
            (roi_dict["y1"] + roi_dict["y2"]) / 2.0
        )

    print(
        f"  [Warning] Unparseable ROI structure: {roi_dict.get('type')} keys={list(roi_dict.keys())}"
    )
    return None, None


def extract_arena_center(run_data_dir, mouse_id):
    """Finds the geometric center (X_center, Y_center) of the arena boundary ROI."""
    cage_bounds_dir = os.path.join(run_data_dir, "cage_bounds")
    cage_bounds_zip = os.path.join(run_data_dir, "cage_bounds.zip")

    if os.path.exists(cage_bounds_zip):
        with zipfile.ZipFile(cage_bounds_zip, "r") as z:
            file_list = z.namelist()
            target_roi = f"{mouse_id}.roi"
            target_zip = f"{mouse_id}.zip"

            if target_roi in file_list:
                roi_bytes = z.read(target_roi)
                with tempfile.NamedTemporaryFile(
                    suffix=".roi", delete=False
                ) as tmp:
                    tmp.write(roi_bytes)
                    tmp_path = tmp.name

                try:
                    roi_data = read_roi_file(tmp_path)
                    first_key = list(roi_data.keys())[0]
                    centroid = get_roi_centroid(roi_data[first_key])
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

                return centroid

            elif target_zip in file_list:
                zip_bytes = z.read(target_zip)
                with tempfile.NamedTemporaryFile(
                    suffix=".zip", delete=False
                ) as tmp:
                    tmp.write(zip_bytes)
                    tmp_path = tmp.name

                try:
                    roi_data = read_roi_zip(tmp_path)
                    first_key = list(roi_data.keys())[0]
                    centroid = get_roi_centroid(roi_data[first_key])
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

                return centroid
            else:
                raise FileNotFoundError(
                    f"Neither '{target_roi}' nor '{target_zip}' found inside {cage_bounds_zip}"
                )

    elif os.path.exists(cage_bounds_dir):
        roi_file = os.path.join(cage_bounds_dir, f"{mouse_id}.roi")
        zip_file = os.path.join(cage_bounds_dir, f"{mouse_id}.zip")

        if os.path.exists(roi_file):
            roi_data = read_roi_file(roi_file)
            first_key = list(roi_data.keys())[0]
            return get_roi_centroid(roi_data[first_key])
        elif os.path.exists(zip_file):
            roi_data = read_roi_zip(zip_file)
            first_key = list(roi_data.keys())[0]
            return get_roi_centroid(roi_data[first_key])
        else:
            raise FileNotFoundError(
                f"Boundary file for '{mouse_id}' not found in {cage_bounds_dir}"
            )

    else:
        raise FileNotFoundError(
            f"Neither 'cage_bounds' folder nor 'cage_bounds.zip' exists in {run_data_dir}"
        )


def extract_spot_centroids(mouse_data_dir, mouse_id):
    """Extracts list of valid (x, y) centroids for all void spots in mouse_rois.zip."""
    rois_zip_path = os.path.join(mouse_data_dir, f"{mouse_id}_rois.zip")

    if not os.path.exists(rois_zip_path):
        print(f"Warning: Void ROIs zip missing at {rois_zip_path}")
        return []

    roi_dict = read_roi_zip(rois_zip_path)
    centroids = []

    for roi_name, roi_content in roi_dict.items():
        cx, cy = get_roi_centroid(roi_content)
        if cx is not None and cy is not None:
            centroids.append((cx, cy))

    return centroids


def plot_single_mouse_spatial_distribution(
    mouse_id,
    distances_cm,
    output_base_path,
    bin_size_cm=2.0,
    max_distance_cm=24.0,
):
    """Plots probability density distribution (% of total void spots) vs distance from center (cm)."""
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)
    fig.patch.set_facecolor("white")

    if len(distances_cm) == 0:
        print(
            f"Notice: No valid distance data for mouse {mouse_id}. Skipping plot."
        )
        plt.close()
        return

    bins = np.arange(0, max_distance_cm + bin_size_cm, bin_size_cm)
    counts, bin_edges = np.histogram(distances_cm, bins=bins)
    total_voids = len(distances_cm)
    probability = (counts / total_voids) * 100.0

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    ax.bar(
        bin_centers,
        probability,
        width=bin_size_cm * 0.85,
        color="#4C72B0",
        edgecolor="#1A3B66",
        linewidth=1.2,
        alpha=0.75,
        align="center",
        zorder=2,
    )

    ax.plot(
        bin_centers,
        probability,
        color="#1A3B66",
        linewidth=2.0,
        linestyle="-",
        marker="o",
        markersize=4,
        zorder=3,
    )

    ax.set_xlabel(
        "Distance from Arena Center (cm)", fontsize=11, fontweight="bold"
    )
    ax.set_ylabel(
        "Probability (% of Total Voids)", fontsize=11, fontweight="bold"
    )
    ax.set_title(
        f"Spatial Void Distribution — Mouse {mouse_id}",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    ax.set_xlim(0, max_distance_cm)
    max_prob = max(probability) if len(probability) > 0 else 0
    ax.set_ylim(0, max(30.0, max_prob * 1.2))
    ax.grid(True, linestyle="--", alpha=0.3)

    ax.text(
        0.05,
        0.92,
        f"n = {total_voids} spots\nMean Dist = {np.mean(distances_cm):.1f} cm",
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=9,
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            edgecolor="#cccccc",
            alpha=0.9,
        ),
    )

    plt.tight_layout()

    png_path = f"{output_base_path}_spatial_dist.png"
    svg_path = f"{output_base_path}_spatial_dist.svg"

    plt.savefig(png_path, bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.savefig(svg_path, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(f"  Generated spatial distribution figure for Mouse {mouse_id}")


def process_run_spatial_distributions(run_folder_path, max_distance_cm=24.0):
    """Parses run folder data to compute and plot spatial void spot distributions."""
    print(
        f"\n--- Processing Spatial Distributions: {os.path.basename(run_folder_path)} ---"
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

    output_dir = os.path.join(run_folder_path, "figures")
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

        try:
            center_x, center_y = extract_arena_center(data_dir, mouse_id_str)
            if center_x is None or center_y is None:
                print(
                    f"  Warning: Invalid arena center for {mouse_id_str}. Skipping."
                )
                continue
        except Exception as e:
            print(
                f"  Warning: Could not extract arena center for {mouse_id_str}: {e}"
            )
            continue

        spot_centroids = extract_spot_centroids(mouse_data_dir, mouse_id_str)
        if not spot_centroids:
            print(f"  Notice: No void spots found for mouse {mouse_id_str}")
            continue

        # Declare distances_cm properly in scope
        distances_cm = []
        for sx, sy in spot_centroids:
            dist_px = np.sqrt((sx - center_x) ** 2 + (sy - center_y) ** 2)
            dist_cm = dist_px * cm_per_px
            distances_cm.append(dist_cm)

        out_base_path = os.path.join(output_dir, f"{mouse_id_str}")
        plot_single_mouse_spatial_distribution(
            mouse_id=mouse_id_str,
            distances_cm=distances_cm,
            output_base_path=out_base_path,
            bin_size_cm=1.0,
            max_distance_cm=max_distance_cm,
        )

def batch_process_runs(run_folder_paths):
    """Entry point to process a list of run folder paths."""
    for run_path in run_folder_paths:
        print(f"\n--- Processing Run: {os.path.basename(run_path)} ---")
        process_run_spatial_distributions(run_path, max_distance_cm=15.0)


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