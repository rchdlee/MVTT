import glob
import os
import matplotlib.cm as cm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path
from roifile import ImagejRoi


def load_fiji_roi_as_path(roi):
    """Convert an ImagejRoi object into a Matplotlib Path robustly."""
    coords = None

    if callable(getattr(roi, "coordinates", None)):
        try:
            coords = roi.coordinates()
        except Exception:
            coords = None

    if coords is None:
        if (
            hasattr(roi, "integer_coordinates")
            and roi.integer_coordinates is not None
        ):
            coords = np.asarray(roi.integer_coordinates) + [roi.left, roi.top]
        else:
            coords = np.array(
                [
                    [roi.left, roi.top],
                    [roi.right, roi.top],
                    [roi.right, roi.bottom],
                    [roi.left, roi.bottom],
                ]
            )

    coords = np.asarray(coords)

    if len(coords) > 0 and not np.array_equal(coords[0], coords[-1]):
        coords = np.vstack([coords, coords[0]])

    return Path(coords)


def plot_mouse_void_spots_anchored(
    roi_zip_path,
    cage_roi_obj,
    output_base_path,  # Path without extension (e.g., .../C1_void_summary)
    canvas_width=650,  # Tightened canvas width
    canvas_height=475,  # Tightened canvas height
    colormap_name="tab10",
):
    """Renders void spot ROIs anchored to a specific mouse's cage bound ROI

    and exports both PNG and SVG formats.
    """
    # Convert cage boundary ROI to Matplotlib Path
    cage_path = load_fiji_roi_as_path(cage_roi_obj)

    # Calculate center coordinates of this mouse's cage bound
    center_x = (cage_roi_obj.left + cage_roi_obj.right) / 2.0
    center_y = (cage_roi_obj.top + cage_roi_obj.bottom) / 2.0

    # Calculate 650x475 window limits around the center
    half_w = canvas_width / 2.0
    half_h = canvas_height / 2.0

    crop_min_x = center_x - half_w
    crop_max_x = center_x + half_w
    crop_min_y = center_y - half_h
    crop_max_y = center_y + half_h

    # Load void spot ROIs if zip exists
    void_paths = []
    if os.path.exists(roi_zip_path):
        void_rois = ImagejRoi.fromfile(roi_zip_path)
        if not isinstance(void_rois, list):
            void_rois = [void_rois]
        void_paths = [load_fiji_roi_as_path(r) for r in void_rois]

    # Setup 650x475 aspect ratio canvas
    aspect_ratio = canvas_height / canvas_width
    fig_width = 6.5
    fig_height = fig_width * aspect_ratio

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=300)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    # Draw light gray cage boundary
    cage_patch = patches.PathPatch(
        cage_path,
        facecolor="none",
        edgecolor="#B0B0B0",
        linewidth=1.5,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(cage_patch)

    # Draw void spots
    if void_paths:
        cmap = cm.get_cmap(colormap_name, len(void_paths))
        for idx, path in enumerate(void_paths):
            outline_color = cmap(idx % cmap.N)
            patch = patches.PathPatch(
                path,
                facecolor="black",
                edgecolor=outline_color,
                linewidth=1.0,
                alpha=0.9,
                zorder=2,
            )
            ax.add_patch(patch)

    # Apply crop limits and invert Y axis
    ax.set_xlim(crop_min_x, crop_max_x)
    ax.set_ylim(crop_max_y, crop_min_y)

    ax.set_aspect("equal")
    ax.axis("off")

    plt.tight_layout(pad=0)

    # Save PNG
    png_path = f"{output_base_path}.png"
    plt.savefig(png_path, bbox_inches="tight", pad_inches=0.0, dpi=300)

    # Save SVG (scalable vector format)
    svg_path = f"{output_base_path}.svg"
    plt.savefig(svg_path, bbox_inches="tight", pad_inches=0.0)

    plt.close()


def process_run_folder(
    run_folder_path, canvas_width=650, canvas_height=475, output_dir=None
):
    """Processes a single run folder containing a 'data/' directory with cage bounds

    and mouse subfolders.
    """
    data_dir = os.path.join(run_folder_path, "data")
    if not os.path.exists(data_dir):
        print(f"Skipping {run_folder_path}: 'data' directory not found.")
        return

    cage_zip_path = os.path.join(data_dir, "cage_bounds.zip")
    if not os.path.exists(cage_zip_path):
        print(f"Skipping {run_folder_path}: 'cage_bounds.zip' not found.")
        return

    raw_cage_rois = ImagejRoi.fromfile(cage_zip_path)
    if not isinstance(raw_cage_rois, list):
        raw_cage_rois = [raw_cage_rois]

    cage_rois = {}
    for r in raw_cage_rois:
        mouse_name = os.path.splitext(r.name)[0]
        cage_rois[mouse_name] = r

    if output_dir is None:
        output_dir = os.path.join(run_folder_path, "figures")
    os.makedirs(output_dir, exist_ok=True)

    subdirectories = [
        d
        for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ]

    for mouse_id in subdirectories:
        mouse_dir = os.path.join(data_dir, mouse_id)

        roi_zip_name = f"{mouse_id}_ROIs.zip"
        roi_zip_path = os.path.join(mouse_dir, roi_zip_name)

        if mouse_id not in cage_rois:
            print(
                f"Warning: No matching cage bound '{mouse_id}' in cage_bounds.zip for mouse {mouse_id}"
            )
            continue

        cage_roi_obj = cage_rois[mouse_id]
        out_base_path = os.path.join(output_dir, f"{mouse_id}_all_event_ROIs")

        try:
            plot_mouse_void_spots_anchored(
                roi_zip_path=roi_zip_path,
                cage_roi_obj=cage_roi_obj,
                output_base_path=out_base_path,
                canvas_width=canvas_width,
                canvas_height=canvas_height,
            )
            print(f"Generated PNG & SVG for {mouse_id} in {output_dir}")
        except Exception as e:
            print(f"Error processing {mouse_id} in {run_folder_path}: {e}")


def batch_process_runs(run_folder_paths):
    """Entry point to process a list of run folder paths."""
    for run_path in run_folder_paths:
        print(f"\n--- Processing Run: {os.path.basename(run_path)} ---")
        process_run_folder(run_path)


if __name__ == "__main__":
    runs = [
        # r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260716_Baseline2",
        # r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260724_POD07",
        # r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260731_POD14",
        # r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260807_POD21",
        # r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260814_POD28",
        # r"D:\PAGVGAT_RL\C_TeTxLC\CF1\CF1_20260821_POD35",
        # r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20260828_CF2_Baseline2",
        # r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20260915_CF2_POD07",
        # r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20260922_CF2_POD14",
        # r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20260929_CF2_POD21",
        # r"D:\PAGVGAT_RL\C_TeTxLC\CF2\Experimental\20261006_CF2_POD28",
        r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\PAG VGAT Folder_mvt\B_hM4d(Gi)\Cohort BM2\Experimental\20260904_BM2_Saline-1",
        r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\PAG VGAT Folder_mvt\B_hM4d(Gi)\Cohort BM2\Experimental\20260907_BM2_DCZ-0pt1mgkg-1",
        r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\PAG VGAT Folder_mvt\B_hM4d(Gi)\Cohort BM2\Experimental\20260911_BM2_Saline-2",
        r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\PAG VGAT Folder_mvt\B_hM4d(Gi)\Cohort BM2\Experimental\20260916_BM2_DCZ-0pt1mgkg-2",
    ]

    batch_process_runs(runs)