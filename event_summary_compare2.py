import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def compute_linear_conversion_factor(squares_csv_path):
    """Calculates 1D conversion factor (cm per pixel) from 10 cm^2 calibration squares."""
    squares_df = pd.read_csv(squares_csv_path)
    squares_df.columns = [c.strip() for c in squares_df.columns]
    mean_square_px_area = squares_df["Area"].mean()
    return np.sqrt(10.0 / mean_square_px_area)


def load_data_from_manifest(
    root_dir, manifest_filename="experiment_manifest_compare2.csv"
):
    """Reads mouse-level summary metrics from root master_void_metrics.csv and computes spot-level void volumes (uL) for Panel B."""
    manifest_path = os.path.join(root_dir, manifest_filename)
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest file missing at: {manifest_path}")

    # 1. Load Root Master Void Metrics
    root_master_csv = os.path.join(root_dir, "master_void_metrics.csv")
    if not os.path.exists(root_master_csv):
        root_matches = glob.glob(
            os.path.join(root_dir, "*master_void_metrics*.csv")
        )
        if root_matches:
            root_master_csv = root_matches[0]
        else:
            raise FileNotFoundError(
                f"Master metrics file missing at root: {root_master_csv}"
            )

    master_df = pd.read_csv(root_master_csv)
    master_df.columns = [c.strip() for c in master_df.columns]

    manifest_df = pd.read_csv(manifest_path)
    manifest_df.columns = [c.strip() for c in manifest_df.columns]

    mouse_summary_list = []
    spot_level_list = []

    print(f"\n--- Loading Data from Manifest ({manifest_filename}) ---")
    print(
        f"Reading mouse-level summary from: {os.path.basename(root_master_csv)}"
    )

    for idx, row in manifest_df.iterrows():
        run_path = str(row["Run_Folder_Path"]).strip()
        display_label = str(row["Timepoint"]).strip()
        cohort = (
            str(row["Cohort"]).strip()
            if "Cohort" in row and pd.notna(row["Cohort"])
            else None
        )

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

        # 2. Extract Mouse-Level Metrics from Root Master CSV
        master_mask = (
            master_df["Timepoint"].astype(str).str.strip().str.lower()
            == display_label.lower()
        )
        if cohort and "Cohort" in master_df.columns:
            master_mask &= (
                master_df["Cohort"].astype(str).str.strip().str.lower()
                == cohort.lower()
            )

        tp_master_rows = master_df[master_mask]

        for mouse_id in included_mice:
            mouse_match = tp_master_rows[
                tp_master_rows["Mouse_ID"].astype(str).str.strip().str.lower()
                == mouse_id.lower()
            ]

            if not mouse_match.empty:
                v_count = pd.to_numeric(
                    mouse_match["Void_Count"].values[0], errors="coerce"
                )
                v_vol = pd.to_numeric(
                    mouse_match["Mean_Spot_Volume_uL"].values[0],
                    errors="coerce",
                )

                mouse_summary_list.append(
                    {
                        "Mouse": mouse_id,
                        "Display_Label": display_label,
                        "Order": idx,
                        "Total_Void_Count": v_count,
                        "Mean_Void_Volume_uL": v_vol,
                    }
                )

        # 3. Compute Spot-Level Void Volumes (uL) for Panel B
        squares_files = glob.glob(os.path.join(run_path, "*_squares.csv"))
        cm_per_px = (
            compute_linear_conversion_factor(squares_files[0])
            if squares_files
            else 0.022
        )

        event_files = glob.glob(os.path.join(run_path, "*_eventdata.csv"))
        if event_files:
            e_df = pd.read_csv(event_files[0])
            e_df.columns = [c.strip() for c in e_df.columns]

            # Filter out calibration rows ('stats', etc.)
            type_col = next(
                (c for c in e_df.columns if "type" in c.lower()), None
            )
            if type_col:
                e_df = e_df[
                    e_df[type_col].astype(str).str.lower().str.contains("void")
                ]

            area_col = next(
                (c for c in e_df.columns if "pixel area" in c.lower() or "area" in c.lower()),
                None,
            )

            if area_col:
                for mouse_id in included_mice:
                    mouse_spots = e_df[
                        e_df["Mouse"].astype(str).str.strip().str.lower()
                        == mouse_id.lower()
                    ]

                    pixel_areas = pd.to_numeric(
                        mouse_spots[area_col], errors="coerce"
                    ).dropna()

                    # Convert Pixel Area -> cm^2 -> uL (using standard paper calibration: 1 cm^2 = 18.2 uL)
                    for px_area in pixel_areas.values:
                        area_cm2 = px_area * (cm_per_px**2)
                        vol_uL = area_cm2 * 18.2

                        spot_level_list.append(
                            {
                                "Mouse": mouse_id,
                                "Display_Label": display_label,
                                "Order": idx,
                                "Spot_Volume_uL": float(vol_uL),
                            }
                        )

    return pd.DataFrame(mouse_summary_list), pd.DataFrame(spot_level_list)


def plot_comparison_summary(
    root_dir, manifest_filename="experiment_manifest_compare2.csv"
):
    """Generates a 2-panel figure: Panel A (Total Void Count) and Panel B (Void Volume SuperPlot Violin)."""
    mouse_df, spot_df = load_data_from_manifest(
        root_dir=root_dir, manifest_filename=manifest_filename
    )

    if mouse_df.empty:
        print(
            "Error: No mouse data loaded. Check root master_void_metrics.csv and manifest paths."
        )
        return

    labels_in_order = mouse_df.sort_values("Order")["Display_Label"].unique()

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=300)
    fig.patch.set_facecolor("white")
    palette = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a"]

    # ==========================================
    # PANEL A: Total Void Count
    # ==========================================
    ax1 = axes[0]

    summary_stats = (
        mouse_df.groupby("Display_Label", observed=False)["Total_Void_Count"]
        .agg(["mean", "sem"])
        .reindex(labels_in_order)
        .reset_index()
    )

    ax1.bar(
        summary_stats["Display_Label"],
        summary_stats["mean"],
        yerr=summary_stats["sem"],
        capsize=5,
        color=[palette[i % len(palette)] for i in range(len(labels_in_order))],
        alpha=0.4,
        edgecolor="black",
        linewidth=1.2,
        zorder=1,
    )

    for mouse in mouse_df["Mouse"].unique():
        m_data = mouse_df[mouse_df["Mouse"] == mouse].sort_values("Order")
        if len(m_data) > 1:
            ax1.plot(
                m_data["Display_Label"],
                m_data["Total_Void_Count"],
                marker="o",
                color="#333333",
                alpha=0.7,
                linewidth=1.2,
                markersize=6,
                zorder=3,
            )
        else:
            ax1.scatter(
                m_data["Display_Label"],
                m_data["Total_Void_Count"],
                color="#333333",
                alpha=0.7,
                s=35,
                zorder=3,
            )

    ax1.set_ylabel(
        "Total Void Count (spots / run)", fontsize=11, fontweight="bold"
    )
    ax1.set_title(
        "A. Total Void Spot Count", fontsize=12, fontweight="bold", pad=10
    )
    ax1.grid(True, linestyle="--", alpha=0.3, axis="y")
    ax1.set_ylim(bottom=0)

    # ==========================================
    # PANEL B: Void Volume Distribution (SuperPlot)
    # ==========================================
    ax2 = axes[1]

    if not spot_df.empty and len(spot_df) > 0:
        print(f"\n--- Panel B Spot Volume Diagnostics ---")
        for lbl in labels_in_order:
            lbl_spots = spot_df[spot_df["Display_Label"] == lbl]
            print(
                f"  [{lbl}] {len(lbl_spots)} spot volume data points loaded for violin plot."
            )

        # 1. Violin Plot of All Spot Volumes
        sns.violinplot(
            data=spot_df,
            x="Display_Label",
            y="Spot_Volume_uL",
            order=labels_in_order,
            palette=palette[: len(labels_in_order)],
            inner=None,
            cut=0,
            bw_adjust=0.5,
            density_norm="width",
            alpha=0.35,
            linewidth=1.2,
            ax=ax2,
            zorder=1,
        )

        # 2. Individual Spot Points Jitter Overlay
        sns.stripplot(
            data=spot_df,
            x="Display_Label",
            y="Spot_Volume_uL",
            order=labels_in_order,
            color="#888888",
            alpha=0.35,
            size=3,
            jitter=0.18,
            ax=ax2,
            zorder=2,
        )

    # 3. Mouse-Level Mean Overlay
    for mouse in mouse_df["Mouse"].unique():
        m_data = mouse_df[mouse_df["Mouse"] == mouse].sort_values("Order")
        if len(m_data) > 1:
            ax2.plot(
                m_data["Display_Label"],
                m_data["Mean_Void_Volume_uL"],
                marker="D",
                color="#111111",
                alpha=0.9,
                linewidth=1.8,
                markersize=7,
                zorder=4,
            )
        else:
            ax2.scatter(
                m_data["Display_Label"],
                m_data["Mean_Void_Volume_uL"],
                color="#111111",
                alpha=0.9,
                marker="D",
                s=45,
                zorder=4,
            )

    ax2.set_ylabel("Void Volume (µL)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("")
    ax2.set_title(
        "B. Void Spot Volume Distribution",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(True, linestyle="--", alpha=0.3, axis="y")
    ax2.set_ylim(bottom=0)

    plt.tight_layout()

    # Save outputs
    output_dir = os.path.join(root_dir, "figures_comparison_summary")
    os.makedirs(output_dir, exist_ok=True)
    out_base = os.path.join(output_dir, "Manifest_Comparison_Summary")

    plt.savefig(f"{out_base}.png", bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.savefig(f"{out_base}.svg", bbox_inches="tight", pad_inches=0.05)
    plt.close()

    print(
        f"\nSuccessfully generated comparison plot:\n  {out_base}.png\n  {out_base}.svg"
    )


if __name__ == "__main__":
    root_experiment_dir = r"D:\PAGVGAT_RL\C_TeTxLC"
    plot_comparison_summary(
        root_dir=root_experiment_dir,
        manifest_filename="experiment_manifest_compare2.csv",
    )