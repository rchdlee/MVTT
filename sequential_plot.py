import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_longitudinal_metric(
    df,
    metric_col,
    y_label,
    title,
    output_base_path,
    cohort_filter=None,
    y_lim=None,
):
    """Generates a publication-quality longitudinal bar graph (Mean +- SEM)

    with individual mouse trajectory overlays.
    """
    data = df.copy()

    # Filter for a specific cohort if requested
    if cohort_filter:
        data = data[data["Cohort"] == cohort_filter]

    if data.empty:
        print(f"No data available to plot for metric: {metric_col}")
        return

    # Sort timepoints strictly by integer Timepoint_Order
    data = data.sort_values(by=["Timepoint_Order", "Mouse_ID"])

    # Get ordered unique timepoint names
    ordered_timepoints = (
        data[["Timepoint_Order", "Timepoint"]]
        .drop_duplicates()
        .sort_values("Timepoint_Order")["Timepoint"]
        .tolist()
    )

    # Set up figure
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    fig.patch.set_facecolor("white")

    # 1. Plot Individual Mouse Trajectories (Connecting Lines)
    # Assign a unique color/hue to each mouse
    unique_mice = data["Mouse_ID"].unique()
    palette = sns.color_palette("tab10", n_colors=len(unique_mice))
    mouse_color_map = dict(zip(unique_mice, palette))

    x_positions = {tp: i for i, tp in enumerate(ordered_timepoints)}

    for mouse_id, mouse_group in data.groupby("Mouse_ID"):
        mouse_group = mouse_group.sort_values("Timepoint_Order")
        x_vals = [x_positions[tp] for tp in mouse_group["Timepoint"]]
        y_vals = mouse_group[metric_col]

        # Draw connecting line across sequential timepoints
        ax.plot(
            x_vals,
            y_vals,
            color=mouse_color_map[mouse_id],
            linestyle="-",
            linewidth=1.2,
            alpha=0.6,
            zorder=2,
        )

        # Draw individual data points
        ax.scatter(
            x_vals,
            y_vals,
            color=mouse_color_map[mouse_id],
            s=35,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
            label=f"Mouse {mouse_id}",
        )

    # 2. Compute Group Summary Stats (Mean & SEM) per Timepoint
    stats_df = (
        data.groupby("Timepoint_Order")
        .agg(
            mean_val=(metric_col, "mean"),
            sem_val=(
                metric_col,
                lambda x: x.std() / np.sqrt(len(x)) if len(x) > 1 else 0.0,
            ),
            tp_name=("Timepoint", "first"),
        )
        .reset_index()
    )

    bar_x = [x_positions[tp] for tp in stats_df["tp_name"]]

    # 3. Draw Summary Bar Plot (Mean + SEM error bars)
    ax.bar(
        bar_x,
        stats_df["mean_val"],
        yerr=stats_df["sem_val"],
        capsize=5,
        color="#e0e0e0",
        edgecolor="#333333",
        linewidth=1.5,
        alpha=0.5,
        zorder=1,
        width=0.55,
        error_kw={"ecolor": "#333333", "lw": 1.5, "capthick": 1.5},
    )

    # Formatting
    ax.set_xticks(range(len(ordered_timepoints)))
    ax.set_xticklabels(
        ordered_timepoints, fontsize=10, rotation=0
    )
    ax.set_ylabel(y_label, fontsize=10)
    ax.set_title(title, fontsize=12, pad=12)
    ax.grid(True, linestyle="--", alpha=0.3, axis="y")

    if y_lim:
        ax.set_ylim(y_lim)
    else:
        ax.set_ylim(bottom=0)

    # De-duplicate legend entries (one per mouse)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(
        by_label.values(),
        by_label.keys(),
        bbox_to_anchor=(1.04, 1),
        loc="upper left",
        frameon=True,
    )

    plt.tight_layout()

    # Save PNG and SVG formats
    png_path = f"{output_base_path}.png"
    svg_path = f"{output_base_path}.svg"

    plt.savefig(png_path, bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.savefig(svg_path, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(f"Generated plot: {png_path}")


def generate_all_longitudinal_plots(
    root_dir, cohort=None, max_spot_vol=300.0, max_count=80
):
    """Loads master_void_metrics.csv and generates standard longitudinal bar plots."""
    master_csv = os.path.join(root_dir, "master_void_metrics.csv")

    if not os.path.exists(master_csv):
        print(f"Error: Could not find {master_csv}")
        return

    df = pd.read_csv(master_csv)

    figures_dir = os.path.join(root_dir, "figures_longitudinal")
    os.makedirs(figures_dir, exist_ok=True)

    prefix = f"{cohort}_" if cohort else "All_Cohorts_"

    # 1. Mean Spot Volume Plot
    plot_longitudinal_metric(
        df=df,
        metric_col="Mean_Spot_Volume_uL",
        y_label="Mean Spot Volume (µL)",
        title=(
            f"Mean Spot Volume Across Timepoints ({cohort})"
            if cohort
            else "Mean Spot Volume Across Timepoints"
        ),
        output_base_path=os.path.join(
            figures_dir, f"{prefix}Mean_Spot_Volume"
        ),
        cohort_filter=cohort,
        y_lim=(0, max_spot_vol),
    )

    # 2. Void Count Plot
    plot_longitudinal_metric(
        df=df,
        metric_col="Void_Count",
        y_label="Void Count (Events / 2 Hours)",
        title=(
            f"Void Frequency Across Timepoints ({cohort})"
            if cohort
            else "Void Frequency Across Timepoints"
        ),
        output_base_path=os.path.join(figures_dir, f"{prefix}Void_Count"),
        cohort_filter=cohort,
        y_lim=(0, max_count),
    )

    # 3. Total Volume Plot (Optional extra metric)
    plot_longitudinal_metric(
        df=df,
        metric_col="Total_Void_Volume_uL",
        y_label="Total Void Volume (µL)",
        title=(
            f"Total Void Volume Across Timepoints ({cohort})"
            if cohort
            else "Total Void Volume Across Timepoints"
        ),
        output_base_path=os.path.join(figures_dir, f"{prefix}Total_Volume"),
        cohort_filter=cohort,
        y_lim=(0, 1500),
    )


# --- Execution ---
if __name__ == "__main__":
    # root_experiment_dir = r"D:\PAGVGAT_RL\C_TeTxLC"
    root_experiment_dir = r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\PAG VGAT Folder_mvt\B_hM4d(Gi)\Cohort BM2"

    # Set cohort to 'CF1' (or None to pool all cohorts in master file)
    generate_all_longitudinal_plots(
        root_dir=root_experiment_dir,
        # cohort="CF1",
        max_spot_vol=400.0,
        max_count=80,
    )