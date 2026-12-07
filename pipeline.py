from pathlib import Path

import utils

def batch_analyze_eventdata(root_dir: Path, create_master: bool = False): # parent directory containing all videos that you want to include in the master file
    # Recursively loop through dir and find directories that contain an _eventdata.csv file and process them
    mvt_data_files = list(root_dir.rglob("*_eventdata.csv"))
    for mvt_data_file in mvt_data_files:        
        try:
            # Take raw _eventdata.csv file (with pixel area) and calculate volumes, format, etc
            df, metadata, video_name = utils.process_event_data(mvt_data_file.parent)
            # Take _eventdata_formatted.csv file and summarize each mouse's behavior in run
            utils.summarize_event_data(df, metadata, mvt_data_file.parent, video_name)
        
        except Exception as e:
            print("-------- ERROR --------")
            print(f"Failed to process {mvt_data_file}")
            print(f"Details: \n{e}")
            print("-----------------------")

    # Collect all run_summaries to create master file
    if create_master:
        utils.create_master_file(root_dir, mvt_data_files)

def plot_all_single_groups(root_dir: Path):
    master_df = utils.get_master_df(root_dir)
    unique_groups = utils.get_unique_groups(master_df)

    for group in unique_groups:
        utils.plot_single_group(root_dir, group)


def create_group_summaries(parent_dir: Path, group_folder_names: list, analysis_type: str):
    # =========================================
    # analysis type: "average" or "sequential"
    # =========================================
    for group in group_folder_names:
        group_dir = parent_dir / group
        utils.create_group_summary_byrun(group_dir)
        utils.create_group_summary_bymouse(group_dir)

        # if analysis_type == "average":
        #     utils.create_group_summary_bymouse(group_dir)

# ######################################################################################################
# ######################################################################################################

# PAG VGAT CF1

# project_dir = Path(r"D:\videos\VGAT\CF1")
# project_dir = Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\PAG VGAT Folder_mvt\C_TeTxLC\CF1")

# batch_analyze_eventdata(project_dir, True)
# utils.plot_run_rasters_v2(project_dir, [])
# utils.plot_sequential_data(project_dir, "CF1 Data", "CF", [], ["Baseline1", "Baseline2", "POD7", "POD14", "POD21"])



project_dir = Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\PAG VGAT Folder_mvt\B_hM4d(Gi)\Cohort BM1\experimental - Copy")

# batch_analyze_eventdata(project_dir, True)
# utils.plot_run_rasters_v2(project_dir, ["5570", "5571", "5573"])
utils.plot_sequential_data(project_dir, "BM1 practice graph", "BM", [5570, 5571, 5573], ["1-Saline", "2-DCZ", "3-Saline", "4-DCZ"])



# # PAG VGAT BM1

# project_dir = Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\PAG VGAT Folder_mvt\B_hM4d(Gi)\Cohort BM1\experimental")

# # batch_analyze_eventdata(project_dir, True)
# utils.plot_run_rasters_v2(project_dir, [])
# # utils.plot_sequential_data(project_dir, "BM1 All Mice", "BM", [], ["1-Saline", "2-DCZ", "3-Saline", "4-DCZ"])
# # utils.plot_sequential_data(project_dir, "BM1 5572", "BM", [5570, 5571, 5573], ["1-Saline", "2-DCZ", "3-Saline", "4-DCZ"])





# ######################################################################################################




# # NMS DREADDS
# project_dir = Path(r"\\resfile.bidmc.harvard.edu\Research\Verstegen\Richard\NMS DREADDS\analyzed MVT data\hM3Dq - Gq")
# # batch_analyze_eventdata(project_dir, True)


# # utils.plot_run_rasters_v2(project_dir, [])

# # utils.plot_sequential_data(project_dir, "Nms M Gq", "Nms_M_Gq", ["10A21", "10A22", "10A23", "10A24", "10A78", "10A79", "10A80", "10A81", "10A57", "10A58", "10A59", "10A60", "10A36", "10A37", "10A38"], [])
# # Male1 21 22 23 24
# utils.plot_sequential_data(project_dir, "Nms M Gq M1", "Nms_M_Gq", ["10A78", "10A79", "10A80", "10A81", "10A57", "10A58", "10A59", "10A60", "10A36", "10A37", "10A38"], ["2-Habituation", "3-Saline", "4-CNO", "5-CNO", "6-Saline", "7-DCZ"])
# # Male2 36 37 38
# utils.plot_sequential_data(project_dir, "Nms M Gq M2", "Nms_M_Gq", ["10A21", "10A22", "10A23", "10A24", "10A78", "10A79", "10A80", "10A81", "10A57", "10A58", "10A59", "10A60"], ["1-Saline", "3-DCZ", "4-Saline", "5-DCZ"])
# # Male3 57 58 59 60
# utils.plot_sequential_data(project_dir, "Nms M Gq M3", "Nms_M_Gq", ["10A21", "10A22", "10A23", "10A24", "10A78", "10A79", "10A80", "10A81", "10A36", "10A37", "10A38"], ["1-Saline", "2-DCZ", "4-DCZ", "5-Saline"])
# # Male4 78 79 80 81
# utils.plot_sequential_data(project_dir, "Nms M Gq M4", "Nms_M_Gq", ["10A21", "10A22", "10A23", "10A24", "10A57", "10A58", "10A59", "10A60", "10A36", "10A37", "10A38"], ["1-Saline", "2-DCZ", "3-Saline", "4-DCZ"])


# # utils.plot_sequential_data(project_dir, "Nms F Gq", "Nms_F_Gq", ["10A84", "10A85", "10A86", "10A87", "10A25", "10A26", "10A28"])                                                                 
# # Female1 25 26 28
# utils.plot_sequential_data(project_dir, "Nms F Gq F1", "Nms_F_Gq", ["10A84", "10A85", "10A86", "10A87"], ["2-Acclimation", "3-DCZ", "4-Saline", "5-DCZ", "6-Saline"])                                                                 
# # Female2 84 85 86 87
# utils.plot_sequential_data(project_dir, "Nms F Gq F2", "Nms_F_Gq", ["10A25", "10A26", "10A28"], ["1-Saline", "2-DCZ", "3-Saline", "4-DCZ"])                                                                 







# ######################################################################################################
# ######################################################################################################

# batch_analyze_eventdata(Path(r"C:\Users\rlee21\Documents\MVT\MVTT_testing"), True)
# batch_analyze_eventdata(Path(r"C:\Users\Richard\_Vork\MVT\ERa_KO"), True)
# batch_analyze_eventdata(Path(r"C:\Users\rlee21\Documents\MVT\Penk_FRT_Gq"), True)
# batch_analyze_eventdata(Path(r"C:\Users\Richard\_Vork\Penk_FRT_Gq"), True)
# batch_analyze_eventdata(Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\ERa Project\MVT\MVT_files\averaged_runs"), True)


# utils.plot_sequential_data(Path(r"C:\Users\Richard\_Vork\Penk_FRT_Gq"), "Penk FRT Gq", ["Penk_FRT_Gq"], [], ["Veh1", "CNO1", "Veh2", "CNO2", "Veh3"])
# utils.plot_sequential_data(Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\Richard_\Penk_FRT_Gq"), "Penk FRT Gq without S55", "Penk_FRT_Gq", ["S55"], ["Veh1", "CNO1", "Veh2", "CNO2", "Veh3"])


# create_group_summaries(
#     Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\ERa Project\MVT\MVT_files\averaged_runs"), 
#     # ["AdultF_combined", "GSAdultM", "GSTeenM", "Machado Old Females", "MenoF_bymouse", "Nulliparous", "OldMales", "Parous", "TeenF_combined", "VCD"]
#     ["HFDMales"],
#     "average"
#     )

# create_group_summaries(
#     Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\ERa Project\MVT\MVT_files\ERa_KO"),
#     ["ELF1", "ELF2", "ELM1", "ELM2"],
#     "sequential"
# )

# utils.plot_single_group( Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\ERa Project\MVT\MVT_files\averaged_runs"), "HFDMales")
# plot_all_single_groups( Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\ERa Project\MVT\MVT_files\averaged_runs"))



# utils.create_group_summary_bymouse(Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\ERa Project\MVT\MVT_files\averaged_runs\VCD"))
# utils.create_group_summary_byrun(Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\ERa Project\MVT\MVT_files\averaged_runs\VCD"))


################################################################################################################################################################
# # ERa KO graphs
################################################################################################################################################################

# project_dir = Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\ERa Project\MVT\MVT_files\ERa_KO")

# utils.plot_sequential_data(project_dir, "ELM1 only", "ELM", [4495, 4496, 4497, 4470], ["Baseline1", "Baseline2", "POD07", "POD14", "POD21", "POD28"])
# utils.plot_sequential_data(project_dir, "ELM2 only", "ELM", [3658, 3659, 3524, 3525], ["Baseline1", "Baseline2", "POD07", "POD14", "POD21", "POD28"])
# utils.plot_sequential_data(project_dir, "ELM all bilateral", "ELM", [4496, 4470], ["Baseline1", "Baseline2", "POD07", "POD14", "POD21", "POD28"])

# utils.plot_sequential_data_normalized(project_dir, "ELM1 only", "ELM", [4495, 4496, 4497, 4470], ["Baseline2", "POD07", "POD14", "POD21", "POD28"], "Baseline2")
# utils.plot_sequential_data_normalized(project_dir, "ELM2 only", "ELM", [3658, 3659, 3524, 3525], ["Baseline2", "POD07", "POD14", "POD21", "POD28"], "Baseline2")
# utils.plot_sequential_data_normalized(project_dir, "ELM all bilateral", "ELM", [4496, 4470], ["Baseline2", "POD07", "POD14", "POD21", "POD28"], "Baseline2")

# utils.plot_sequential_data(project_dir, "ELF1 only", "ELF", [4988, 4989, 4990, 4991], ["Baseline1", "Baseline2", "POD07", "POD14", "POD21", "POD28"])
# utils.plot_sequential_data(project_dir, "ELF2 only", "ELF", [4202, 4203, 4204, 4260], ["Baseline1", "Baseline2", "POD07", "POD14", "POD21", "POD28"])
# utils.plot_sequential_data(project_dir, "ELF all bilateral", "ELF", [4203, 4260, 4988, 4990, 4991], ["Baseline1", "Baseline2", "POD07", "POD14", "POD21", "POD28"])

# utils.plot_sequential_data_normalized(project_dir, "ELF1 only", "ELF", [4988, 4989, 4990, 4991], ["Baseline2", "POD07", "POD14", "POD21", "POD28"], "Baseline2")
# utils.plot_sequential_data_normalized(project_dir, "ELF2 only", "ELF", [4202, 4203, 4204, 4260], ["Baseline2", "POD07", "POD14", "POD21", "POD28"], "Baseline2")
# utils.plot_sequential_data_normalized(project_dir, "ELF all bilateral", "ELF", [4203, 4260, 4988, 4990, 4991], ["Baseline2", "POD07", "POD14", "POD21", "POD28"], "Baseline2")



################################################################################################################################################################
# # Raster plots
################################################################################################################################################################
# project_dir = Path(r"C:\Users\rlee21\Documents\MVT\MVT_files\ERa_KO")
# project_dir = Path(r"C:\Users\rlee21\OneDrive - Beth Israel Lahey Health\Verstegen-lab Shared OneDrive\ERa Project\MVT\MVT_files\ERa_KO")

# utils.plot_run_rasters(project_dir, [])

################################################################################################################################################################
# AMS NMS DREADDS
################################################################################################################################################################

# project_dir = Path(r"E:\Andrea MVT 20260421\hM4Di - Gi\Female1")
# project_dir = Path(r"E:\Andrea MVT 20260421\hM3Dq - Gq\Male1")
# project_dir = Path(r"E:\Andrea MVT 20260421\hM3Dq - Gq\Female1")

# project_dir = Path(r"C:\Users\rlee21\Downloads\round2_finished_local")


# batch_analyze_eventdata(project_dir, True)
# # utils.plot_run_rasters(project_dir, [])
# utils.plot_run_rasters_v2(project_dir, [])


# # utils.plot_sequential_data(project_dir, "NMS Female hM4Di (Gi)", "Nms_F_Gi", [], ["1-Saline", "2-DCZ", "3-CNO", "4-Saline"])
# # utils.plot_sequential_data(project_dir, "NMS Male hM3Dq (Gq)", "Nms_M_Gq", [], ["2-Habituation", "3-Saline", "4-CNO", "5-CNO", "6-Saline", "7-DCZ"])
# # utils.plot_sequential_data(project_dir, "NMS Female hM3Dq (Gq)", "Nms_F_Gq", [], ["2-Acclimation", "3-DCZ", "4-Saline", "5-DCZ", "6-Saline"])
# # 
# utils.plot_sequential_data(project_dir, "NMS Male2 Gq", "Nms_M_Gq", ["10A57", "10A58", "10A59", "10A60"], ["1-Saline", "3-DCZ", "4-Saline", "5-DCZ"])
# utils.plot_sequential_data(project_dir, "NMS Male3 Gq", "Nms_M_Gq", ["10A36", "10A37", "10A38"], ["1-Saline", "2-DCZ", "4-DCZ", "5-Saline"])
# utils.plot_sequential_data(project_dir, "NMS Female2 Gq", "Nms_F_Gq", [], ["1-Saline", "2-DCZ", "3-Saline", "4-DCZ"])



# PAG Vglut2 Gi
# batch_analyze_eventdata(Path(r"F:\ChristianV_summer2026_MVT\VGlut2_females\Run1_Saline_20260417"), True)




