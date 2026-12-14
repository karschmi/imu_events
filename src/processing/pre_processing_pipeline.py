import itertools
import os
from imu_preprocessing import preprocess_player_imu_data

# Hyperparameters
list_of_practices = [f"practice_{i}" for i in range(1, 14)]
accelerometer_cols = ['accelerometer x', 'accelerometer y', 'accelerometer z']
gyroscope_cols = ['gyroscope x', 'gyroscope y', 'gyroscope z']
quaternion_cols = ['quaternion 1', 'quaternion i', 'quaternion j', 'quaternion k']
columns_to_process = accelerometer_cols + gyroscope_cols

sampling_rate = 200
filter_cutoff = 15.0
filter_ord = 4

# Not currently used, could be used later for tuning purposes
# i.e. to see which preprocessing combinations lead to best results when 
# fitting a model
def preprocessing_with_all_method_combinations():
    """
    This method goes through all IMU practice files, preprocesses them and 
    stores the processed files as CSVs. 
    It does so for all possible preprocessing combinations and storing them
    """
    script_dir = os.getcwd()
    raw_data_base = os.path.abspath(os.path.join(script_dir, '../../data/raw/hockey'))
    preprocessed_base = os.path.abspath(os.path.join(script_dir, '../../data/preprocessed'))

    # Go through all possible combinations of processing to be able to compare model
    # results for the different processing techniques
    for remove_gravity, butter_filter, standardize in itertools.product([True, False], repeat=3):
        # This folder name is used to see which processing techniques have been used
        boolean_folder = f"gravity_{remove_gravity}_butter_{butter_filter}_std_{standardize}"

        for practice in list_of_practices:
            input_csv_path = os.path.join(raw_data_base, practice, 'Practice_inertial.csv')
            output_csv_path = os.path.join(preprocessed_base, boolean_folder, practice, 'Practice_inertial.csv')

            if not os.path.exists(input_csv_path):
                print(f"Skipping missing file: {input_csv_path}")
                continue

            os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

            preprocess_player_imu_data(
                input_csv_path=input_csv_path,
                output_csv_path=output_csv_path,
                columns_to_process=columns_to_process,
                remove_gravity=remove_gravity,
                butter_filter=butter_filter,
                standardize=standardize,
                sampling_rate=sampling_rate,
                filter_cutoff=filter_cutoff,
                filter_ord=filter_ord
            )
            
def preprocessing():
    """
    Only removes the gravity constant and applies standard scaling
    """
    script_dir = os.getcwd()
    raw_data_base = os.path.abspath(os.path.join(script_dir, 'data/raw/hockey'))
    preprocessed_base = os.path.abspath(os.path.join(script_dir, 'data/preprocessed'))

    # This folder name is used to see which processing techniques have been used
    boolean_folder = f"gravity_True_std_True"

    for practice in list_of_practices:
        input_csv_path = os.path.join(raw_data_base, practice, 'Practice_inertial.csv')
        output_csv_path = os.path.join(preprocessed_base, boolean_folder, practice, 'Practice_inertial.csv')

        if not os.path.exists(input_csv_path):
                print(f"Skipping missing file: {input_csv_path}")
                continue

        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

        preprocess_player_imu_data(
                input_csv_path=input_csv_path,
                output_csv_path=output_csv_path,
                columns_to_process=columns_to_process,
                remove_gravity=True,
                butter_filter=False,
                standardize=True,
                sampling_rate=sampling_rate,
                filter_cutoff=filter_cutoff,
                filter_ord=filter_ord
        ) 
        
def preprocessing_butterworth_and_gravity():
    """
    Only removes the gravity constant and applies standard scaling
    """
    script_dir = os.getcwd()
    raw_data_base = os.path.abspath(os.path.join(script_dir, 'data/raw/hockey'))
    preprocessed_base = os.path.abspath(os.path.join(script_dir, 'data/preprocessed'))

    # This folder name is used to see which processing techniques have been used
    boolean_folder = f"gravity_True_std_False_butter_True_no_quaternion_filter"

    for practice in list_of_practices:
        input_csv_path = os.path.join(raw_data_base, practice, 'Practice_inertial.csv')
        output_csv_path = os.path.join(preprocessed_base, boolean_folder, practice, 'Practice_inertial.csv')

        if not os.path.exists(input_csv_path):
                print(f"Skipping missing file: {input_csv_path}")
                continue

        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

        preprocess_player_imu_data(
                input_csv_path=input_csv_path,
                output_csv_path=output_csv_path,
                columns_to_process=columns_to_process,
                remove_gravity=True,
                butter_filter=True,
                standardize=False,
                sampling_rate=sampling_rate,
                filter_cutoff=filter_cutoff,
                filter_ord=filter_ord
        ) 

def main():
    print("Running pipeline.")
    preprocessing_butterworth_and_gravity()
    print("Finished pipeline.")

if __name__ == '__main__':
    main()
