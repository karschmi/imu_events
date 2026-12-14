import os
import pandas as pd
from typing import Union, List, Dict, Optional

inertial_dtypes = {
    "ts in ms": "int64",                 # Timestamps often exceed int32 range
    "formatted local time": "object",    # Date/time as string (or parse separately if needed)
    "sensor id": "int32",
    "mapped id": "int32",
    "number": "int32",
    "full name": "object",
    "x in m": "float32",
    "y in m": "float32",
    "z in m": "float32",
    "heart rate in bpm": "float32",
    "accelerometer x": "float32",
    "accelerometer y": "float32",
    "accelerometer z": "float32",
    "gyroscope x": "float32",
    "gyroscope y": "float32",
    "gyroscope z": "float32",
    "quaternion 1": "float32",
    "quaternion i": "float32",
    "quaternion j": "float32",
    "quaternion k": "float32",
    "Unnamed: 21": "float32",  # Assuming this is an extra column with numeric values or NaNs
    "session": "int32"
}

positions_dtypes = {
    "ts in ms": "int64",                                 # large timestamp in milliseconds
    "formatted local time": "object",                    # string or datetime if parsed separately
    "sensor id": "int32",
    "mapped id": "int32",
    "number": "int32",
    "full name": "object",
    "x in m": "float32",
    "y in m": "float32",
    "z in m": "float32",
    "speed in m/s": "float32",
    "direction of movement in deg": "float32",
    "acceleration in m/s2": "float32",
    "total distance in m": "float32",
    "Unnamed: 13": "float32",     # assuming numeric or NaN
    "session": "int32"
}

inertial_bball_dtypes = {
    "ts in ms": "int64",                 # Timestamps
    "formatted local time": "object",   # Can be parsed as datetime later
    "sensor id": "int32",
    "mapped id": "int32",
    "number": "int32",
    "full name": "object",
    "league id": "float32",             # Contains NaNs, so must be float
    "group id": "int32",
    "group name": "object",
    "x in m": "float32",
    "y in m": "float32",
    "z in m": "float32",
    "accelerometer x": "float32",
    "accelerometer y": "float32",
    "accelerometer z": "float32",
    "gyroscope x": "float32",
    "gyroscope y": "float32",
    "gyroscope z": "float32",
    "quaternion 1": "float32",
    "quaternion i": "float32",
    "quaternion j": "float32",
    "quaternion k": "float32",
    "session": "int32"
}

positions_bball_dtypes = {
    "ts in ms": "int64",
    "formatted local time": "object",  # parse as datetime later if needed
    "sensor id": "float32",            # NaNs present → float
    "mapped id": "float32",            # NaNs present → float
    "number": "float32",               # NaNs present → float
    "full name": "object",
    "league id": "float32",            # contains NaNs
    "group id": "float32",             # contains NaNs
    "group name": "object",
    "x in m": "float32",
    "y in m": "float32",
    "z in m": "float32",
    "acceleration in m/s2": "float32",
    "total distance in m": "float32",
    "heart rate in bpm": "float32",
    "core temperature in celsius": "float32",
    "metabolic power in W/kg": "float32",
    "player orientation in deg": "float32",
    "player orientation category (forward, back, left, right)": "object",
    "ball possession (id of possessed ball)": "float32",  # assuming numeric ball IDs
    "acceleration load": "float32",
    "session": "int32"
}

def load_data(
    practice_folders: Union[str, List[str]] = "1",
    inertial: bool = True,
    positions: bool = True,
    export: bool = True,
    export_summary: bool = True,
    base_dir: str = "../../data/raw/hockey", 
    use_dtypes: Optional[bool] = True
) -> Dict[str, pd.DataFrame]:
    """
    Load one or more practice sessions of sensor and event data, optionally concatenating them.

    Parameters
    ----------
    practice_folders : str or list of str
        Either a single folder name (e.g. "Practice_1") or a list of them
        (e.g. ["1","2"]).
    inertial : bool
        Whether to load inertial sensor CSVs.
    positions : bool
        Whether to load position CSVs.
    export : bool
        Whether to load the Excel export.
    export_summary : bool
        Whether to load the Excel summary export.
    base_dir : str
        Base directory for data (relative to script/notebook).

    Returns
    -------
    dict of pd.DataFrame
        Keys are among "inertial", "positions", "export", "export_summary".
        If multiple folders were given, each DataFrame is the concatenation
        of all sessions, with a new `"session"` column indicating source.
    """
    # Normalize input to list
    if isinstance(practice_folders, str):
        sessions = [practice_folders]
    else:
        if not all(isinstance(s, str) for s in practice_folders):
            raise ValueError("practice_folders must be a string or list of strings")
        sessions = practice_folders

    containers = {
        "inertial": [],
        "positions": [],
        "export": [],
        "export_summary": []
    }

    for sess in sessions:
        practice_folder = "practice_" + sess
        folder = os.path.join(base_dir, practice_folder)
        paths = {
            "inertial": os.path.join(folder, "Practice_inertial.csv"),
            "positions": os.path.join(folder, "Practice_positions.csv"),
            "export": os.path.join(folder, "export-Practice.xlsx"),
            "export_summary": os.path.join(folder, "export-Practice_summary.xlsx")
        }

        file_missing = {key: not os.path.exists(path) for key, path in paths.items()}

        # If any file is missing, skip this session
        if any(file_missing.values()):
            missing_files = [key for key, missing in file_missing.items() if missing]
            print(f"Missing files for session {sess}: {missing_files}")
            folder_path = os.path.join(base_dir, practice_folder)
            print(f"Searching in: {folder_path}")
            print(f"Skip loading session {sess}")
            continue

        if inertial:
            df = pd.read_csv(paths["inertial"], sep=";", dtype=inertial_dtypes if use_dtypes else inertial_bball_dtypes, engine="pyarrow")
            df["session"] = sess
            containers["inertial"].append(df)

        if positions:
            df = pd.read_csv(paths["positions"], sep=";", dtype=positions_dtypes if use_dtypes else positions_bball_dtypes, engine="pyarrow")
            df["session"] = sess
            containers["positions"].append(df)

        if export:
            df = pd.read_excel(paths["export"])
            df["session"] = sess
            containers["export"].append(df)

        if export_summary:
            df = pd.read_excel(paths["export_summary"])
            df["session"] = sess
            containers["export_summary"].append(df)


    result: Dict[str, pd.DataFrame] = {}
    for key, dfs in containers.items():
        if dfs:
            result[key] = pd.concat(dfs, ignore_index=True)

    return result


def load_preprocessed_data(
    practice_folders: Union[str, List[str]] = "1",
    inertial: bool = True,
    positions: bool = True,
    export: bool = True,
    export_summary: bool = True,
    base_dir: str = "../../data/raw/hockey",
    pre_process_dir: str = "../../data/preprocessed/gravity_True_std_False_butter_True_no_quaternion_filter",
) -> Dict[str, pd.DataFrame]:
    """
    Load one or more practice sessions of sensor and event data, optionally concatenating them.

    Parameters
    ----------
    practice_folders : str or list of str
        Either a single folder name (e.g. "Practice_1") or a list of them
        (e.g. ["1","2"]).
    inertial : bool
        Whether to load inertial sensor CSVs.
    positions : bool
        Whether to load position CSVs.
    export : bool
        Whether to load the Excel export.
    export_summary : bool
        Whether to load the Excel summary export.
    base_dir : str
        Base directory for data (relative to script/notebook).

    Returns
    -------
    dict of pd.DataFrame
        Keys are among "inertial", "positions", "export", "export_summary".
        If multiple folders were given, each DataFrame is the concatenation
        of all sessions, with a new `"session"` column indicating source.
    """
    # Normalize input to list
    if isinstance(practice_folders, str):
        sessions = [practice_folders]
    else:
        if not all(isinstance(s, str) for s in practice_folders):
            raise ValueError("practice_folders must be a string or list of strings")
        sessions = practice_folders

    containers = {
        "inertial": [],
        "positions": [],
        "export": [],
        "export_summary": []
    }

    for sess in sessions:
        practice_folder = "practice_" + sess
        folder = os.path.join(base_dir, practice_folder)
        pre_process_folder = os.path.join(pre_process_dir, practice_folder)
        paths = {
            "inertial": os.path.join(pre_process_folder, "Practice_inertial.csv"),
            "positions": os.path.join(folder, "Practice_positions.csv"),
            "export": os.path.join(folder, "export-Practice.xlsx"),
            "export_summary": os.path.join(folder, "export-Practice_summary.xlsx")
        }

        file_missing = {key: not os.path.exists(path) for key, path in paths.items()}

        # If any file is missing, skip this session
        if any(file_missing.values()):
            missing_files = [key for key, missing in file_missing.items() if missing]
            print(f"Missing files for session {sess}: {missing_files}")
            folder_path = os.path.join(base_dir, practice_folder)
            print(f"Searching in: {folder_path}")
            print(f"Skip loading session {sess}")
            continue

        if inertial:
            df = pd.read_csv(paths["inertial"], sep=",", engine="pyarrow")
            df["session"] = sess
            containers["inertial"].append(df)

        if positions:
            df = pd.read_csv(paths["positions"], sep=";", dtype=positions_dtypes, engine="pyarrow")
            df["session"] = sess
            containers["positions"].append(df)

        if export:
            df = pd.read_excel(paths["export"])
            df["session"] = sess
            containers["export"].append(df)

        if export_summary:
            df = pd.read_excel(paths["export_summary"])
            df["session"] = sess
            containers["export_summary"].append(df)


    result: Dict[str, pd.DataFrame] = {}
    for key, dfs in containers.items():
        if dfs:
            result[key] = pd.concat(dfs, ignore_index=True)

    return result


def load_preprocessed_data(
    practice_folders: Union[str, List[str]] = "1",
    inertial: bool = True,
    positions: bool = True,
    export: bool = True,
    export_summary: bool = True,
    base_dir: str = "../../data/raw/hockey",
    pre_process_dir: str = "../../data/preprocessed/gravity_True_std_False_butter_True_no_quaternion_filter",
) -> Dict[str, pd.DataFrame]:
    """
    Load one or more practice sessions of sensor and event data, optionally concatenating them.

    Parameters
    ----------
    practice_folders : str or list of str
        Either a single folder name (e.g. "Practice_1") or a list of them
        (e.g. ["1","2"]).
    inertial : bool
        Whether to load inertial sensor CSVs.
    positions : bool
        Whether to load position CSVs.
    export : bool
        Whether to load the Excel export.
    export_summary : bool
        Whether to load the Excel summary export.
    base_dir : str
        Base directory for data (relative to script/notebook).

    Returns
    -------
    dict of pd.DataFrame
        Keys are among "inertial", "positions", "export", "export_summary".
        If multiple folders were given, each DataFrame is the concatenation
        of all sessions, with a new `"session"` column indicating source.
    """
    # Normalize input to list
    if isinstance(practice_folders, str):
        sessions = [practice_folders]
    else:
        if not all(isinstance(s, str) for s in practice_folders):
            raise ValueError("practice_folders must be a string or list of strings")
        sessions = practice_folders

    containers = {
        "inertial": [],
        "positions": [],
        "export": [],
        "export_summary": []
    }

    for sess in sessions:
        practice_folder = "practice_" + sess
        folder = os.path.join(base_dir, practice_folder)
        pre_process_folder = os.path.join(pre_process_dir, practice_folder)
        paths = {
            "inertial": os.path.join(pre_process_folder, "Practice_inertial.csv"),
            "positions": os.path.join(folder, "Practice_positions.csv"),
            "export": os.path.join(folder, "export-Practice.xlsx"),
            "export_summary": os.path.join(folder, "export-Practice_summary.xlsx")
        }

        file_missing = {key: not os.path.exists(path) for key, path in paths.items()}

        # If any file is missing, skip this session
        if any(file_missing.values()):
            missing_files = [key for key, missing in file_missing.items() if missing]
            print(f"Missing files for session {sess}: {missing_files}")
            folder_path = os.path.join(base_dir, practice_folder)
            print(f"Searching in: {folder_path}")
            print(f"Skip loading session {sess}")
            continue

        if inertial:
            df = pd.read_csv(paths["inertial"], sep=",", engine="pyarrow")
            df["session"] = sess
            containers["inertial"].append(df)

        if positions:
            df = pd.read_csv(paths["positions"], sep=";", engine="pyarrow")
            df["session"] = sess
            containers["positions"].append(df)

        if export:
            df = pd.read_excel(paths["export"])
            df["session"] = sess
            containers["export"].append(df)

        if export_summary:
            df = pd.read_excel(paths["export_summary"])
            df["session"] = sess
            containers["export_summary"].append(df)


    result: Dict[str, pd.DataFrame] = {}
    for key, dfs in containers.items():
        if dfs:
            result[key] = pd.concat(dfs, ignore_index=True)

    return result