import numpy as np
import pandas as pd
import typing
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix



# Training hyperparameters that can be adjusted for different runs of the model
TRAINING_DATA_PATH = "data/events_merged/merged_data_1.csv"
TEST_DATA_PATH = "data/events_merged/merged_data_2.csv"
WINDOW_SIZE = 100
STEP_SIZE = 50
SAVE = False
XGB = True
RF = False
DOWNSAMPLE = True
SAME_SESSION = True
# Define the columns you want to use
SELECTED_COLUMNS = [
    "accelerometer x", "accelerometer y", "accelerometer z",
    "gyroscope x", "gyroscope y", "gyroscope z",
    "quaternion 1", "quaternion i", "quaternion j", "quaternion k"
]

# The statistics you want to compute
STAT_FUNCS = {
    "mean": np.mean,
    "std": np.std,
    "min": np.min,
    "max": np.max,
    "median": np.median
}

# Random Forest hyperparameters
N_ESTIMATORS = 100  # Number of trees in the forest

def read_train_and_test_data(training_data_path: str,
                             test_data_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Reads training and test data from CSV files.
    Args:
        training_data_path (str): Path to the training data CSV file.
        test_data_path (str): Path to the test data CSV file.
    Returns:
        tuple: A tuple containing two pandas DataFrames, the first for training data and the second for test data.
    """

    training_data_frame = pd.read_csv(
        training_data_path,
    )
    test_data_frame = pd.read_csv(
        test_data_path,
    )
    return training_data_frame, test_data_frame


def sliding_window(data: pd.DataFrame, window_size: int, step_size: int) -> list[pd.DataFrame]:
    windows = []
    for start in range(0, len(data) - window_size + 1, step_size):
        end = start + window_size
        windows.append(data[start:end])
    return windows


def drop_nans_in_relevant_columns(df: pd.DataFrame) -> pd.DataFrame:
   # Check the number of NaN values in the accelerometer columns
    print(f"NaN values in accelerometer x: {df['accelerometer x'].isna().sum()}")
    print(f"Total rows in df: {len(df)}")

    # Drop rows with NaN values in accelerometer columns instead of keeping only NaN values
    # This reverses what was done in cells 18 and 19, which kept only rows with NaN values in position columns
    df = df.dropna(subset=['accelerometer x'])

    print(f"Rows after dropping NaN values: {len(df)}")

    return df


def _extract_features(window):
    """
    window: pd.DataFrame with time-series data (a single window)
    returns: dict of feature_name: value
    """
    features = {}
    for col in SELECTED_COLUMNS:
        values = window[col].values
        for stat_name, func in STAT_FUNCS.items():
            feature_name = f"{col}_{stat_name}"
            features[feature_name] = func(values)
    return features

def _extract_label(window):
    """
    window: pd.DataFrame with time-series data (a single window)
    returns: binary label (0 or 1) for the window
    """
    return int(window["acceleration_event"].any())

def extract_features_and_label(window):
    """
    Combines feature and label extraction.
    Returns: dict with all features + 'label'
    """
    features = _extract_features(window)
    label = _extract_label(window)
    features["label"] = label
    return features

def train_rf_model(training_data: pd.DataFrame) -> RandomForestClassifier:
    """
    Trains a Random Forest Classifier on the provided training data.
    Args:
        training_data (pd.DataFrame): DataFrame containing the training data with features and labels.
    Returns:
        RandomForestClassifier: The trained model.
    """
    X = training_data.drop(columns=["label"])
    y = training_data["label"]

    model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=42)
    model.fit(X, y)
    
    return model

def train_xgb_model(training_data: pd.DataFrame):
    """
    Trains an XGBoost Classifier on the provided training data.
    Args:
        training_data (pd.DataFrame): DataFrame containing the training data with features and labels.
    Returns:
        xgb.XGBClassifier: The trained model.
    """
    import xgboost as xgb
    X = training_data.drop(columns=["label"])
    y = training_data["label"]

    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model.fit(X, y)
    
    return model

# TODO: Could add training an AR model and extracting its features for classification
def train_ar_model(training_data: pd.DataFrame):
    from statsmodels.tsa.ar_model import AutoReg
    pass

def downsample(train_df: pd.DataFrame, samples: int) -> pd.DataFrame:
    """reduces the number of negative samples to balance the dataset.

    Args:
        train_df (pd.DataFrame): DataFrame containing the training data with features and labels.
        samples (int): Number of negative samples to keep.

    Returns:
        pd.DataFrame: Downsampled DataFrame with balanced classes.
    """
    positives = train_df[train_df["label"] == 1]
    negatives = train_df[train_df["label"] == 0]
    negatives_sampled = negatives.sample(n=samples, random_state=42)
    downsampled_df = pd.concat([positives, negatives_sampled]).sample(frac=1, random_state=22).reset_index(drop=True)

    return downsampled_df
    
def show_feature_importances(model, feature_names):
    """
    Displays the feature importances of the trained model.
    Args:
        model: The trained model (RandomForest or XGBoost).
        feature_names: List of feature names.
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    print("Feature ranking:")
    for f in range(len(feature_names)):
        print(f"{f + 1}. {feature_names[indices[f]]} ({importances[indices[f]]})")
    
    
def pipeline():
    # 1. Read training and test data
    print("Reading training and test data...")
    training_data, test_data = read_train_and_test_data(
        TRAINING_DATA_PATH,
        TEST_DATA_PATH,
    )
    print("Training Data Shape:", training_data.shape)
    print("Test Data Shape:", test_data.shape)

    # 2. Drop NaN values i.e. position columns
    training_data = drop_nans_in_relevant_columns(training_data)
    test_data = drop_nans_in_relevant_columns(test_data)

    # 3. Apply sliding window to training and test data
    training_windows = sliding_window(training_data, WINDOW_SIZE, STEP_SIZE)
    test_windows = sliding_window(test_data, WINDOW_SIZE, STEP_SIZE)

    print("Training Data Windows:", len(training_windows))
    print("Test Data Windows:", len(test_windows))
    
    model_training_dataframe = [extract_features_and_label(w) for w in training_windows]
    training_df = pd.DataFrame(model_training_dataframe)
    model_test_dataframe = [extract_features_and_label(w) for w in test_windows]
    test_df = pd.DataFrame(model_test_dataframe)
    if DOWNSAMPLE:
        # Downsample the training data to balance the classes
        training_df = downsample(training_df, samples=10000)
        test_df = downsample(test_df, samples=10000)

    if SAVE:
        training_df.to_csv("data/training_features.csv", index=False)
        test_df.to_csv("data/test_features.csv", index=False)
    # 4. Train random forest model
    if RF:
        rf_model = train_rf_model(training_df)
    
    # Train XGBoost model if the flag is set
    if XGB:
        xgboost_model = train_xgb_model(training_df)

    # Show feature importances
    if RF:
        print("Random Forest Feature Importances:")
        show_feature_importances(rf_model, training_df.drop(columns=["label"]).columns)
    if XGB:
        print("XGBoost Feature Importances:")
        show_feature_importances(xgboost_model, training_df.drop(columns=["label"]).columns)
    
    
    # 5. Evaluate the model
    test_X = test_df.drop(columns=["label"])
    test_y = test_df["label"]
    accuracy = xgboost_model.score(test_X, test_y)
    print("Test Accuracy:", accuracy)

    # Confusion Matrix
    y_pred = xgboost_model.predict(test_X)
    cm = confusion_matrix(test_y, y_pred)
    print("Confusion Matrix:")
    print(cm)

if __name__ == "__main__":
    pipeline()