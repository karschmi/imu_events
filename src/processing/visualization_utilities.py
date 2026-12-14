import numpy as np
import os
import pandas as pd

def apply_backward_fill(
    df,
    cols=('prediction','target'),
    window_ms=500,
    propagate_duplicates=True
):
    """
    For each column in `cols`, in each group:
      1) Sort by 'ts in ms'.
      2) Find all original 1’s → seeds.
      3) For each seed at index i:
           • let t0 = ts[i], left = first row >= t0-window_ms
           • walk j = i-1, i-2, …, left:
               – if orig[j] is NaN: mark filled[j]=1
               – elif orig[j] == 0: break (barrier)
               – else (orig[j]==1): keep going
      4) (opt) if propagate_duplicates, any timestamp with ≥1 becomes all 1,
         but do not overwrite original zeros.
      5) remaining NaN → 0
      6) restore original order
    """
    # 1) sort by time
    df_sorted = df.sort_values('ts in ms').copy()
    ts = df_sorted['ts in ms'].astype(np.int64).to_numpy()

    for col in cols:
        if col not in df_sorted.columns:
            continue

        orig   = df_sorted[col].copy()   # original values
        filled = orig.copy()             # where we write ours

        # 2) locate seeds (original 1s)
        seed_idxs = np.where(orig == 1)[0]

        # 3) for each seed, walk backwards
        for i in seed_idxs:
            t0   = ts[i]
            left = np.searchsorted(ts, t0 - window_ms, side='left')

            for j in range(i-1, left-1, -1):
                v = orig.iloc[j]
                if pd.isna(v):
                    filled.iloc[j] = 1
                elif v == 0:
                    break
                # else v == 1 → keep going

        # 4) optionally propagate to duplicate timestamps (respect original zeros)
        if propagate_duplicates:
            grp_max = filled.groupby(df_sorted['ts in ms']).transform('max')
            # only fill those entries that were originally NaN
            mask = (grp_max == 1) & orig.isna()
            filled[mask] = 1

        # 5) NaN → 0
        df_sorted[col] = filled.fillna(0)

    # 6) restore original index order
    return df_sorted.sort_index()



def load_and_filter_merged(final_df,
                           merged_dir='../../data/events_merged',
                           filename_template='merged_data_{}.csv'):
    """
    Load merged_data for all sessions in final_df, then keep only rows
    where player_id is also in final_df.

    Parameters
    ----------
    final_df : pandas.DataFrame
        DataFrame containing at least 'session' and 'player_id' columns.
    merged_dir : str, optional
        Directory where your merged_data files live.
    filename_template : str, optional
        Template for the merged data filenames; should contain one '{}' that
        will be filled with the session number.

    Returns
    -------
    pandas.DataFrame
        The concatenated & filtered merged_data.
    """
    # get unique sessions and training player_ids
    sessions      = final_df['session'].unique()
    training_ids  = final_df['player_id'].unique()

    dfs = []
    for sess in sessions:
        fname = filename_template.format(sess)
        path  = os.path.join(merged_dir, fname)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Could not find merged file for session {sess!r}: {path}")
        df_sess = pd.read_csv(path)
        dfs.append(df_sess)

    # combine all sessions
    merged_all = pd.concat(dfs, ignore_index=True)

    # filter to only the players in our training set
    filtered = merged_all[merged_all['player_id'].isin(training_ids)].copy()

    return filtered


import pandas as pd

def build_final_df(global_indices, targets, predictions, probabilities, dataset):
    """
    Build a merged DataFrame of metadata + model outputs.

    Parameters
    ----------
    global_indices : Sequence[int]
        List or array of global index values corresponding to each prediction.
    targets : Sequence
        True labels/targets for each example.
    predictions : Sequence
        Model’s predicted labels for each example.
    probabilities : Sequence
        Model’s predicted probabilities (e.g. confidence scores) for each example.
    dataset : object
        A dataset object exposing a `retrieve_metadata_batch(indices: List[int]) -> pd.DataFrame` method.

    Returns
    -------
    pd.DataFrame
        A DataFrame with one row per example, containing:
          - all metadata columns from `dataset`
          - `global_idx`, `target`, `prediction`, `probability`
    """
    # sanity check
    n = len(global_indices)
    if not (len(targets) == len(predictions) == len(probabilities) == n):
        raise ValueError(
            f"All input sequences must be the same length: "
            f"got global_indices={n}, targets={len(targets)}, "
            f"predictions={len(predictions)}, probabilities={len(probabilities)}."
        )

    # build the raw results DataFrame
    results_df = pd.DataFrame({
        'global_idx':   global_indices,
        'target':       targets,
        'prediction':   predictions,
        'probability':  probabilities,
    })

    # fetch metadata for exactly those indices
    meta_df = dataset.retrieve_metadata_batch(global_indices)

    # ensure the merge key exists
    if 'global_idx' not in meta_df.columns:
        meta_df = meta_df.copy()
        meta_df['global_idx'] = global_indices

    # merge on the global_idx column
    final_df = pd.merge(meta_df, results_df, on='global_idx', how='inner')

    return final_df




def drop_columns_with_Prefix_and_remove_prefix(df):
    """
    Drop columns that start with a given prefix.
    
    Args:
        df (pd.DataFrame): The DataFrame to modify.
        prefix (str): The prefix to match.
    
    Returns:
        pd.DataFrame: The modified DataFrame with specified columns dropped.
    """
    # Step 1: Identify base names that exist in both _x and _y versions
    base_names = set()
    for col in df.columns:
        if col.endswith('_x') and col[:-2] + '_y' in df.columns:
            base_names.add(col[:-2])

    # Step 2: Build list of columns to keep
    columns_to_keep = []
    for col in df.columns:
        base = col[:-2]
        if col.endswith('_y') and base in base_names:
            continue  # skip _y if _x version exists
        columns_to_keep.append(col)

    # Step 3: Filter DataFrame
    df_filtered = df[columns_to_keep].copy()

    # Step 4: Remove '_x' suffix from column names
    df_filtered.columns = [col[:-2] if col.endswith('_x') else col for col in df_filtered.columns]
    return df_filtered

def merge_and_backfill(
    merged_data: pd.DataFrame,
    final_df:     pd.DataFrame,
    rm_func,
    fill_func,
    merge_keys:   list = None,
    window_ms: int = 500
) -> pd.DataFrame:
    """
    Merge `merged_data` with `final_df` on the given keys, drop/rename
    prefixed columns using `rm_func`, save original predictions, and
    apply a backward-fill per (player_id, session).

    Parameters
    ----------
    merged_data : pd.DataFrame
        The full sensor/event data.
    final_df : pd.DataFrame
        The DataFrame with your model outputs, must include merge_keys.
    rm_func : Callable[[pd.DataFrame], pd.DataFrame]
        A function that takes a DataFrame and drops columns with a prefix
        and removes that prefix from the column names.
        e.g. `rm.drop_columns_with_Prefix_and_remove_prefix`
    fill_func : Callable[[pd.DataFrame], pd.DataFrame]
        A function to apply to each group for backward-filling.
        e.g. `vu.apply_backward_fill`
    merge_keys : list of str, optional
        Columns to merge on. Defaults to the list you provided.

    Returns
    -------
    pd.DataFrame
        The merged, cleaned, and back-filled DataFrame.
    """
    if merge_keys is None:
        merge_keys = [
            'ts in ms',
            'sensor id',
            'player_id',
            'full name_inertial',
            'x in m_inertial',
            'y in m_inertial',
            'z in m_inertial',
            'session',
        ]

    # 1. merge
    df = pd.merge(
        merged_data,
        final_df,
        on=merge_keys,
        how='left',
    )

    # 2. drop/rename prefixed columns
    df = rm_func(df)

    # 3. keep original prediction
    df['pred_org'] = df['prediction'].copy()

    # 4. group-wise backward fill
    df_out = (
        df
        .groupby(['player_id', 'session'], group_keys=False)
        .apply(fill_func, window_ms=window_ms)
        .copy()
    )

    return df_out



from sklearn.metrics import confusion_matrix

def full_visualization_pipeline(
    global_indices,
    targets,
    predictions,
    probabilities,
    dataset,
    merged_dir: str = '../../data/events_merged',
    filename_template: str = 'merged_data_{}.csv',
    merge_keys: list = None,
    window_ms: int = 500
) -> pd.DataFrame:
    """
    Runs the full end-to-end pipeline:
      1) Build the `final_df` (metadata + preds)
      2) Load & filter merged_data for those sessions & players
      3) Merge, clean prefixes, preserve original pred, apply backward fill
      4) Fill any leftover NaNs in target/prediction, cast to int
      5) Print confusion matrix
      6) Return the final DataFrame copy

    Parameters
    ----------
    global_indices : Sequence[int]
        Your list/array of example IDs.
    targets : Sequence
        True labels.
    predictions : Sequence
        Predicted labels.
    probabilities : Sequence
        Predicted confidences.
    dataset : object
        Must have `retrieve_metadata_batch(list_of_ids) -> pd.DataFrame`.
    merged_dir : str, optional
        Folder containing your `merged_data_<session>.csv` files.
    filename_template : str, optional
        How those files are named, with one `{}` for the session number.
    merge_keys : list of str, optional
        Columns to join on. If None, uses the default list you provided.

    Returns
    -------
    pd.DataFrame
        The fully-merged, back-filled, dtype-fixed DataFrame.
    """
    # 1) build final_df
    final_df = build_final_df(
        global_indices=global_indices,
        targets=targets,
        predictions=predictions,
        probabilities=probabilities,
        dataset=dataset
    )

    # 2) load & filter merged_data
    merged_data = load_and_filter_merged(
        final_df=final_df,
        merged_dir=merged_dir,
        filename_template=filename_template
    )

    # 3) merge, drop prefixes, keep original, backfill
    merged_df1 = merge_and_backfill(
        merged_data=merged_data,
        final_df=final_df,
        rm_func=drop_columns_with_Prefix_and_remove_prefix,
        fill_func=apply_backward_fill,
        merge_keys=merge_keys,
        window_ms=window_ms,
    )

    # 4) fill & cast
    df = merged_df1.copy()
    df['target']     = df['target'].fillna(0).astype(int)
    df['prediction'] = df['prediction'].fillna(0).astype(int)

    # 5) confusion matrix
    cm = confusion_matrix(df['target'], df['prediction'])
    print("Confusion matrix:\n", cm)

    # 6) return
    return df


def annotate_predictions(predictions,session,merged_dir = "../../data/events_merged_aligned"):
    filepath = os.path.join(merged_dir, f"merged_data_{session}.csv")
    file_missing = not os.path.exists(filepath)

    if file_missing:
        print(f"Missing: merged_data_{session} in {merged_dir}")
        return None
    df = pd.read_csv(filepath)

    for i in range(len(predictions)):
        row = predictions.iloc[i]
        start_time = row['start_time']
        end_time = row["end_time"]
        player_id = row['player_id'] 
        col = row['event_type']+ "_pred"
        df.loc[(df['ts in ms'] >= start_time) & (df['ts in ms'] <= end_time) & (df['player_id'] == player_id), col] = 1
    # Fill NaN values with 0

    return df


