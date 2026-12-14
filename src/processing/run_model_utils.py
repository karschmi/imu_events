import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
import glob
from tqdm import tqdm
from numpy.lib.recfunctions import append_fields
import copy

class IMUPlayerDataset(Dataset):
    def __init__(self, npz_dir, lookup_name, sessions=None, lookup_dir=None, max_cache_size=200):
        
        # Check if npz_dir exists and if not raise error
        if not os.path.exists(npz_dir):
            raise FileNotFoundError(f"Npz data directory {npz_dir} does not exist.")
        else:
            self.npz_dir = npz_dir

        # Check if sessions is a list of strings
        if not isinstance(sessions, list) or not all(isinstance(s, str) for s in sessions):
            raise TypeError("Sessions must be a list of strings or a comma-separated string of session IDs.")
        else:
            self.sessions = sessions

        # Initialize the caches
        self.data_cache = {}
        self.meta_cache = {}
        self.max_cache_size = max_cache_size
        
        ## Initialize the lookup table

        # Check if lookup_dir exists and if not, create it
        if lookup_dir is None:
            lookup_dir = os.path.join(npz_dir, "lookups")
            os.makedirs(lookup_dir, exist_ok=True)

        self.lookup_path = os.path.join(lookup_dir, f"lookup_{lookup_name}.npy")
        self.lookup_table = self._build_lookup(self.lookup_path, self.sessions)

        # Number of unique player and  session ids combinations
        self.unique_players = len(np.unique(self.lookup_table[["player_id", "session_id"]]))
        
        # Initially set to False, automatically set to True if mean/std are computed
        self.standardize = False
        self.mean = None
        self.std = None
        
    def __len__(self):
        return len(self.lookup_table)
    
    ## Lookup Table Creation and Loading
    def _build_lookup(self, lookup_path, sessions):

        print(f"Building lookup table {lookup_path} and loading it.")

        global_idx = 0
        all_rows = []

        for session in sessions:
            meta_path = os.path.join(self.npz_dir, "meta", f"session_{session}")
            meta_files = glob.glob(os.path.join(meta_path, "meta_data_*.csv"))

            for meta_file in meta_files:
                df = pd.read_csv(meta_file, usecols=["index", "player_id", "session"])
                df["global_idx"] = np.arange(global_idx, global_idx + len(df), dtype=np.uint32)
                global_idx += len(df)
                all_rows.append(df)

        final_df = pd.concat(all_rows, ignore_index=True)

        # Rename to match dtype field names
        final_df.rename(columns={"index": "local_idx", "session": "session_id"}, inplace=True)

        # Cast all columns to save memory
        final_df = final_df.astype({
            "global_idx":   np.uint32,
            "player_id":    np.uint32,
            "session_id":   np.uint8,
            "local_idx":    np.uint32
        })

        # Convert to structured array
        lookup_table = final_df[["global_idx", "player_id", "session_id", "local_idx"]].to_records(index=False)

        # Save and reload (optional but OK)
        np.save(lookup_path, lookup_table)
        lookup_table = np.load(lookup_path, allow_pickle=True)
        return lookup_table

    def __getitem__(self, idx):
        entry = self.lookup_table[idx]

        player_id = int(entry['player_id'])
        session_id = int(entry['session_id'])
        local_idx = int(entry['local_idx'])

        cache_key = (session_id, player_id)

        cache_entry = self._get_cached_data(
            cache_key,
            session_id,
            player_id
        )

        x = cache_entry['x'][local_idx]
        y = cache_entry['y'][local_idx]

        if self.standardize:
            if self.mean is None or self.std is None:
                raise ValueError("Mean and std must be set before standardizing.")
            x = (x - self.mean) / self.std

        return torch.from_numpy(x).float(), torch.tensor(y, dtype=torch.float32), int(self.lookup_table[idx]['global_idx'])

    def _get_cached_data(self, cache_key, session_id, player_id):
        if cache_key not in self.data_cache:
            if len(self.data_cache) >= self.max_cache_size:
                first_key = next(iter(self.data_cache))
                del self.data_cache[first_key]

            # Load the data and cache it

            file_path = os.path.join(
            self.npz_dir,
            "data",
            f"session_{session_id}",
            f"train_data_{player_id}.npz"
            )
            
            with np.load(file_path) as npz:
                
                x_array = npz['x']
                y_array = npz['y']

                self.data_cache[cache_key] = {'x': x_array, 'y': y_array}

        return self.data_cache[cache_key]

    def retrieve_metadata(self, idx, cols=None):
        entry = self.lookup_table[idx]

        player_id = int(entry['player_id'])
        session_id = int(entry['session_id'])
        local_idx = int(entry['local_idx'])

        cache_key = (session_id, player_id)

        df = self._get_cached_metadata(cache_key, session_id, player_id, cols)
        metadata = df.iloc[local_idx]
        return metadata
    
    def _get_cached_metadata(self, cache_key, session_id, player_id, cols):
        if cache_key not in self.meta_cache:
            if len(self.meta_cache) >= self.max_cache_size:
                first_key = next(iter(self.meta_cache))
                del self.meta_cache[first_key]

            # Load the data and cache it
            meta_path = os.path.join(
                self.npz_dir,
                "meta",
                f"session_{session_id}",
                f"meta_data_{player_id}.csv"
            )
            
            if not os.path.exists(meta_path):
                raise FileNotFoundError(f"Metadata file {meta_path} does not exist.")
            
            self.meta_cache[cache_key] = pd.read_csv(meta_path, usecols=cols)
        if cols is not None:
            return self.meta_cache[cache_key][cols]
        else:
            return self.meta_cache[cache_key]
    
    def retrieve_metadata_batch(self, indices, cols=None):
        records = []

        for idx in tqdm(indices, desc="Loading metadata"):
            record = self.retrieve_metadata(idx, cols)
            records.append(record)

        return pd.DataFrame(records)
    
    def compute_mean_std(self, indices):
        
        total_sum = None
        total_sq_sum = None
        total_count = 0

        for idx in indices:
            x, _, _ = self[idx]  # x: (seq_len, feature_dim)
            x = x.numpy().reshape(-1, x.shape[-1])  # Flatten over time

            if total_sum is None:
                total_sum = np.zeros(x.shape[1], dtype=np.float64)
                total_sq_sum = np.zeros(x.shape[1], dtype=np.float64)

            total_sum += x.sum(axis=0)
            total_sq_sum += (x ** 2).sum(axis=0)
            total_count += x.shape[0]

        mean = total_sum / total_count
        std = np.sqrt(total_sq_sum / total_count - mean ** 2 + 1e-8)

        return mean, std

### === Create GroupedSampler ==== ###

class GroupedSampler(Sampler):
    def __init__(self, dataset, subset_indices, batch_size=32, shuffle=True, num_files_per_group=30, batches_per_group=50000000000):

        #Initialize the dataset
        self.dataset = dataset
        self.subset_indices = subset_indices
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.batches_per_group = batches_per_group
        
        # Filter the lookup table to only include the specified (test,train,val) set
        self.lookup_table = dataset.lookup_table[subset_indices].copy()

        # Get the group_ids which define what is in a batch
        self.pairs_per_group = self._get_pairs_per_group(num_files_per_group)
        self.lookup_table_grouped = self._assign_group_ids()

    def _get_pairs_per_group(self, num_files_per_group):
        
        unique_pairs = np.unique(self.lookup_table[["player_id", "session_id"]])
        np.random.shuffle(unique_pairs)
        
        # Chunk into groups of 30
        pairs_per_group = [
            [tuple(map(int, pair)) for pair in unique_pairs[i:i + num_files_per_group]]
            for i in range(0, len(unique_pairs), num_files_per_group)
            ]
        
        return pairs_per_group
    
    def _assign_group_ids(self):
        
        group_ids = np.full(len(self.lookup_table), -1, dtype=int)

        group_id = 0
        for group in self.pairs_per_group:
            for pair in group:
                mask = (self.lookup_table['player_id'] == pair[0]) & (self.lookup_table['session_id'] == pair[1])
                group_ids[mask] = group_id
            group_id += 1

        return append_fields(self.lookup_table, 'group_id', group_ids, usemask=False)

    def __iter__(self):

        group_ids = np.unique(self.lookup_table_grouped['group_id'])

        if self.shuffle:
            np.random.shuffle(group_ids)

        # Build a dict of group_id → list of remaining indices
        group_to_indices = {}
        for gid in group_ids:
            mask = self.lookup_table_grouped['group_id'] == gid
            group_indices = np.asarray(self.lookup_table_grouped[mask]['global_idx'])

            if self.shuffle:
                np.random.shuffle(group_indices)

            group_to_indices[gid] = list(group_indices)

        # Cycle through groups until all are empty
        active_groups = list(group_to_indices.keys())

        while active_groups:
            for gid in active_groups.copy():
                for _ in range(self.batches_per_group):
                    
                    remaining = group_to_indices[gid]
                    
                    if not remaining:
                        active_groups.remove(gid)
                        break

                    # Yield up to `batches_per_group` batches
                    batch = remaining[:self.batch_size]
                    group_to_indices[gid] = remaining[self.batch_size:]
                    yield np.array(batch)

    def __len__(self):
        total = 0
        for gid in np.unique(self.lookup_table_grouped['group_id']):

            count = np.sum(self.lookup_table_grouped['group_id'] == gid)
            total += int(np.ceil(count / self.batch_size))
        return total

###====== Train/Validation/Test Split Functions ======###

def get_split(dataset,cfg , split="mixed", train_ratio=0.8, val_ratio=0.1, test_session=None, val_session=None):

    lookup_path = dataset.lookup_path

    if not os.path.exists(lookup_path):
        raise FileNotFoundError(f"Lookup table {lookup_path} of dataset {dataset} does not exist.")

    if split == "mixed":
        return mixed_split(dataset, train_ratio, val_ratio)
    elif split == "holdout":
        test_players = None
        if "test_players" in cfg["train_split"]:
            test_players = cfg["train_split"]["test_players"]
        return holdout_split(dataset, train_ratio, val_ratio, test_players=test_players)
    elif split == "session":
        return session_split(dataset, test_sessions = test_session, val_sessions = val_session)
    else:
        raise ValueError("Regime must be 'mixed' or 'holdout'")

def mixed_split(dataset, train_ratio=0.8, val_ratio=0.1, seed=42):
    
    np.random.seed(seed)

    indices = dataset.lookup_table['global_idx'].copy()

    np.random.shuffle(indices)

    n_total = len(indices)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return train_idx, val_idx, test_idx

def holdout_split(dataset, train_ratio=0.8, val_ratio=0.1, seed=42, test_players = None):
    #if players is None
    players = np.unique(dataset.lookup_table['player_id'])
    if test_players is None:
        np.random.seed(seed)
        np.random.shuffle(players)
        n_total = len(players)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        train_players = set(players[:n_train])
        val_players = set(players[n_train:n_train + n_val])
        test_players = set(players[n_train + n_val:])
    else:
        test_players = set(test_players)
        remaining_players = np.array([p for p in players if p not in test_players])
        
        np.random.seed(seed)
        np.random.shuffle(remaining_players)
        
        n_remaining = len(remaining_players)
        n_train = int(n_remaining * train_ratio / (train_ratio + val_ratio))
        # Allocate based on proportion of remaining data (excluding test set)
        train_players = set(remaining_players[:n_train])
        val_players = set(remaining_players[n_train:])
    

    def get_indices(group):
        mask = np.isin(dataset.lookup_table['player_id'], list(group))
        return dataset.lookup_table['global_idx'][mask]
    
    train_idx = get_indices(train_players)	
    val_idx = get_indices(val_players)
    test_idx = get_indices(test_players)

    return train_idx, val_idx, test_idx

def session_split(dataset, seed=42, test_sessions=None, val_sessions=None):
    np.random.seed(seed)

    if test_sessions is None or val_sessions is None:
        raise ValueError("You must provide a list of test_sessions and val_sessions to ensure consistent session distribution.")

    all_sessions = np.unique(dataset.lookup_table['session_id']).copy()
    test_sessions = np.array(test_sessions)
    val_sessions = np.array(val_sessions)
    train_sessions = np.setdiff1d(all_sessions, np.union1d(test_sessions, val_sessions))

    def get_indices(sessions):
        mask = np.isin(dataset.lookup_table['session_id'], list(sessions))
        return dataset.lookup_table['global_idx'][mask]

    train_idx = get_indices(train_sessions)
    val_idx = get_indices(val_sessions)
    test_idx = get_indices(test_sessions)

    return train_idx, val_idx, test_idx

## Early stopping function

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.should_stop = False
        self.best_model_state = None

    def __call__(self, current_score, model):

        if self.best_score is None:
            self.best_score = current_score
            self.best_model_state = copy.deepcopy(model.state_dict())
            return

        improvement = (
            current_score < self.best_score - self.min_delta if self.mode == 'min'
            else current_score > self.best_score + self.min_delta
        )

        if improvement:
            self.best_score = current_score
            self.counter = 0
            self.best_model_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

    def restore_best_weights(self, model):
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)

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