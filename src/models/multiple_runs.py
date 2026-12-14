import pandas as pd
import numpy as np
import sys
import os
from tqdm import tqdm
import shutil
import yaml
import sys
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, BatchSampler, SubsetRandomSampler
from tqdm import tqdm
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, classification_report, confusion_matrix, multilabel_confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import os
import wandb
import yaml
import psutil

sys.path.append(os.path.abspath("../../src"))
import processing.save_npz_utils as snpz
import models.model_def_pretrained as model_def_pretrained
import plots.plot1D_event as plot1D
import processing.run_model_utils as rm
import models.model_def as model_def
import plots.plot2D_event as plot2D


YAML_NAMES = ["test_players_plots"]
LABLE_INDEX = 0 # 0 for first column, acceleration, 1 for second column deceleration...
def create_npz_files(yaml_name:str):
    #== Customizable parameters

    # base directory for the training dat
    base_dir = "../../data/class_train_data"
    yaml_path = os.path.join(base_dir, "cfgs_yaml", f"{yaml_name}.yaml")
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    # Create output directory if it doesn't exist
    output_dir = os.path.join(cfg["base_dir"], "npz", cfg["npz"]["target_scheme"] + f'_w{cfg["npz"]["win_size"]}' + f'_f{cfg["npz"]["win_freq"]}' + f'_up{cfg["npz"]["upsampling_freq"]}')
    os.makedirs(output_dir, exist_ok=True)

    # === Main Processing Loop ===
    # Iterate over each selected practice session

    for session in tqdm(cfg["sessions"], desc="Processing sessions"):
        #1 Load the data
        filepath = os.path.join(cfg["npz"]["event_dir"], f"merged_data_{session}.csv")

        if not os.path.exists(filepath):
            print(f"Warning: Events merged file not found for session {session} — skipping.")
            continue

        data = pd.read_csv(filepath, sep=",")
        print(data.shape)
        #2 Process the data into suitable format for training
        data_formatted = snpz.data_formatting(data)
        #3 
        snpz.save_windows(data_formatted,
                        session=session,
                        window_size=cfg["npz"]["win_size"],
                        freq_window=cfg["npz"]["win_freq"],
                        feature_cols=cfg["npz"]["feature_cols"],
                        target_cols=cfg["npz"]["target_cols"],
                        output_dir=output_dir,
                        target = cfg["npz"]["target_scheme"], 
                        upsampling=cfg["npz"]["upsampling"],
                        upsampling_freq=cfg["npz"]["upsampling_freq"],
                        cfg = cfg,
                        resample= False)

        print(f"Processing session {session} completed.")

    # Zip the directories for easier export to kaggle
    zip_filename = os.path.join(cfg["base_dir"], "npz", f"{yaml_name}")
    shutil.make_archive(output_dir, 'zip', root_dir=output_dir)

    # Print completion message
    print(f"All sessions processed and saved to {output_dir}.")
    print(snpz.get_num_events(output_dir, cfg["sessions"]))

def select_model(cfg):
    if cfg["model"]["type"] == "base_CNN":
        model = model_def.base_CNN(in_channels=cfg["model"]["in_channels"],
                            num_filters=cfg["model"]["num_filters"],
                            kernel_size=cfg["model"]["kernel_size"],
                            dropout=cfg["model"]["dropout"],
                            output_size=cfg["model"]["output_size"]
                            )
    elif cfg["model"]["type"] == "base_lstm":
        model = model_def.base_LSTM(in_channels=cfg["model"]["in_channels"],
                            num_filters=cfg["model"]["num_filters"],
                            kernel_size=cfg["model"]["kernel_size"],
                            dropout=cfg["model"]["dropout"],
                            output_size=cfg["model"]["output_size"]
                            )
    elif cfg["model"]["type"] == "advanced_CNN":
        model = model_def.AdvancedCNN(in_channels=cfg["model"]["in_channels"],
                            num_filters=cfg["model"]["num_filters"],
                            kernel_size=cfg["model"]["kernel_size"],
                            dropout=cfg["model"]["dropout"],
                            output_size=cfg["model"]["output_size"]
                            )
    elif cfg["model"]["type"] == "Transformer":
        model = model_def.HybridCNNTransformer(
                in_channels=cfg["model"]["in_channels"],
                num_filters=128,
                kernel_size=5,
                dropout=0.4,
                output_size=cfg["model"]["output_size"]
            )
    else:
            model = model_def.ResNet1D(
                in_channels=cfg["model"]["in_channels"],
                base_filters=64,
                layers=[3, 4, 23, 3],  # Equivalent to ResNet18
                dropout=0.3,
                se=True,
                output_size=cfg["model"]["output_size"]
            )
    return model
def info_to_csv(yaml_name:str, report_dict, auc, epoch):

    # Extract per-class metrics
    precision_no_event = report_dict['0']['precision']
    recall_no_event = report_dict['0']['recall']

    precision_event = report_dict['1']['precision']
    recall_event = report_dict['1']['recall']

    # Aggregate metrics
    macro_f1 = report_dict['macro avg']['f1-score']
    weighted_f1 = report_dict['weighted avg']['f1-score']

    #AUC-ROC
    metrics_row = {
        "yaml_name": yaml_name,
        "epoch": epoch + 1,
        "val_auc_roc": auc,
        "precision_no_event": precision_no_event,
        "recall_class_no_event": recall_no_event,
        "precision_event": precision_event,
        "recall_class_event": recall_event,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }

    # Define metrics CSV path
    csv_metrics_path = "validation_metrics_log.csv"

    # Append or create
    if os.path.exists(csv_metrics_path):
        existing_df = pd.read_csv(csv_metrics_path)
        existing_df = pd.concat([existing_df, pd.DataFrame([metrics_row])], ignore_index=True)
        existing_df.to_csv(csv_metrics_path, index=False)
    else:
        pd.DataFrame([metrics_row]).to_csv(csv_metrics_path, index=False)
def train_loop(cfg,device, train_loader, val_loader, model,early_stopper, yaml_name):

    lable_index = LABLE_INDEX
    if cfg["loss"]["type"] == "BCEWithLogitsLoss":
        if cfg["loss"]["use_weight"]:
            pos_weight = torch.tensor([cfg["loss"]["weight"]]).to(device)  # weight_value > 1
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            criterion = nn.BCEWithLogitsLoss()

    history = {'train_loss': [], 'val_loss': []}
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train_params"]["learning_rate"])

    # Track the RAM usage
    p = psutil.Process(os.getpid())

    # Training loop
    for epoch in range(cfg["train_params"]["epochs"]):
        print(f"\n🔁 Epoch {epoch + 1}/{cfg['train_params']['epochs']}")

        # ======== TRAINING ========
        model.train()
        running_train_loss = 0.0

        for inputs, labels, _ in tqdm(train_loader, total=len(train_loader), desc="Training"):
            inputs = inputs.to(device)
            labels = labels[:, lable_index].to(device)   # One label per 100-sample chunk
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.squeeze(), labels)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()

        train_loss = running_train_loss / len(train_loader)

        # ======== VALIDATION ========
        model.eval()
        running_val_loss = 0.0
        all_probs = []
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for inputs, labels, _ in tqdm(val_loader, total=len(val_loader), desc="Validation"):
                inputs = inputs.to(device)
                labels = labels[:, lable_index].to(device).float()   # [B]

                outputs = model(inputs)
                loss = criterion(outputs.squeeze(), labels)

                running_val_loss += loss.item()

                probs = torch.sigmoid(outputs.squeeze()).cpu().numpy()
                preds = (probs > 0.5).astype(int)
                targets = labels.cpu().numpy()

                all_probs.extend(probs)
                all_preds.extend(preds)
                all_targets.extend(targets)

        val_loss = running_val_loss / len(val_loader)

        ## ===== METRICS =====
        # Logging
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        wandb.log({
        "train_loss": train_loss,
        "val_loss": val_loss,
        "epoch": epoch + 1
        })

        # Classification report
        report_dict = classification_report(all_targets, all_preds, labels=[0, 1], digits=4, output_dict=True)
        
        # Extract per-class metrics
        precision_no_event = report_dict['0']['precision']
        recall_no_event = report_dict['0']['recall']

        precision_event = report_dict['1']['precision']
        recall_event = report_dict['1']['recall']

        # Aggregate metrics
        macro_f1 = report_dict['macro avg']['f1-score']
        weighted_f1 = report_dict['weighted avg']['f1-score']

        #AUC-ROC
        auc = roc_auc_score(all_targets, all_probs)
        info_to_csv(yaml_name, report_dict, auc, epoch)
        # Log all metrics consistently
        # wandb.log({
        #     "class_reports/val_cr_epoch_{epoch+1}": wandb.Html(f"<pre>{classification_report(all_targets, all_preds, labels=[0, 1], digits=4)}</pre>"),
        #     "val_auc_roc": auc,
        #     "precision_no_event": precision_no_event,
        #     "recall_class_no_event": recall_no_event,
        #     "precision_event": precision_event,
        #     "recall_class_event": recall_event,
        #     "macro_f1": macro_f1,
        #     "weighted_f1": weighted_f1,
        #     "epoch": epoch + 1
        # })

        early_stopper(macro_f1)

        if early_stopper.should_stop:
            print(f"🛑 Early stopping triggered at epoch {epoch+1}")
            break

        print(f"📉 Epoch {epoch+1}: Train Loss = {train_loss:.4f} | Val Loss = {val_loss:.4f}")
        print(f"[Worker PID {os.getpid()}] RAM: {p.memory_info().rss / 1024**2:.2f} MB")
def test_loop(model, test_loader, device, criterion, lable_index,yaml_name):
    # ======== TESTING ========
    model.eval()
    all_probs = []
    all_preds = []
    all_targets = []
    all_indices = []
    test_loss = 0.0


    with torch.no_grad():
        for inputs, labels, batch_idx in tqdm(test_loader, desc="Testing"):
            inputs = inputs.to(device)
            labels = labels[:, lable_index].to(device).float()

            outputs = model(inputs).squeeze()
            loss = criterion(outputs, labels)

            test_loss += loss.item()

            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            targets = labels.cpu().numpy()

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(targets)
            all_indices.extend(batch_idx)

    # Average test loss
    test_loss /= len(test_loader)
    wandb.log({"test_loss": test_loss})
    print(f"\n🧪 Test Loss: {test_loss:.4f}")

    # ======== TEST CLASSIFICATION METRICS ========

    # Confusion matrix
    cm = confusion_matrix(all_targets, all_preds)
    cm_df = pd.DataFrame(cm, index=["Actual_0", "Actual_1"], columns=["Pred_0", "Pred_1"])

    # AUC-ROC
    auc = roc_auc_score(all_targets, all_probs)

    # Classification report
    report_dict = classification_report(all_targets, all_preds, labels=[0, 1], digits=4, output_dict=True)

    # Extract per-class metrics
    precision_no_event = report_dict['0']['precision']
    recall_no_event = report_dict['0']['recall']

    precision_event = report_dict['1']['precision']
    recall_event = report_dict['1']['recall']

    # Aggregate metrics
    macro_f1 = report_dict['macro avg']['f1-score']
    weighted_f1 = report_dict['weighted avg']['f1-score']
    info_to_csv(yaml_name, report_dict, auc, -2)
    # Log all test metrics consistently
    # wandb.log({
    #     "test_auc_roc": auc,
    #     "conf_matrix/test_cm": wandb.Html(cm_df.to_html()),
    #     "class_reports/test_cr": wandb.Html(f"<pre>{classification_report(all_targets, all_preds, labels=[0, 1], digits=4)}</pre>"),
    #     "test_precision_no_event": precision_no_event,
    #     "test_recall_class_no_event": recall_no_event,
    #     "test_precision_event": precision_event,
    #     "test_recall_class_event": recall_event,
    #     "test_macro_f1": macro_f1,
    #     "test_weighted_f1": weighted_f1,
    # })
def train_model(yaml_name:str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    base_dir = "../../data/class_train_data"
    npz_dir = os.path.join(base_dir, "npz")

    ###=== Load YAML file

    # Choose the YAML configuration file and load it
    yaml_path = os.path.join(base_dir,f"cfgs_yaml/{yaml_name}.yaml")
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg["train_split"]["standardize"] = False
    npz_path = os.path.join(
        npz_dir,
        f"{cfg['npz']['target_scheme']}_w{cfg['npz']['win_size']}_f{cfg['npz']['win_freq']}_up{cfg['npz']['upsampling_freq']}"
    )

    dataset = rm.IMUPlayerDataset(npz_path, cfg["run_name"], cfg["sessions"], lookup_dir=None, max_cache_size=30)

    train_idx, val_idx, test_idx = rm.get_split(dataset, split = cfg["train_split"]["type"], session=cfg["train_split"]["test_sess"],cfg = cfg)

    # Get standardized dataset
    if cfg["train_split"]["standardize"]:
        # Get mean and std from the training dataset for standardization
        mean, std = dataset.compute_mean_std(train_idx)
        
        dataset.mean = mean 
        dataset.std = std

        dataset.standardize = cfg["train_split"]["standardize"]
        
    # Define random batch samplers
    train_sampler = rm.GroupedSampler(
        dataset=dataset, subset_indices=train_idx, batch_size=cfg["train_params"]["batch_size"], num_files_per_group=cfg["train_params"]["num_files_per_group"], batches_per_group=500000
        )
    val_sampler = rm.GroupedSampler(
        dataset=dataset, subset_indices=val_idx, batch_size=cfg["train_params"]["batch_size"], num_files_per_group=cfg["train_params"]["num_files_per_group"], batches_per_group=500000, shuffle=False
        )
    test_sampler = rm.GroupedSampler(
        dataset=dataset, subset_indices=test_idx, batch_size=cfg["train_params"]["batch_size"], num_files_per_group=cfg["train_params"]["num_files_per_group"], batches_per_group=500000, shuffle=False
        )
    test_sampler  = BatchSampler(SubsetRandomSampler(test_idx), batch_size=cfg["train_params"]["batch_size"], drop_last=False)

    # Create dataloaders
    workers = 0

    train_loader = DataLoader(dataset, batch_sampler=train_sampler, num_workers=workers, pin_memory=True)
    val_loader   = DataLoader(dataset, batch_sampler=val_sampler, num_workers=workers, pin_memory=True, shuffle=False)
    test_loader  = DataLoader(dataset, batch_sampler=test_sampler, num_workers=workers, pin_memory=True, shuffle=False)
    model = select_model(cfg)
    model = model.to(device)

    # Instantiate Early stopper
    early_stopper = rm.EarlyStopping(patience=cfg["train_params"]["patience"], min_delta=cfg["train_params"]["min_delta"], mode='max')
    train_loop(cfg, device, train_loader, val_loader, model, early_stopper, yaml_name)
    test_loop(model, test_loader, device, nn.BCEWithLogitsLoss(), LABLE_INDEX, yaml_name)

def pipeline():
    for yaml_name in YAML_NAMES:
        print(f"Processing YAML: {yaml_name}")
        create_npz_files(yaml_name)
        # Initialize Weights & Biases
        train_model(yaml_name)
if __name__ == "__main__":
    pipeline()