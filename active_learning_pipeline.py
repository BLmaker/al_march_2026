import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import pandas as pd
import random
from pathlib import Path
from copy import deepcopy
from torch.utils.data import Dataset, DataLoader

# --- 1. Dataset Classes ---

class InMemoryEmbeddingDataset(Dataset):
    """Dataset for handling pre-loaded embeddings in memory."""
    def __init__(self, X, y):
        self.X = torch.stack(X) if isinstance(X, list) else X
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class UnlabeledEmbeddingDataset(Dataset):
    """Dataset for the unlabeled pool, returning IDs for tracking."""
    def __init__(self, embedding_path, ids):
        self.embeddings = torch.load(embedding_path)
        self.ids = ids
        self.X = torch.stack([self.embeddings[i] for i in ids])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return self.ids[idx], self.X[idx]

class TestEmbeddingDataset(Dataset):
    """Dataset for evaluation on the fixed test set."""
    def __init__(self, embedding_path, ids):
        self.embeddings = torch.load(embedding_path)
        self.ids = ids
        self.X = torch.stack([self.embeddings[i] for i in ids])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return self.ids[idx], self.X[idx]

# --- 2. Model Architecture ---

class EmbeddingRegressor(nn.Module):
    """
    MLP-based Regressor for Hybrid Embeddings.
    Uses MC Dropout for uncertainty quantification.
    """
    def __init__(self, input_dim=388, hidden_dims=(256, 128), dropout_p=0.2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dims[0])
        self.ln1 = nn.LayerNorm(hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.ln2 = nn.LayerNorm(hidden_dims[1])
        self.out = nn.Linear(hidden_dims[1], 1)
        self.dropout_p = dropout_p

    def forward(self, x):
        x = F.relu(self.ln1(self.fc1(x)))
        # Keep dropout active during inference for MC sampling
        x = F.dropout(x, p=self.dropout_p, training=True) 
        x = F.relu(self.ln2(self.fc2(x)))
        x = F.dropout(x, p=self.dropout_p, training=True)
        return self.out(x).squeeze(-1)

# --- 3. Core Active Learning Logic ---

def mc_dropout_unlabeled(model, loader, T=50):
    """
    Performs Monte Carlo Dropout to estimate predictive uncertainty.
    Returns: dict[ID] = {"mean": float, "std": float}
    """
    model.eval()
    preds = {}
    with torch.no_grad():
        for _ in range(T):
            for ids, X in loader:
                y_hat = model(X)
                for i, pred in zip(ids, y_hat):
                    preds.setdefault(int(i), []).append(float(pred))

    results = {}
    for i, values in preds.items():
        arr = torch.tensor(values)
        results[i] = {"mean": float(arr.mean()), "std": float(arr.std())}
    return results

# --- 4. Data & Metadata Management ---

def read_ids_json(json_filename):
    """Retrieves the latest iteration's split from metadata."""
    with open(json_filename, "r") as f:
        data = json.load(f)
    last_iter_key = max(data.keys(), key=lambda x: int(x.split("_")[1]))
    split = data[last_iter_key]["split"]
    return list(split["test"]), list(split["labeled"]), list(split["unlabeled"])

def update_json_with_selected_ids(selected_ids, json_path):
    """Moves selected samples from unlabeled to labeled pool for the next iteration."""
    with open(json_path, "r") as f:
        data = json.load(f)
    last_key = sorted(data.keys(), key=lambda x: int(x.split("_")[1]))[-1]
    last_split = data[last_key]["split"]

    new_labeled = list(last_split["labeled"]) + selected_ids
    new_unlabeled = [i for i in last_split["unlabeled"] if i not in selected_ids]
    
    new_iter = f"iteration_{int(last_key.split('_')[1]) + 1}"
    data[new_iter] = {
        "split": {"test": last_split["test"], "labeled": new_labeled, "unlabeled": new_unlabeled},
        "excluded_scaffold_groups": deepcopy(data[last_key].get("excluded_scaffold_groups", [])),
        "test_scaffold_groups": deepcopy(data[last_key].get("test_scaffold_groups", []))
    }
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    return data

def build_labeled_y(labeled_ids, csv_path, id_col="ID", target_col="target"):
    """Aligns targets with the specific order of labeled IDs."""
    df = pd.read_csv(csv_path)
    id_to_target = dict(zip(df[id_col], df[target_col]))
    y = [id_to_target[i] for i in labeled_ids]
    return torch.tensor(y, dtype=torch.float32)

def read_embeddings_ids(test_ids, labeled_ids, unlabeled_ids, embedding_path):
    """Splits full embedding set into respective pools."""
    all_emb = torch.load(embedding_path)
    return ([all_emb[i] for i in test_ids], 
            [all_emb[i] for i in labeled_ids], 
            [all_emb[i] for i in unlabeled_ids])

def record_test_estimates(iteration, test_ids, values_dict, out_path):
    """Logs model predictions for each iteration for RMSE/R2 analysis."""
    iter_record = {int(i): float(values_dict[i]) for i in test_ids if i in values_dict}
    out_path = Path(out_path)
    records = json.load(open(out_path, "r")) if out_path.exists() else {}
    records[f"iteration_{iteration}"] = iter_record
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)

def record_selected_uncertainty(iteration, selected_ids, uncertainty_dict, out_path, top_k=20):
    """Logs uncertainty values of the selected samples."""
    iter_record = {int(i): float(uncertainty_dict[i]["std"]) for i in selected_ids[:top_k]}
    out_path = Path(out_path)
    records = json.load(open(out_path, "r")) if out_path.exists() else {}
    records[f"iteration_{iteration}"] = iter_record
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)

def initialize_iteration_json(json_path):
    """Resets the metadata to iteration_0 for a new experiment run."""
    with open(json_path, "r") as f:
        data = json.load(f)
    cleaned = {"iteration_0": data["iteration_0"]}
    with open(json_path, "w") as f:
        json.dump(cleaned, f, indent=2)