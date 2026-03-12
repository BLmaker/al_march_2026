"""
Iterative Active Learning Framework for Cheminformatics Regression.

This script serves as the primary experimental pipeline used for the study. 
While the current configuration is set for the Lipophilicity (Lipo) dataset 
with hybrid embeddings, the same framework was consistently applied to 
other benchmarks, including the ESOL dataset.

Key Features:
- Warm Training: Preserving model weights across AL iterations for efficient convergence.
- Hybrid Representation: Integration of SMILES-based Transformer features and molecular descriptors.
- Uncertainty Quantification: MC Dropout-based sampling for informed query selection.
"""

import active_learning_pipeline as alp  # Updated from module_al
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import os

# --- Experimental Configuration ---
CONFIG = {
    "iteration_limit": 40,
    "max_samples": 320,  # Goal set to 320 as per study abstract
    "initial_label_count": 100,
    "query_size": 20,    
    "mc_samples": 50,
    "metadata_path": "lipo_weighted_bins.json",
    "embedding_path": "lipo_hybrid_embeddings.pt",
    "uncertainty_log": "lipo_al_uncertainty.json",
    "estimate_log": "lipo_al_estimate.json",
    "data_csv": "lipo_prepared.csv"
}

# --- Initialization ---
test_ids, labeled_ids, _ = alp.read_ids_json(CONFIG["metadata_path"])
raw_data = pd.read_csv(CONFIG["data_csv"])
test_data_subset = raw_data[raw_data["ID"].isin(test_ids)]
true_y_map = dict(zip(test_data_subset["ID"], test_data_subset["target"]))

# Clear previous logs for a fresh run
for path in [CONFIG["uncertainty_log"], CONFIG["estimate_log"]]:
    if os.path.exists(path):
        os.remove(path)

alp.record_test_estimates(
    iteration=0,
    test_ids=test_ids,
    values_dict=true_y_map,
    out_path=CONFIG["estimate_log"]
)

# Initialize JSON to iteration 0
alp.initialize_iteration_json(CONFIG["metadata_path"])

# --- Model & Optimizer Setup ---
# Architecture tailored for hybrid embeddings (Input dimension: 388)
model = alp.EmbeddingRegressor(
    input_dim=388,
    hidden_dims=(256, 128),
    dropout_p=0.2
)

optimizer = optim.AdamW(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

# --- Active Learning Loop ---
iteration_num = 0
current_label_count = CONFIG["initial_label_count"]

while current_label_count <= CONFIG["max_samples"] and iteration_num < CONFIG["iteration_limit"]:
    # 1. Synchronize Dataset Split
    test_ids, labeled_ids, unlabeled_ids = alp.read_ids_json(CONFIG["metadata_path"])
    current_label_count = len(labeled_ids)

    # 2. Fetch Embeddings
    test_emb, labeled_emb, unlabeled_emb = alp.read_embeddings_ids(
        test_ids, labeled_ids, unlabeled_ids, 
        embedding_path=CONFIG["embedding_path"]
    )

    # 3. Prepare Training Environment
    labeled_y = alp.build_labeled_y(labeled_ids=labeled_ids, csv_path=CONFIG["data_csv"])

    train_loader = DataLoader(
        alp.InMemoryEmbeddingDataset(X=labeled_emb, y=labeled_y),
        batch_size=32, shuffle=True
    )

    print(f"\n[Iteration {iteration_num + 1}] Training on {current_label_count} samples...")

    # 4. Warm Training Phase
    model.train()
    for epoch in range(100):
        total_loss = 0.0
        for X, y in train_loader:
            optimizer.zero_grad()
            y_pred = model(X)
            loss = criterion(y_pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if epoch % 50 == 0:
            print(f"Epoch {epoch:03d} | Avg MSE Loss: {total_loss/len(train_loader):.4f}")

    # 5. Inference & Evaluation
    model.eval()
    test_loader = DataLoader(
        alp.TestEmbeddingDataset(embedding_path=CONFIG["embedding_path"], ids=test_ids),
        batch_size=64, shuffle=False
    )

    test_preds = {}
    with torch.no_grad():
        for ids, X in test_loader:
            y_hat = model(X)
            for i, pred in zip(ids, y_hat):
                test_preds[int(i)] = float(pred)

    alp.record_test_estimates(
        iteration=iteration_num + 1,
        test_ids=test_ids,
        values_dict=test_preds,
        out_path=CONFIG["estimate_log"]
    )

    # 6. Uncertainty-Driven Sample Selection (MC Dropout)
    unlabeled_loader = DataLoader(
        alp.UnlabeledEmbeddingDataset(embedding_path=CONFIG["embedding_path"], ids=unlabeled_ids),
        batch_size=64, shuffle=False
    )

    unlabeled_mc_stats = alp.mc_dropout_unlabeled(model, unlabeled_loader, T=CONFIG["mc_samples"])

    # Rank by Uncertainty (Standard Deviation)
    sorted_items = sorted(unlabeled_mc_stats.items(), key=lambda x: x[1]["std"], reverse=True)
    selected_ids = [item[0] for item in sorted_items[:CONFIG["query_size"]]]

    # Log uncertainty results
    alp.record_selected_uncertainty(
        iteration=iteration_num + 1,
        selected_ids=selected_ids,
        uncertainty_dict=unlabeled_mc_stats,
        top_k=CONFIG["query_size"],
        out_path=CONFIG["uncertainty_log"]
    )

    # 7. Update Metadata for next iteration
    alp.update_json_with_selected_ids(selected_ids, CONFIG["metadata_path"])
    iteration_num += 1

print("\nActive Learning process finalized. Target sample size achieved.")