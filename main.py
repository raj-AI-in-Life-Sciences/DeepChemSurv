import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest

from src.featurizer import MoleculeFeaturizer
from src.models import DeepSurvNet, DeepSurvLoss
from src.evaluation import (
    compute_cindex,
    compute_brier_score,
    plot_survival_curves,
    plot_model_comparison,
)

np.random.seed(42)
torch.manual_seed(42)


# ==========================================
# SYNTHETIC DATA GENERATOR
# ==========================================
def generate_synthetic_pipeline_data(n_samples=500):
    """Synthetic molecular + clinical survival dataset for pipeline validation."""
    mock_smiles = [
        "CC1=C(C=C(C=C1)NC2=NC=CC(=N2)C3=CN=CC=C3)NC(=O)C4=CC(=C(C=C4)CN5CCN(CC5)C)C(F)(F)F",
        "CN1CCN(CC1)CC2=CC=C(C=C2)C(=O)NC3=CC(=C(C=C3)C)C4=NC5=C(C=C4)C=NN5",
        "CC1=C(C(=CC=C1)F)NC2=C3C(=NC=N2)C=C(C=C3)OCC4CCN(CC4)C",
        "CN(C)CC=CC(=O)NC1=C(C=C2C(=C1)C(=NC=N2)NC3=CC(=C(C=C3)F)Cl)O[C@H]4CCOC4",
    ] * (n_samples // 4 + 1)
    mock_smiles = mock_smiles[:n_samples]

    return pd.DataFrame({
        'SMILES':           mock_smiles,
        'Biomarker_EGFR':   np.random.normal(loc=2.5, scale=1.0, size=n_samples),
        'Biomarker_TP53':   np.random.normal(loc=0.5, scale=0.5, size=n_samples),
        'Time':             np.random.exponential(scale=365, size=n_samples),
        'Event':            np.random.binomial(1, 0.75, size=n_samples),
    })


# ==========================================
# PIPELINE ORCHESTRATION
# ==========================================
def main():
    print("Initializing DeepChemSurv Engine...")
    raw_data = generate_synthetic_pipeline_data(n_samples=600)

    # Cheminformatics featurization
    featurizer = MoleculeFeaturizer()
    mol_features, valid_idx = featurizer.fit_transform(raw_data['SMILES'].tolist())

    processed_df = raw_data.iloc[valid_idx].reset_index(drop=True)
    X = pd.concat([mol_features, processed_df[['Biomarker_EGFR', 'Biomarker_TP53']]], axis=1)

    y_structured = np.array(
        list(zip(processed_df['Event'].astype(bool), processed_df['Time'])),
        dtype=[('Status', '?'), ('Survival_in_days', '<f8')],
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_structured, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # ==========================================
    # MODEL A: RANDOM SURVIVAL FOREST (RSF)
    # ==========================================
    print("Training Ensemble Random Survival Forest...")
    rsf = RandomSurvivalForest(
        n_estimators=100, min_samples_split=10,
        min_samples_leaf=5, n_jobs=-1, random_state=42,
    )
    rsf.fit(X_train, y_train)
    rsf_cindex = rsf.score(X_test, y_test)
    print(f"  RSF Concordance Index: {rsf_cindex:.4f}")

    # ==========================================
    # MODEL B: DEEPSURV (PyTorch)
    # ==========================================
    print("Training DeepSurv Neural Engine...")
    X_train_t      = torch.tensor(X_train_scaled, dtype=torch.float32)
    times_train_t  = torch.tensor(y_train['Survival_in_days'].copy(), dtype=torch.float32)
    events_train_t = torch.tensor(y_train['Status'].copy(), dtype=torch.float32)

    model     = DeepSurvNet(input_dim=X_train_t.shape[1])
    criterion = DeepSurvLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

    model.train()
    for epoch in range(150):
        optimizer.zero_grad()
        risk_scores = model(X_train_t).squeeze()
        loss = criterion(risk_scores, times_train_t, events_train_t)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}/150 | Neg. Partial Log-Likelihood: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        X_test_t        = torch.tensor(X_test_scaled, dtype=torch.float32)
        predicted_risks = model(X_test_t).squeeze().numpy()

    ds_cindex = compute_cindex(y_test['Status'], y_test['Survival_in_days'], predicted_risks)
    print(f"  DeepSurv Concordance Index: {ds_cindex:.4f}")

    # ==========================================
    # TIME-DEPENDENT EVALUATION
    # ==========================================
    print("\nEvaluating time-dependent discrimination metrics...")
    lower, upper = np.percentile(y_train['Survival_in_days'], [25, 75])
    eval_times = np.arange(int(lower), int(upper), step=10)

    rsf_surv_funcs  = rsf.predict_survival_function(X_test)
    rsf_surv_matrix = np.vstack([fn(eval_times) for fn in rsf_surv_funcs])

    rsf_brier = compute_brier_score(y_train, y_test, rsf_surv_matrix, eval_times)
    print(f"  Integrated Brier Score (RSF): {rsf_brier:.4f}")

    # Plots saved to disk
    plot_model_comparison({"RSF": rsf_cindex, "DeepSurv": ds_cindex},
                          save_path="model_comparison.png")
    plot_survival_curves(rsf_surv_funcs, eval_times,
                         title="RSF Predicted Survival Curves",
                         save_path="survival_curves.png")

    print("\nDeepChemSurv pipeline completed successfully.")
    print("  Outputs: model_comparison.png, survival_curves.png")


if __name__ == "__main__":
    main()
