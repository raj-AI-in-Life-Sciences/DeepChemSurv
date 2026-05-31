import matplotlib.pyplot as plt
from sksurv.metrics import concordance_index_censored, integrated_brier_score


def compute_cindex(event_indicator, event_time, risk_scores):
    """Harrell's C-index; higher risk_scores must indicate higher hazard."""
    return concordance_index_censored(event_indicator, event_time, risk_scores)[0]


def compute_brier_score(y_train, y_test, survival_matrix, eval_times):
    """Integrated Brier Score over eval_times grid."""
    return integrated_brier_score(y_train, y_test, survival_matrix, eval_times)


def plot_survival_curves(surv_funcs, eval_times, title="Predicted Survival Curves",
                         n_samples=10, save_path=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    for fn in surv_funcs[:n_samples]:
        ax.step(eval_times, fn(eval_times), where="post", alpha=0.7)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Survival Probability")
    ax.set_title(title)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(results: dict, save_path=None):
    """Bar chart comparing C-index across models."""
    models = list(results.keys())
    scores = [results[m] for m in models]
    colors = ["steelblue", "darkorange"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(models, scores, color=colors[:len(models)], alpha=0.85)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Concordance Index (C-Index)")
    ax.set_title("Model Comparison: C-Index")
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{score:.4f}", ha="center", va="bottom", fontsize=11)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
