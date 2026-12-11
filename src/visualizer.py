from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class Visualizer:
    def __init__(self, domain_id: str, title: str):
        self.domain_id = domain_id
        self.title = title
        self.out_dir = Path("../outputs/figures") / domain_id
        self.out_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def descriptive_table(self, X: pd.DataFrame, y: pd.Series, top_k: int = 8) -> pd.DataFrame:
        """Returns the median, mean, and standard deviation of the top_k variables."""
        num_df = X.select_dtypes(include=[np.number]).copy()
        # Spearman correlation
        corr = num_df.rank().corrwith(y.rank(), method="pearson").abs().sort_values(ascending=False)
        top_cols = corr.head(top_k).index.tolist()
        return num_df[top_cols].groupby(y).agg(["median", "mean", "std"]).T.round(4)

    def plot_all(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Graph of 4 basic plots."""
        num_df = X.select_dtypes(include=[np.number]).copy()
        corr_series = num_df.rank().corrwith(y.rank(), method="pearson").dropna()
        top_corr = corr_series.reindex(corr_series.abs().sort_values(ascending=False).head(12).index)

        fig, axes = plt.subplots(2, 2, figsize=(16, 11))

        # class balance
        counts = y.value_counts().sort_index()
        labels = ["Benign (0)", "Positive / Threat (1)"]
        sns.barplot(x=labels, y=counts.values, hue=labels, palette=["#2b5c8f", "#c0392b"], legend=False, ax=axes[0, 0])
        axes[0, 0].set_title(f"Class Balance - {self.title}", fontweight="bold")
        axes[0, 0].set_ylabel("Samples")
        for p in axes[0, 0].patches:
            h = p.get_height()
            axes[0, 0].annotate(
                f"{int(h):,}\n({h / len(y) * 100:.1f}%)",
                (p.get_x() + p.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        axes[0, 0].set_ylim(0, counts.max() * 1.18)

        # top 12 Spearman correlation with Target
        bar_colors = ["#c0392b" if v > 0 else "#2b5c8f" for v in top_corr.values]
        sns.barplot(
            x=top_corr.values, y=top_corr.index, hue=top_corr.index, palette=bar_colors, legend=False, ax=axes[0, 1]
        )
        axes[0, 1].set_title("Top 12 Features Correlated with Target (Spearman)", fontweight="bold")
        axes[0, 1].set_xlabel("Spearman Correlation")

        # 3. Matriz de correlación (Heatmap) entre las Top 8 características
        top_8 = top_corr.head(8).index.tolist()
        corr_mat = num_df[top_8].corr(method="spearman")
        sns.heatmap(
            corr_mat,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
            cbar_kws={"shrink": 0.75},
            ax=axes[1, 0],
        )
        axes[1, 0].set_title("Feature Collinearity Heatmap (Top 8)", fontweight="bold")

        # logarithmic boxplot of the 3 most discriminating variables
        top_3 = top_corr.head(3).index.tolist()
        melted = num_df[top_3].copy()
        for c in top_3:
            if (melted[c].dropna() >= 0).all():
                melted[c] = np.log1p(melted[c])
        melted["Class"] = y.map({0: "Benign (0)", 1: "Positive (1)"})
        melted_long = melted.melt(id_vars="Class", var_name="Feature", value_name="log(1 + value)")

        sns.boxplot(
            data=melted_long,
            x="Feature",
            y="log(1 + value)",
            hue="Class",
            palette=["#2b5c8f", "#c0392b"],
            ax=axes[1, 1],
        )
        axes[1, 1].set_title("Log-Scaled Distribution of Top 3 Features", fontweight="bold")

        plt.tight_layout()
        plt.savefig(self.out_dir / f"{self.domain_id}_eda_panel.png", dpi=300)
        plt.show()
