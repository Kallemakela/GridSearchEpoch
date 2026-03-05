from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from GridSearchEpoch import GridSearchEpochCV


class EpochMLP(nn.Module):
    def __init__(self, width=32, weight_decay=0.0, learning_rate=0.01, epochs=30):
        super().__init__()
        self.width = width
        self.weight_decay = weight_decay
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.fc1 = nn.Linear(2, width)
        self.fc2 = nn.Linear(width, 2)

    def forward(self, X):
        X = torch.relu(self.fc1(X))
        return self.fc2(X)

    def fit(self, X, y, X_val, y_val):
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.long)
        self.fc1 = nn.Linear(2, self.width)
        self.fc2 = nn.Linear(self.width, 2)

        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        loss_fn = nn.CrossEntropyLoss()
        self.val_scores_ = []
        self.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits = self(X_t)
            loss = loss_fn(logits, y_t)
            loss.backward()
            optimizer.step()

            self.eval()
            with torch.no_grad():
                pred = self(X_val_t).argmax(dim=1)
                acc = (pred == y_val_t).float().mean().item()
            self.val_scores_.append(float(acc))
            self.train()
        return self

    def get_val_scores(self):
        return self.val_scores_

    def predict(self, X):
        X_t = torch.tensor(X, dtype=torch.float32)
        self.eval()
        with torch.no_grad():
            return self(X_t).argmax(dim=1).cpu().numpy()


def plot_mean_scores(cv_results, output_path="moons_cv_scores.png"):
    grouped = {}
    for params, score in zip(cv_results["params"], cv_results["mean_test_score"]):
        base = {k: v for k, v in params.items() if k != "epoch"}
        key = tuple(sorted(base.items()))
        grouped.setdefault(key, []).append(float(score))

    plt.figure(figsize=(8, 5))
    for key, scores in grouped.items():
        label = ", ".join(f"{k}={v}" for k, v in key)
        plt.plot(range(len(scores)), scores, label=label)
    plt.xlabel("epoch")
    plt.ylabel("mean CV score")
    plt.title("Mean validation score per epoch")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def main():
    torch.manual_seed(0)
    X, y = make_moons(n_samples=1200, noise=0.25, random_state=0)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0, stratify=y
    )
    splits = StratifiedKFold(n_splits=10, shuffle=True, random_state=0).split(X_train, y_train)

    search = GridSearchEpochCV(
        estimator=EpochMLP(),
        param_grid={
            "width": [16, 32, 64],
            "learning_rate": [1e-2],
        },
    )
    search.fit(X_train, y_train, splits=splits)
    test_acc = accuracy_score(y_test, search.predict(X_test))
    plot_path = plot_mean_scores(search.cv_results_)

    print("best_params:", search.best_params_)
    print("best_score_cv:", round(search.best_score_, 4))
    print("test_acc:", round(float(test_acc), 4))
    print("plot:", plot_path)


if __name__ == "__main__":
    main()
