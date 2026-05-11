"""Evaluate the 10-class model after merging visually similar shot classes."""
from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, classification_report

from phase3_model.evaluate import main as run_evaluation

GROUPS = {
    "cover": "cut_drive",
    "square_cut": "cut_drive",
    "late_cut": "cut_drive",
    "straight": "straight",
    "defense": "defense",
    "flick": "flick",
    "lofted": "lofted",
    "hook": "pull_hook",
    "pull": "pull_hook",
    "sweep": "sweep",
}


def main():
    y_true, y_pred, class_names, probs = run_evaluation()

    group_names = sorted(set(GROUPS.values()))
    group_to_idx = {name: idx for idx, name in enumerate(group_names)}
    class_to_group_idx = np.array([group_to_idx[GROUPS[name]] for name in class_names])

    grouped_true = class_to_group_idx[y_true]

    grouped_probs = np.zeros((len(probs), len(group_names)), dtype=np.float32)
    members = defaultdict(list)
    for class_idx, group_idx in enumerate(class_to_group_idx):
        members[group_idx].append(class_idx)
    for group_idx, class_indices in members.items():
        grouped_probs[:, group_idx] = probs[:, class_indices].sum(axis=1)

    grouped_pred = grouped_probs.argmax(axis=1)
    print("\nGrouped-class evaluation")
    print(f"Accuracy: {accuracy_score(grouped_true, grouped_pred):.4f}\n")
    print(classification_report(
        grouped_true,
        grouped_pred,
        target_names=group_names,
        digits=4,
        zero_division=0,
    ))


if __name__ == "__main__":
    main()
