"""
JSON Tree Concatenation Algorithm.
Core technical contribution of the federated framework.

Aggregates locally trained XGBoost models by directly
concatenating their JSON-serialized internal tree structures
at the Global Server, without accessing any raw client data.
"""

import copy
import json
from pathlib import Path
from typing import Dict, List

import xgboost as xgb
from loguru import logger


class JSONTreeConcatenator:
    """
    Implements the JSON Tree Concatenation Algorithm for
    horizontal Federated Learning with XGBoost.

    Theoretical basis:
        XGBoost prediction = Σ f_k(x) for all trees k.
        Concatenating tree ensembles from multiple clients
        preserves additive scoring semantics while incorporating
        fraud-discriminative patterns from all client distributions.
    """

    def __init__(self):
        # logger is the module-level loguru singleton — no handler
        # registration needed here; the server sets up handlers.
        self.logger = logger.bind(component="aggregator")

    def extract_trees(self, model_path: str) -> List[Dict]:
        """
        Extract the tree array from a serialized XGBoost JSON model.

        Args:
            model_path: Path to the client's JSON model file.

        Returns:
            List of tree dictionaries from the model's internal
            gradient booster representation.
        """
        assert Path(model_path).exists(), \
            f"Model file not found: {model_path}"

        with open(model_path, "r") as f:
            model_json = json.load(f)

        trees = (
            model_json["learner"]
            ["gradient_booster"]
            ["model"]
            ["trees"]
        )

        self.logger.info(
            f"Extracted {len(trees)} trees "
            f"from {Path(model_path).name}"
        )
        return trees

    def concatenate(
        self,
        model_paths: List[str]
    ) -> List[Dict]:
        """
        Concatenate tree arrays from multiple client models
        into a single unified tree list.

        Args:
            model_paths: Ordered list of client JSON model paths.

        Returns:
            Concatenated list of all trees with updated indices.
        """
        all_trees = []
        tree_index = 0

        for path in model_paths:
            client_trees = self.extract_trees(path)
            for tree in client_trees:
                tree_copy = copy.deepcopy(tree)
                tree_copy["id"] = tree_index
                all_trees.append(tree_copy)
                tree_index += 1

        self.logger.info(
            f"Total concatenated trees: {len(all_trees)} "
            f"(from {len(model_paths)} clients)"
        )
        return all_trees

    def build_federated_model(
        self,
        base_model_path: str,
        concatenated_trees: List[Dict],
        output_path: str
    ) -> None:
        """
        Inject the concatenated tree list into the base model's
        JSON structure and write the federated global model.

        Assumption:
            iteration_indptr is set to range(num_trees + 1), which
            assumes 1 tree per boosting iteration. This is correct
            for binary classification with num_parallel_tree=1
            (the default), as used throughout this thesis.

        Args:
            base_model_path:      Template model for JSON structure.
            concatenated_trees:   All client trees, re-indexed.
            output_path:          Destination path for the global model.
        """
        with open(base_model_path, "r") as f:
            fed_model = json.load(f)

        num_trees = len(concatenated_trees)

        # Inject concatenated trees
        (
            fed_model["learner"]
            ["gradient_booster"]
            ["model"]
            ["trees"]
        ) = concatenated_trees

        # Update num_trees metadata
        (
            fed_model["learner"]
            ["gradient_booster"]
            ["model"]
            ["gbtree_model_param"]
            ["num_trees"]
        ) = str(num_trees)

        # tree_info must have exactly num_trees entries.
        # Each entry is 0 (single output group).
        (
            fed_model["learner"]
            ["gradient_booster"]
            ["model"]
            ["tree_info"]
        ) = [0] * num_trees

        # iteration_indptr tracks cumulative tree counts.
        # Assumes 1 tree per iteration (binary classification default).
        (
            fed_model["learner"]
            ["gradient_booster"]
            ["model"]
            ["iteration_indptr"]
        ) = list(range(num_trees + 1))

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(fed_model, f, indent=2)

        self.logger.info(
            f"Federated model saved → {output_path} "
            f"({num_trees} trees total)"
        )

    def aggregate(
        self,
        client_model_paths: List[str],
        base_model_path: str,
        output_path: str
    ) -> str:
        """
        Full JSON Tree Concatenation Algorithm pipeline.

        Steps:
            1. Extract tree arrays from all client models.
            2. Concatenate into a unified tree list.
            3. Inject into base model structure.
            4. Save federated global model to output_path.

        Args:
            client_model_paths: Paths to all client model JSON files.
            base_model_path:    Template model for JSON structure.
            output_path:        Output path for federated model.

        Returns:
            Path to the saved federated global model.
        """
        self.logger.info(
            f"JSON Tree Concatenation Algorithm — "
            f"aggregating {len(client_model_paths)} client models"
        )

        concatenated_trees = self.concatenate(client_model_paths)
        self.build_federated_model(
            base_model_path=base_model_path,
            concatenated_trees=concatenated_trees,
            output_path=output_path
        )

        return output_path