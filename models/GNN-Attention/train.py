"""Train a bond-aware graph-attention regressor for EGFR pIC50."""

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.common import (  # noqa: E402
    REPOSITORY_ROOT,
    create_versioned_artifact_dir,
    describe_model_architecture,
    dataset_metadata,
    load_data,
    load_dataset_splits,
    regression_metrics,
    save_feature_importance_artifacts,
    write_run_metrics,
)

ATOM_FEATURES = 40
BOND_FEATURES = 7
HIDDEN_SIZE = 128
ATTENTION_HEADS = 4


class MolecularGraphDataset(Dataset):
    def __init__(self, data) -> None:
        self.labels = data["pIC50"].to_numpy(dtype=np.float32)
        self.graphs: list[dict[str, np.ndarray]] = []
        for row_number, row in enumerate(
            data[["gnn_atom_features", "gnn_edge_index", "gnn_bond_features"]]
            .itertuples(index=False, name=None),
            start=1,
        ):
            try:
                atom_features, edge_index, bond_features = (
                    json.loads(encoded) for encoded in row
                )
            except (TypeError, json.JSONDecodeError) as error:
                raise ValueError(f"Invalid graph JSON in row {row_number}") from error

            atoms = np.asarray(atom_features, dtype=np.float32)
            edges = np.asarray(edge_index, dtype=np.int64)
            bonds = np.asarray(bond_features, dtype=np.float32)
            if atoms.ndim != 2 or atoms.shape[1] != ATOM_FEATURES or atoms.shape[0] == 0:
                raise ValueError(
                    f"gnn_atom_features in row {row_number} must have shape [N, 40]"
                )
            if edges.size == 0:
                edges = np.empty((2, 0), dtype=np.int64)
            if edges.ndim != 2 or edges.shape[0] != 2:
                raise ValueError(
                    f"gnn_edge_index in row {row_number} must have shape [2, E]"
                )
            if bonds.size == 0:
                bonds = np.empty((0, BOND_FEATURES), dtype=np.float32)
            if bonds.shape != (edges.shape[1], BOND_FEATURES):
                raise ValueError(
                    f"gnn_bond_features in row {row_number} must have shape [E, 7]"
                )
            if edges.size and (edges.min() < 0 or edges.max() >= atoms.shape[0]):
                raise ValueError(f"Out-of-range atom index in row {row_number}")
            self.graphs.append(
                {"atoms": atoms, "edges": edges, "bonds": bonds}
            )

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, index: int) -> tuple[dict[str, np.ndarray], np.float32]:
        return self.graphs[index], self.labels[index]


def collate_graphs(
    examples: list[tuple[dict[str, np.ndarray], np.float32]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    node_arrays = []
    edge_arrays = []
    bond_arrays = []
    graph_assignments = []
    labels = []
    offset = 0
    for graph_number, (graph, label) in enumerate(examples):
        atom_features = graph["atoms"]
        edges = graph["edges"]
        node_arrays.append(atom_features)
        if edges.shape[1]:
            edge_arrays.append(edges + offset)
            bond_arrays.append(graph["bonds"])
        graph_assignments.append(
            np.full(atom_features.shape[0], graph_number, dtype=np.int64)
        )
        labels.append(label)
        offset += atom_features.shape[0]

    all_edges = (
        np.concatenate(edge_arrays, axis=1)
        if edge_arrays
        else np.empty((2, 0), dtype=np.int64)
    )
    all_bonds = (
        np.concatenate(bond_arrays, axis=0)
        if bond_arrays
        else np.empty((0, BOND_FEATURES), dtype=np.float32)
    )
    return (
        torch.from_numpy(np.concatenate(node_arrays, axis=0)),
        torch.from_numpy(all_edges),
        torch.from_numpy(all_bonds),
        torch.from_numpy(np.concatenate(graph_assignments)),
        torch.tensor(labels, dtype=torch.float32),
    )


class BondAttentionLayer(nn.Module):
    """Multi-head attention that weights neighboring atoms using bond features."""

    def __init__(self, hidden_size: int, heads: int) -> None:
        super().__init__()
        if hidden_size % heads:
            raise ValueError("hidden_size must be divisible by the number of heads")
        self.heads = heads
        self.head_size = hidden_size // heads
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.value = nn.Linear(hidden_size, hidden_size, bias=False)
        self.edge_key = nn.Linear(BOND_FEATURES, hidden_size, bias=False)
        self.edge_value = nn.Linear(BOND_FEATURES, hidden_size, bias=False)
        self.output = nn.Linear(hidden_size, hidden_size)
        self.attention_norm = nn.LayerNorm(hidden_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        self.feed_forward_norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        bond_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_with_attention(nodes, edge_index, bond_features)[0]

    def forward_with_attention(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        bond_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return updated atom states and per-edge weights for each head."""
        node_count = nodes.shape[0]
        if edge_index.shape[1] == 0:
            aggregate = torch.zeros_like(nodes)
            weights = nodes.new_empty((0, self.heads))
        else:
            source, destination = edge_index
            query = self.query(nodes).view(node_count, self.heads, self.head_size)
            key = self.key(nodes).view(node_count, self.heads, self.head_size)
            value = self.value(nodes).view(node_count, self.heads, self.head_size)
            edge_key = self.edge_key(bond_features).view(
                -1, self.heads, self.head_size
            )
            edge_value = self.edge_value(bond_features).view(
                -1, self.heads, self.head_size
            )
            scores = (
                query[destination] * (key[source] + edge_key)
            ).sum(dim=-1) / math.sqrt(self.head_size)

            destination_max = torch.full(
                (node_count, self.heads),
                torch.finfo(scores.dtype).min,
                dtype=scores.dtype,
                device=scores.device,
            )
            destination_max.scatter_reduce_(
                0,
                destination[:, None].expand_as(scores),
                scores,
                reduce="amax",
                include_self=True,
            )
            weights = torch.exp(scores - destination_max[destination])
            normalizer = torch.zeros_like(destination_max)
            normalizer.index_add_(0, destination, weights)
            weights = weights / normalizer[destination].clamp_min(1e-12)
            messages = (value[source] + edge_value) * weights.unsqueeze(-1)
            aggregate_heads = torch.zeros(
                (node_count, self.heads, self.head_size),
                dtype=nodes.dtype,
                device=nodes.device,
            )
            aggregate_heads.index_add_(0, destination, messages)
            aggregate = self.output(aggregate_heads.reshape(node_count, -1))

        nodes = self.attention_norm(nodes + aggregate)
        nodes = self.feed_forward_norm(nodes + self.feed_forward(nodes))
        return nodes, weights


class MolecularGraphAttention(nn.Module):
    def __init__(self, hidden_size: int = HIDDEN_SIZE, layers: int = 3) -> None:
        super().__init__()
        self.atom_encoder = nn.Linear(ATOM_FEATURES, hidden_size)
        self.layers = nn.ModuleList(
            BondAttentionLayer(hidden_size, ATTENTION_HEADS) for _ in range(layers)
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 1),
        )

    def forward(
        self,
        atom_features: torch.Tensor,
        edge_index: torch.Tensor,
        bond_features: torch.Tensor,
        graph_index: torch.Tensor,
        graph_count: int,
    ) -> torch.Tensor:
        predictions, _ = self.forward_with_attention(
            atom_features, edge_index, bond_features, graph_index, graph_count
        )
        return predictions

    def forward_with_attention(
        self,
        atom_features: torch.Tensor,
        edge_index: torch.Tensor,
        bond_features: torch.Tensor,
        graph_index: torch.Tensor,
        graph_count: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return graph predictions and per-layer directed-edge attention."""
        nodes = self.atom_encoder(atom_features)
        attention_weights = []
        for layer in self.layers:
            nodes, layer_weights = layer.forward_with_attention(
                nodes, edge_index, bond_features
            )
            attention_weights.append(layer_weights)

        graph_sum = torch.zeros(
            (graph_count, nodes.shape[1]), dtype=nodes.dtype, device=nodes.device
        )
        graph_sum.index_add_(0, graph_index, nodes)
        graph_size = torch.zeros(
            graph_count, dtype=nodes.dtype, device=nodes.device
        )
        graph_size.index_add_(
            0, graph_index, torch.ones_like(graph_index, dtype=nodes.dtype)
        )
        graph_mean = graph_sum / graph_size.clamp_min(1).unsqueeze(1)

        graph_max = torch.full_like(graph_sum, torch.finfo(nodes.dtype).min)
        graph_max.scatter_reduce_(
            0,
            graph_index[:, None].expand_as(nodes),
            nodes,
            reduce="amax",
            include_self=True,
        )
        predictions = self.regressor(
            torch.cat((graph_mean, graph_max), dim=1)
        ).squeeze(-1)
        return predictions, attention_weights


def _loader(
    dataset: MolecularGraphDataset,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    generator: Optional[torch.Generator] = None,
) -> DataLoader:
    return DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=collate_graphs,
    )


def _predict(
    model: nn.Module,
    dataset: MolecularGraphDataset,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.no_grad():
        for atoms, edges, bonds, graph_index, batch_labels in _loader(
            dataset, indices, batch_size, shuffle=False
        ):
            atoms, edges = atoms.to(device), edges.to(device)
            bonds, graph_index = bonds.to(device), graph_index.to(device)
            predictions.append(
                model(atoms, edges, bonds, graph_index, len(batch_labels))
                .cpu()
                .numpy()
            )
    return np.concatenate(predictions)


def _feature_importance(
    model: nn.Module,
    dataset: MolecularGraphDataset,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
    atom_feature_names: list[str],
) -> list[tuple[str, float]]:
    model.eval()
    totals = torch.zeros(ATOM_FEATURES + BOND_FEATURES, dtype=torch.float64)
    example_count = 0
    with torch.enable_grad():
        for atoms, edges, bonds, graph_index, batch_labels in _loader(
            dataset, indices, batch_size, shuffle=False
        ):
            atoms = atoms.to(device).requires_grad_()
            edges = edges.to(device)
            bonds = bonds.to(device).requires_grad_()
            graph_index = graph_index.to(device)
            predictions = model(atoms, edges, bonds, graph_index, len(batch_labels))
            atom_gradient, bond_gradient = torch.autograd.grad(
                predictions.sum(),
                (atoms, bonds),
                allow_unused=True,
            )
            if atom_gradient is None:
                raise RuntimeError("Graph predictions are not connected to atom features")
            atom_attributions = (atoms * atom_gradient).abs().detach()
            graph_count = len(batch_labels)
            atom_sums = torch.zeros(
                (graph_count, ATOM_FEATURES), device=device
            )
            atom_counts = torch.zeros(graph_count, device=device)
            atom_sums.index_add_(0, graph_index, atom_attributions)
            atom_counts.index_add_(
                0, graph_index, torch.ones_like(graph_index, dtype=torch.float)
            )
            totals[:ATOM_FEATURES] += (
                atom_sums / atom_counts.clamp_min(1).unsqueeze(1)
            ).sum(dim=0).cpu().to(torch.float64)

            if bond_gradient is not None and edges.shape[1]:
                bond_attributions = (bonds * bond_gradient).abs().detach()
                bond_graph_index = graph_index[edges[0]]
                bond_sums = torch.zeros(
                    (graph_count, BOND_FEATURES), device=device
                )
                bond_counts = torch.zeros(graph_count, device=device)
                bond_sums.index_add_(0, bond_graph_index, bond_attributions)
                bond_counts.index_add_(
                    0,
                    bond_graph_index,
                    torch.ones_like(bond_graph_index, dtype=torch.float),
                )
                totals[ATOM_FEATURES:] += (
                    bond_sums / bond_counts.clamp_min(1).unsqueeze(1)
                ).sum(dim=0).cpu().to(torch.float64)
            example_count += graph_count

    scores = [
        (f"Atom {name}", float(score / example_count))
        for name, score in zip(atom_feature_names, totals[:ATOM_FEATURES].tolist())
    ]
    bond_feature_names = [
        "single_bond",
        "double_bond",
        "triple_bond",
        "aromatic_bond",
        "other_bond_type",
        "conjugated",
        "in_ring",
    ]
    scores.extend(
        (f"Bond {name}", float(score / example_count))
        for name, score in zip(
            bond_feature_names, totals[ATOM_FEATURES:].tolist()
        )
    )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=REPOSITORY_ROOT
        / "data"
        / "versions"
        / "v1.0.0"
        / "EGFR_Kinase_IC50_CNN_GNN.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("--epochs, --batch-size, and --patience must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")

    data = load_data(
        args.data,
        {
            "gnn_atom_feature_names",
            "gnn_atom_features",
            "gnn_edge_index",
            "gnn_bond_features",
        },
    )
    dataset_info = dataset_metadata(data, args.data)
    dataset = MolecularGraphDataset(data)
    atom_feature_names_values = (
        data["gnn_atom_feature_names"].dropna().astype(str).unique()
    )
    if len(atom_feature_names_values) != 1:
        raise ValueError("Expected one shared gnn_atom_feature_names definition")
    atom_feature_names = json.loads(atom_feature_names_values[0])
    if (
        not isinstance(atom_feature_names, list)
        or len(atom_feature_names) != ATOM_FEATURES
        or not all(isinstance(name, str) for name in atom_feature_names)
    ):
        raise ValueError("Invalid gnn_atom_feature_names definition")
    splits, manifest = load_dataset_splits(data)
    labels = dataset.labels

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MolecularGraphAttention().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_function = nn.MSELoss()
    generator = torch.Generator().manual_seed(42)
    train_loader = _loader(
        dataset, splits["train"], args.batch_size, shuffle=True, generator=generator
    )

    best_loss = float("inf")
    best_state: dict[str, Any] | None = None
    epochs_without_improvement = 0
    for epoch in range(args.epochs):
        model.train()
        train_loss_total = 0.0
        train_example_count = 0
        for atoms, edges, bonds, graph_index, batch_labels in train_loader:
            atoms, edges = atoms.to(device), edges.to(device)
            bonds, graph_index = bonds.to(device), graph_index.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(atoms, edges, bonds, graph_index, len(batch_labels))
            loss = loss_function(predictions, batch_labels)
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item() * len(batch_labels)
            train_example_count += len(batch_labels)

        validation_predictions = _predict(
            model, dataset, splits["validation"], args.batch_size, device
        )
        validation_loss = float(
            np.mean((labels[splits["validation"]] - validation_predictions) ** 2)
        )
        train_loss = train_loss_total / train_example_count
        print(
            f"epoch={epoch + 1} train_loss={train_loss:.4f} "
            f"validation_rmse={validation_loss ** 0.5:.4f}"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    validation_metrics = regression_metrics(
        labels[splits["validation"]],
        _predict(model, dataset, splits["validation"], args.batch_size, device),
    )
    test_metrics = regression_metrics(
        labels[splits["test"]],
        _predict(model, dataset, splits["test"], args.batch_size, device),
    )
    feature_scores = _feature_importance(
        model,
        dataset,
        splits["validation"],
        args.batch_size,
        device,
        atom_feature_names,
    )

    artifact_name = "graph_attention.pt"
    run_id, run_artifact_dir = create_versioned_artifact_dir(
        args.output_dir, dataset_info["version"]
    )
    artifact_path = run_artifact_dir / artifact_name
    artifact_reference = artifact_path.relative_to(args.output_dir).as_posix()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "dataset": dataset_info,
            "atom_feature_count": ATOM_FEATURES,
            "bond_feature_count": BOND_FEATURES,
            "hidden_size": HIDDEN_SIZE,
            "attention_heads": ATTENTION_HEADS,
        },
        artifact_path,
    )
    feature_importance, feature_importance_chart_path = (
        save_feature_importance_artifacts(
            run_artifact_dir,
            "GNN-Attention",
            dataset_info["version"],
            run_id,
            feature_scores,
            "gradient_times_input",
            "Mean absolute gradient-times-input attribution",
        )
    )
    write_run_metrics(
        args.output_dir,
        "GNN-Attention",
        manifest,
        validation_metrics,
        test_metrics,
        artifact_reference,
        architecture=describe_model_architecture(
            model,
            {
                "atom_feature_count": ATOM_FEATURES,
                "bond_feature_count": BOND_FEATURES,
                "attention_heads": ATTENTION_HEADS,
                "graph_pooling": ["mean", "max"],
                "forward_flow": [
                    "atom feature projection",
                    "bond-aware multi-head attention message passing",
                    "residual feed-forward updates",
                    "mean and max graph pooling",
                    "regression MLP",
                ],
            },
            source_file=Path(__file__),
        ),
        training_config={
            "optimizer": "AdamW",
            "learning_rate": args.learning_rate,
            "loss": "MSELoss",
            "max_epochs": args.epochs,
            "early_stopping_patience": args.patience,
            "batch_size": args.batch_size,
            "seed": 42,
            "device": str(device),
        },
        dataset=dataset_info,
        run_id=run_id,
        additional_artifacts=[
            feature_importance_chart_path.relative_to(args.output_dir).as_posix()
        ],
        artifact_manifest_metadata={
            "feature_importance": {
                "method": "gradient_times_input",
                "score_label": (
                    "Mean absolute gradient-times-input attribution on "
                    "validation data"
                ),
                "features": feature_importance,
            }
        },
    )
    print(f"Test metrics: {test_metrics}")
    print(f"Saved artifacts to {run_artifact_dir} (device: {device})")


if __name__ == "__main__":
    main()
