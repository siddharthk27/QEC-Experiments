from copy import deepcopy
from pathlib import Path

import numpy as np
import pymatching
import stim
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import GNNDecoder, MLPDecoder


SEED = 42
DISTANCE = 3
ROUNDS = 3
PHYSICAL_ERROR_PROBABILITY = 0.005
SHOTS = 50_000
BATCH_SIZE = 512
EPOCHS = 15


def assert_valid_samples(syndrome: np.ndarray, observable: np.ndarray) -> None:
    assert syndrome.ndim == 2
    assert observable.ndim == 2
    assert observable.shape[1] == 1
    assert syndrome.shape[0] == observable.shape[0]
    assert set(np.unique(syndrome)).issubset({False, True, 0, 1})
    assert set(np.unique(observable)).issubset({False, True, 0, 1})


def logical_error_rate(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(prediction != truth))


def prediction_diagnostics(prediction: np.ndarray, truth: np.ndarray) -> str:
    prediction = prediction.astype(bool)
    truth = truth.astype(bool)
    true_positive = int(np.sum(prediction & truth))
    false_positive = int(np.sum(prediction & ~truth))
    false_negative = int(np.sum(~prediction & truth))
    true_negative = int(np.sum(~prediction & ~truth))
    return (
        f"predicted positive: {prediction.mean():.4f}, "
        f"TP: {true_positive}, FP: {false_positive}, "
        f"FN: {false_negative}, TN: {true_negative}"
    )


def select_validation_threshold(
    logits: np.ndarray, truth: np.ndarray
) -> tuple[float, float]:
    thresholds = np.concatenate(
        ([np.nextafter(logits.max(), np.inf)], np.unique(logits))
    )
    errors = np.array(
        [logical_error_rate(logits >= threshold, truth) for threshold in thresholds]
    )
    best_index = int(np.argmin(errors))
    return float(thresholds[best_index]), float(errors[best_index])


def build_detector_graph(
    circuit: stim.Circuit, matching: pymatching.Matching
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    num_detectors = circuit.num_detectors
    graph = matching.to_networkx()
    num_graph_nodes = max(graph.nodes) + 1
    adjacency = np.zeros((2, num_graph_nodes, num_graph_nodes), dtype=np.float32)
    logical_edges = 0
    for node_a, node_b, attributes in graph.edges(data=True):
        relation = int(bool(attributes["fault_ids"]))
        adjacency[relation, node_a, node_b] = 1.0
        adjacency[relation, node_b, node_a] = 1.0
        logical_edges += relation
    degree = adjacency.sum(axis=2, keepdims=True)
    normalized_adjacency = adjacency / np.maximum(degree, 1.0)

    coordinate_map = circuit.get_detector_coordinates()
    coordinate_dim = max(len(value) for value in coordinate_map.values())
    detector_coordinates = np.zeros(
        (num_detectors, coordinate_dim), dtype=np.float32
    )
    for detector_id, values in coordinate_map.items():
        detector_coordinates[detector_id, : len(values)] = values
    coordinate_mean = detector_coordinates.mean(axis=0, keepdims=True)
    coordinate_std = detector_coordinates.std(axis=0, keepdims=True)
    detector_coordinates = (detector_coordinates - coordinate_mean) / np.where(
        coordinate_std > 0, coordinate_std, 1.0
    )
    coordinates = np.zeros((num_graph_nodes, coordinate_dim + 1), dtype=np.float32)
    coordinates[:num_detectors, :coordinate_dim] = detector_coordinates
    for node, attributes in graph.nodes(data=True):
        coordinates[node, -1] = float(attributes["is_boundary"])

    return (
        torch.from_numpy(normalized_adjacency),
        torch.from_numpy(coordinates),
        graph.number_of_edges(),
        logical_edges,
    )


def train_model(
    name: str,
    model: torch.nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> torch.nn.Module:
    print(f"\nTraining {name}")

    num_pos = float(y_train.sum())
    num_neg = float(len(y_train) - num_pos)
    positive_fraction = num_pos / len(y_train)
    if positive_fraction < 0.1:
        pos_weight = torch.tensor([num_neg / max(num_pos, 1.0)], dtype=torch.float32)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        print(f"Using positive-class weight: {pos_weight.item():.2f}")
    else:
        criterion = torch.nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_dataset = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train)
    )
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    X_val_tensor = torch.from_numpy(X_val)

    best_state = deepcopy(model.state_dict())
    best_val_ler = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_X)

        model.eval()
        with torch.no_grad():
            val_prediction = (model(X_val_tensor) >= 0).numpy().astype(np.uint8)
        val_ler = logical_error_rate(val_prediction, y_val.astype(np.uint8))
        train_loss = total_loss / len(train_dataset)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} - "
            f"training loss: {train_loss:.6f} - validation LER: {val_ler:.6f}"
        )

        if val_ler < best_val_ler:
            best_val_ler = val_ler
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    print(f"Best validation LER: {best_val_ler:.6f}")
    return model


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=DISTANCE,
        rounds=ROUNDS,
        after_clifford_depolarization=PHYSICAL_ERROR_PROBABILITY,
    )
    print(f"Number of qubits: {circuit.num_qubits}")
    print(f"Number of detectors: {circuit.num_detectors}")
    print(f"Number of observables: {circuit.num_observables}")

    detector_error_model = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(detector_error_model)

    # Validate the complete Stim-to-MWPM path on a small batch before scaling up.
    smoke_sampler = circuit.compile_detector_sampler(seed=SEED)
    smoke_syndrome, smoke_observable = smoke_sampler.sample(
        shots=100, separate_observables=True
    )
    assert_valid_samples(smoke_syndrome, smoke_observable)
    smoke_prediction = matching.decode_batch(smoke_syndrome)[:, 0]
    smoke_ler = logical_error_rate(smoke_prediction, smoke_observable[:, 0])
    print(f"100-shot MWPM smoke-test LER: {smoke_ler:.6f}")

    sampler = circuit.compile_detector_sampler(seed=SEED + 1)
    syndrome, observable = sampler.sample(shots=SHOTS, separate_observables=True)
    assert_valid_samples(syndrome, observable)
    print(f"Syndrome shape: {syndrome.shape}")
    print(f"Observable shape: {observable.shape}")

    X = syndrome.astype(np.float32)
    y = observable[:, 0].astype(np.float32)
    print(f"Logical flip fraction: {y.mean():.6f}")

    indices = np.random.permutation(SHOTS)
    train_end = int(0.70 * SHOTS)
    val_end = int(0.85 * SHOTS)
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]
    X_test, y_test = X[test_indices], y[test_indices]
    syndrome_test = syndrome[test_indices]
    y_test_binary = y_test.astype(np.uint8)

    zero_prediction = np.zeros_like(y_test_binary)
    zero_ler = logical_error_rate(zero_prediction, y_test_binary)

    adjacency, coordinates, graph_edges, logical_edges = build_detector_graph(
        circuit, matching
    )
    print(f"Detector graph nodes: {coordinates.shape[0]}")
    print(f"Detector graph edges: {graph_edges} ({logical_edges} logical)")
    combined_adjacency = adjacency.sum(dim=0)
    graph_degrees = (combined_adjacency > 0).sum(dim=1)
    print(
        "Detector graph degree range: "
        f"{graph_degrees.min().item()}-{graph_degrees.max().item()}"
    )
    print(
        "Combined neighbor adjacency rank: "
        f"{torch.linalg.matrix_rank(combined_adjacency).item()}"
    )

    torch.manual_seed(SEED)
    mlp_model = train_model(
        "MLP",
        MLPDecoder(input_dim=X_train.shape[1]),
        X_train,
        y_train,
        X_val,
        y_val,
    )
    mlp_model.eval()
    with torch.no_grad():
        mlp_val_logits = mlp_model(torch.from_numpy(X_val)).numpy()
        mlp_logits = mlp_model(torch.from_numpy(X_test))
        mlp_prediction = (mlp_logits >= 0).numpy().astype(np.uint8)
    mlp_fixed_ler = logical_error_rate(mlp_prediction, y_test_binary)
    mlp_threshold, mlp_calibrated_val_ler = select_validation_threshold(
        mlp_val_logits, y_val.astype(np.uint8)
    )
    mlp_calibrated_prediction = (mlp_logits.numpy() >= mlp_threshold).astype(np.uint8)
    mlp_ler = logical_error_rate(mlp_calibrated_prediction, y_test_binary)

    torch.manual_seed(SEED)
    gnn_model = train_model(
        "GNN",
        GNNDecoder(adjacency=adjacency, coordinates=coordinates),
        X_train,
        y_train,
        X_val,
        y_val,
    )
    gnn_model.eval()
    with torch.no_grad():
        gnn_val_logits = gnn_model(torch.from_numpy(X_val)).numpy()
        gnn_logits = gnn_model(torch.from_numpy(X_test))
        gnn_prediction = (gnn_logits >= 0).numpy().astype(np.uint8)
    gnn_fixed_ler = logical_error_rate(gnn_prediction, y_test_binary)
    gnn_threshold, gnn_calibrated_val_ler = select_validation_threshold(
        gnn_val_logits, y_val.astype(np.uint8)
    )
    gnn_calibrated_prediction = (gnn_logits.numpy() >= gnn_threshold).astype(np.uint8)
    gnn_ler = logical_error_rate(gnn_calibrated_prediction, y_test_binary)

    mwpm_test_prediction = matching.decode_batch(syndrome_test)[:, 0]
    mwpm_ler = logical_error_rate(mwpm_test_prediction, y_test_binary)

    print("\nFinal held-out comparison")
    print(f"Surface code distance: {DISTANCE}")
    print(f"Rounds: {ROUNDS}")
    print(f"Physical error probability: {PHYSICAL_ERROR_PROBABILITY}")
    print(f"Test shots: {len(test_indices)}")
    print(f"Logical flip fraction: {y.mean():.6f}")
    print()
    print(f"Always-zero LER: {zero_ler:.6f}")
    print(f"MLP LER (threshold 0): {mlp_fixed_ler:.6f}")
    print(f"GNN LER (threshold 0): {gnn_fixed_ler:.6f}")
    print(
        f"MLP LER (validation threshold {mlp_threshold:.3f}): "
        f"{mlp_ler:.6f} (validation: {mlp_calibrated_val_ler:.6f})"
    )
    print(
        f"GNN LER (validation threshold {gnn_threshold:.3f}): "
        f"{gnn_ler:.6f} (validation: {gnn_calibrated_val_ler:.6f})"
    )
    print(f"MWPM LER:        {mwpm_ler:.6f}")
    print(f"MLP diagnostics: {prediction_diagnostics(mlp_prediction, y_test_binary)}")
    print(f"GNN diagnostics: {prediction_diagnostics(gnn_prediction, y_test_binary)}")
    print(
        "Calibrated MLP:  "
        f"{prediction_diagnostics(mlp_calibrated_prediction, y_test_binary)}"
    )
    print(
        "Calibrated GNN:  "
        f"{prediction_diagnostics(gnn_calibrated_prediction, y_test_binary)}"
    )

    results = f"""Minimal Neural QEC Decoder

Surface code:
  family: rotated_memory_x
  distance: {DISTANCE}
  rounds: {ROUNDS}

Noise:
  after_clifford_depolarization: {PHYSICAL_ERROR_PROBABILITY}

Data:
  total shots: {SHOTS}
  test shots: {len(test_indices)}
  logical flip fraction: {y.mean():.6f}

Results:
  always-zero logical error rate: {zero_ler:.6f}
  MLP logical error rate (threshold 0): {mlp_fixed_ler:.6f}
  GNN logical error rate (threshold 0): {gnn_fixed_ler:.6f}
  MLP logical error rate (validation-calibrated threshold): {mlp_ler:.6f}
  GNN logical error rate (validation-calibrated threshold): {gnn_ler:.6f}
  MWPM logical error rate: {mwpm_ler:.6f}

Validation-selected logit thresholds:
  MLP: {mlp_threshold:.6f}
  GNN: {gnn_threshold:.6f}
"""
    Path(__file__).with_name("results.txt").write_text(results, encoding="ascii")


if __name__ == "__main__":
    main()
