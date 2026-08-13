# Minimal Neural Decoder for Quantum Surface Codes

## Motivation

Quantum error correction (QEC) syndromes contain classical information about physical errors inferred from stabilizer measurement relationships. A decoder maps these detector events to a correction or predicted logical-frame change; this project compares flat and graph-based neural decoders with minimum-weight perfect matching (MWPM).

## Pipeline

```text
Noisy surface-code circuit
        |
       Stim
        |
detector syndrome + logical observable
        |
 +-------------+--------------+--------------+
 | PyMatching  | PyTorch MLP  | PyTorch GNN  |
 |    MWPM     |              |              |
 +-------------+--------------+--------------+
        |
logical error rate
```

## Experiment

```text
Code: rotated surface code
Distance: 3
Rounds: 3
Noise: circuit-level depolarizing noise (p = 0.005)
Simulator: Stim
Classical decoder: PyMatching MWPM
Neural decoders: 2-hidden-layer MLP and 2-layer GNN
Metric: logical error rate
```

The GNN uses the complete graph exported by PyMatching: 24 detector nodes, one boundary node, and 78 edges. GraphSAGE-style layers preserve each detector's own syndrome bit while aggregating neighbors; separate message channels distinguish ordinary edges from edges carrying a logical fault ID. Normalized Stim detector coordinates and a boundary indicator provide node features.

Install the four dependencies and run the experiment:

```bash
python -m pip install -r requirements.txt
python main.py
```

The script uses fixed NumPy, PyTorch, and Stim sampler seeds, trains for 15 epochs, prints the comparison, and writes the measured values to `results.txt`.

## Results

Measured from 50,000 sampled shots with a 70/15/15 train/validation/test split:

| Decoder | Threshold-zero LER | Validation-calibrated LER |
| --- | ---: | ---: |
| Always zero | 0.050667 | - |
| PyTorch MLP | 0.016533 | 0.008667 |
| PyTorch GNN | 0.012267 | 0.011333 |
| PyMatching MWPM | 0.005600 | - |

The held-out test set contains 7,500 shots. The logical flip fraction over the full sampled dataset is 0.053540. The calibrated thresholds are selected using validation data only, then applied once to the untouched test set. Here, a logical observable flip records whether the sampled physical error process flipped the encoded observable, and logical error rate is the fraction of predictions that disagree with that observed flip.

## Interpretation

Both neural models learn a non-trivial mapping and beat the always-zero predictor. At the original zero-logit cutoff, the corrected GNN outperforms the MLP; after validation-only threshold calibration, the MLP is slightly stronger. The large threshold shift comes from positive-class weighting, which improves rare-flip learning but makes zero an uncalibrated decision cutoff. MWPM remains the strongest decoder in this small experiment.

## Limitations

- One code distance
- Two small neural architectures without hyperparameter tuning
- One simple circuit-level depolarizing noise model
- Not a threshold study
- Not a state-of-the-art decoder

## Next Step

A natural extension is to test whether the graph model benefits from more training data and larger code distances, where detector topology may carry more useful structure.
