# Graph Neural Networks for Equity Correlation Forecasting

## Overview

This project investigates the expressive power and generalization capabilities of Graph Neural Networks (GNNs), with a planned application to equity correlation forecasting.

The study combines theoretical analysis and numerical experiments, examining the relationship between GNNs and the Weisfeiler–Leman (WL) algorithms and comparing GNNs with Multilayer Perceptrons (MLPs) on controlled graph-learning tasks.

## Research Objectives

- Understand the mathematical foundations of message passing.
- Investigate the expressive limits of GNNs through the Weisfeiler–Leman hierarchy.
- Compare MLPs and GNNs on synthetic node and graph classification tasks.
- Measure how graph size, density, neighbour aggregation and training set size affect generalization.
- Investigate whether economic relationships can improve equity correlation forecasts.

## Numerical Experiments

| Notebook | Description |
| --- | --- |
| [01 – Message passing and 1-WL](01_message-passing-and-1wl.ipynb) | Message passing, permutation equivariance and 1-WL. |
| [02 – Synthetic node classification](02_synthetic-node-classification.ipynb) | Comparison of MLPs and GNNs on synthetic graphs. |
| [03 – Generalization tests](03_generalization-tests.ipynb) | Model selection, permutation tests and generalization across graph sizes. |
| [04 – WL expressivity](04_wl-expressivity.ipynb) | Comparison of 1-WL and 2-FWL through counterexamples. |
| [05 – Triangle classification](05_triangle-classification.ipynb) | Supervised graph classification on random 3-regular graphs and an empirical test of the 1-WL limit. |
| [06 – Aggregation and density](06_aggregation-and-density.ipynb) | Compare sum, mean and max aggregation in two- and three-layer GNNs as the expected degree rises from 3 to 10, with and without retraining. |
| [07 – Model capacity and sample efficiency](07_model-capacity-and-sample-efficiency.ipynb) | Vary MLP depth at a fixed parameter count, test random vertex permutations and compare MLP and GNN learning curves on the same graphs. |

## Key Findings

- The triangular prism and the complete bipartite graph K₃,₃ illustrate the expressive limits of standard message-passing GNNs.
- On 20-vertex graphs, the GNN identifies vertices within two edges of a marked vertex with 100% balanced accuracy, compared with approximately 67% for the MLP, across three test splits and three initializations per split.
- The GNN trained on 20-vertex graphs achieves 100% balanced accuracy on the tested random graphs, trees, paths and cycles, with sizes ranging from 10 to 160 vertices and using the same trained weights.
- Pair-based refinement (2-FWL) distinguishes the triangular prism from K₃,₃, while the rook and Shrikhande graphs illustrate its own expressive limits.
- On 200 balanced test graphs with 20 vertices and degree 3, trained GNNs with one, three and six layers all achieve 50% accuracy in triangle detection. The MLP achieves 49.3% on average, while an exact rule based on one round of 2-FWL achieves 100%.
- On two fixed graphs of opposite classes, the MLP fits both labels while the GNN remains at 50%, illustrating the GNN's expressivity limit even on its training data.

### What changes on denser graphs?

Notebooks 06 and 07 repeat the two-edge task on 80-vertex Erdős–Rényi graphs. Balanced accuracy gives equal weight to positive and negative recall. The table shows three-run means, rounded to two decimals, with 300 training, 80 validation and 200 test graphs per run.

| Neighbour aggregation | 2 layers, 3 → 10 | 3 layers, 3 → 10 | 2 layers, 10 → 10 | 3 layers, 10 → 10 |
| --- | ---: | ---: | ---: | ---: |
| Sum | 99.35% | 50.18% | 100.00% | 99.58% |
| Mean | 60.60% | 66.69% | 66.67% | 99.15% |
| Max | 100.00% | 100.00% | 100.00% | 99.91% |

The arrows give the expected degrees at training and test time. In **3 → 10**, the weights stay fixed. In **10 → 10**, each model trains from scratch on denser graphs. The three-layer sum model finds every positive vertex after transfer but correctly rejects only 0.37% of negatives. Max aggregation achieves 100% balanced accuracy on this transfer at both depths across all eight training set sizes.

### How many training graphs are enough?

Notebook 07 compares MLPs with one to four hidden layers and exactly 538,001 parameters each, with and without random vertex permutations during training. At degree 3 with 300 training graphs and fixed vertex numbering, the one-hidden-layer MLP scores 93.92% on training data and 50.02% on unseen graphs at the same validation-selected step. Adding hidden layers leaves test balanced accuracy near 50%.

We compare these MLPs with the width-32 GNNs from notebook 06 on nested training sets of 25, 50, 100, 200, 300, 500, 1,000 and 2,000 graphs. For each seed, expected degree and training set size, we select one model per family on validation data. Training and test degrees match.

At all four expected degrees (3, 5, 7 and 10), the selected GNNs exceed 95% test balanced accuracy in every run with **25 graphs**, the smallest sample tested. At **2,000 graphs**, the selected MLPs still average **50.18% to 50.65%** depending on the degree. Each run uses 320 optimizer updates. These results describe the tested training setup and do not establish an expressivity limit for MLPs.

## Financial Application

The next phase of the project will investigate whether graph representations of equity markets can improve the prediction of future stock return correlations.

Companies will be represented as nodes, with features such as historical returns and volatility. Edges may encode sector membership, commercial relationships, competition, ownership structure and historical correlations.

The objective is to compare GNNs with MLPs and classical correlation estimators on out-of-sample forecasting tasks.

## Reproducibility

The experiments are implemented in Python using Jupyter notebooks, NumPy, PyTorch, NetworkX and Matplotlib. Install the dependencies in a Python 3.12 environment.

```bash
git clone https://github.com/thibaultperretgit/gnn-equity-correlation.git
cd gnn-equity-correlation
python -m pip install -r requirements.txt
```

Run the notebooks from the repository root. Notebook 07 reads the [GNN scores from notebook 06](results/aggregation-and-density/test.csv) and uses only runs with matching training and test degrees. To regenerate all scores, run 06 before 07.

To redraw the figures from the saved GNN and [MLP scores](results/model-capacity-and-sample-efficiency/test.csv), run the first three cells of each notebook, then resume at cell 23 in 06 or cell 22 in 07. The earlier generalization experiments have separate [results](results/generalization/) and [checkpoints](checkpoints/generalization/).

## References

- Xu et al. (2019). [How Powerful are Graph Neural Networks?](https://arxiv.org/abs/1810.00826)
- Morris et al. (2019). [Weisfeiler and Leman Go Neural: Higher-order Graph Neural Networks](https://arxiv.org/abs/1810.02244)
- Maron et al. (2019). [Provably Powerful Graph Networks](https://arxiv.org/abs/1905.11136)
- Fanshawe et al. (2026). [Forecasting Equity Correlations with Hybrid Transformer Graph Neural Network](https://arxiv.org/abs/2601.04602)
