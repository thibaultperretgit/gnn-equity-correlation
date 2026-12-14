# Graph Neural Networks for Equity Correlation Forecasting

## Overview

This project investigates the expressive power and generalization capabilities of Graph Neural Networks (GNNs), with a planned application to equity correlation forecasting.

The study combines theoretical analysis and numerical experiments, examining the relationship between GNNs and the Weisfeiler–Leman (WL) algorithms and comparing GNNs with Multilayer Perceptrons (MLPs) on controlled graph-learning tasks.

## Research Objectives

- Understand the mathematical foundations of message passing.
- Investigate the expressive limits of GNNs through the Weisfeiler–Leman hierarchy.
- Compare MLPs and GNNs on synthetic node and graph classification tasks.
- Evaluate generalization across different graph sizes and structures.
- Investigate whether economic relationships can improve equity correlation forecasts.

## Numerical Experiments

| Notebook | Description |
| --- | --- |
| [01 – Message passing and 1-WL](01_message-passing-and-1wl.ipynb) | Message passing, permutation equivariance and 1-WL. |
| [02 – Synthetic node classification](02_synthetic-node-classification.ipynb) | Comparison of MLPs and GNNs on synthetic graphs. |
| [03 – Generalization tests](03_generalization-tests.ipynb) | Model selection, permutation tests and generalization across graph sizes. |
| [04 – WL expressivity](04_wl-expressivity.ipynb) | Comparison of 1-WL and 2-FWL through counterexamples. |
| [05 – Triangle classification](05_triangle-classification.ipynb) | Supervised graph classification on random 3-regular graphs and an empirical test of the 1-WL limit. |

## Key Findings

- The triangular prism and the complete bipartite graph K₃,₃ illustrate the expressive limits of standard message-passing GNNs.
- On a synthetic task of identifying vertices within two edges of a marked vertex, the GNN achieves 100% balanced accuracy, compared with approximately 67% for the MLP, across three test splits and three initializations per split.
- The GNN trained on 20-vertex graphs achieves 100% balanced accuracy on the tested random graphs, trees, paths and cycles, with sizes ranging from 10 to 160 vertices and using the same trained weights.
- Pair-based refinement (2-FWL) distinguishes the triangular prism from K₃,₃, while the rook and Shrikhande graphs illustrate its own expressive limits.
- On 200 balanced test graphs with 20 vertices and degree 3, trained GNNs with one, three and six layers all achieve 50% accuracy in triangle detection. The MLP achieves 49.3% on average, while an exact rule based on one round of 2-FWL achieves 100%.
- On two fixed graphs of opposite classes, the MLP fits both labels while the GNN remains at 50%, illustrating the GNN's expressivity limit even on its training data.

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

Experimental results and model checkpoints are available in [results/](results/) and [checkpoints/](checkpoints/).

## References

- Xu et al. (2019). [How Powerful are Graph Neural Networks?](https://arxiv.org/abs/1810.00826)
- Morris et al. (2019). [Weisfeiler and Leman Go Neural: Higher-order Graph Neural Networks](https://arxiv.org/abs/1810.02244)
- Maron et al. (2019). [Provably Powerful Graph Networks](https://arxiv.org/abs/1905.11136)
- Fanshawe et al. (2026). [Forecasting Equity Correlations with Hybrid Transformer Graph Neural Network](https://arxiv.org/abs/2601.04602)
