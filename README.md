# Tredence AI Engineer Case Study: Self-Pruning Neural Network

1. Objective
The goal of this case study was to implement a neural network that learns to prune its own weights during the training process. This is achieved by introducing learnable "gates" for each weight and a penalty that forces the network to become sparse.

## 2. Methodology
* **Custom Prunable Layer:** I developed a `PrunableLinear` class. Instead of standard static weights, the weights are multiplied by a `Sigmoid` function of learnable `gate_scores`.
* **Sparsity-Inducing Loss:** The objective function was modified to include an L1 penalty on the gate outputs:
    **Total Loss = CrossEntropyLoss + λ * (L1 Norm of Gates)**
* **Differential Learning Rates:** To ensure the network learns which weights to keep versus which to prune effectively, I used a learning rate of `1e-3` for weights and a higher rate of `1e-2` for the gate parameters.

## 3. Results
The experiment was conducted on the CIFAR-10 dataset over 5 epochs for each Lambda value.

| Lambda (λ) | Final Sparsity (%) | Observation |
| :--- | :--- | :--- |
| 0.5 | 99.87% | High retention of core features. |
| 1.0 | 99.94% | Optimal balance between structure and pruning. |
| 5.0 | 99.99% | Aggressive pruning (Extreme Sparsity). |

## 4. Conclusion
The results demonstrate that the model successfully learns to "turn off" unnecessary connections. As the penalty coefficient (λ) increases, the network becomes more sparse, proving the effectiveness of the self-pruning gating mechanism.
