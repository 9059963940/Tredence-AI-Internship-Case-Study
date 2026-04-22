Tredence AI Engineer Case Study: Self-Pruning Neural Network
1. Objective

The goal was to build a neural network that learns to prune its own weights during training using a learnable gating mechanism and an L1 sparsity penalty.
2. Methodology

    Custom Layer: I implemented a PrunableLinear layer where weights are multiplied by a Sigmoid gate.

    Sparsity Loss: An L1 penalty was applied to the gates: TotalLoss=CrossEntropy+λ×∑(Sigmoid(Gates)).

    Optimization: I used differential learning rates (1e-3 for weights, 1e-2 for gates) to allow the pruning mechanism to converge effectively.

3. Results
Lambda (λ)	Final Sparsity (%)
0.5	99.87%
1.0	99.94%
5.0	99.99%
4. Conclusion

The results demonstrate a clear correlation between the penalty coefficient (λ) and model sparsity. Higher values of λ force the model to become extremely sparse, retaining only the most critical connections for classification.
