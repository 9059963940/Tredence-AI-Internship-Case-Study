import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

# --- STEP 1: THE PRUNABLE LINEAR LAYER [cite: 69] ---
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard weights and bias [cite: 71]
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # The learnable "gate_scores" [cite: 72, 73]
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # Initialize parameters
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.constant_(self.bias, 0)
        nn.init.constant_(self.gate_scores, -2.0) # Start with gates "open"

    def forward(self, x):
        # Apply sigmoid to turn scores into 0-1 gates [cite: 77, 78]
        gates = torch.sigmoid(self.gate_scores)
        # Element-wise multiplication to prune weights [cite: 79]
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

# --- THE NEURAL NETWORK DEFINITION [cite: 58] ---
class PruningNet(nn.Module):
    def __init__(self):
        super(PruningNet, self).__init__()
        self.fc1 = PrunableLinear(32 * 32 * 3, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x):
        x = x.view(-1, 32 * 32 * 3)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def get_sparsity_loss(self):
        # Ensure these lines are indented exactly 8 spaces (2 levels of 4)
        l1_sum = torch.sum(torch.sigmoid(self.fc1.gate_scores)) + \
                 torch.sum(torch.sigmoid(self.fc2.gate_scores)) + \
                 torch.sum(torch.sigmoid(self.fc3.gate_scores))
        return l1_sum / 1000

# --- STEP 3: TRAINING SCRIPT [cite: 95] ---
def train_model(lam_value, epochs=5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Data Loading [cite: 107]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
    
    model = PruningNet().to(device)
    # Change your optimizer line to this:
    optimizer = optim.Adam([
        {'params': [model.fc1.weight, model.fc2.weight, model.fc3.weight,  model.fc1.bias, model.fc2.bias, model.fc3.bias], 'lr': 1e-3},
        {'params': [model.fc1.gate_scores, model.fc2.gate_scores, model.fc3.gate_scores], 'lr': 1e-2}
    ]) 
    criterion = nn.CrossEntropyLoss()

    print(f"\n--- Training with Lambda: {lam_value} ---")
    for epoch in range(epochs):
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()

            outputs = model(inputs)
            # Total Loss = ClassificationLoss + Lambda * SparsityLoss [cite: 87]
            classification_loss = criterion(outputs, labels)
            sparsity_loss = model.get_sparsity_loss()
            total_loss = classification_loss + lam_value * sparsity_loss
            
            total_loss.backward()
            optimizer.step()
            running_loss += total_loss.item()
        
        print(f"Epoch {epoch+1}, Loss: {running_loss/len(trainloader):.4f}")

    # Calculate final sparsity level [cite: 101]
    all_gates = torch.cat([torch.sigmoid(model.fc1.gate_scores).flatten(),
                           torch.sigmoid(model.fc2.gate_scores).flatten(),
                           torch.sigmoid(model.fc3.gate_scores).flatten()])
    sparsity = (all_gates < 1e-2).float().mean().item() * 100
    print(f"Final Sparsity Level: {sparsity:.2f}%")
    return sparsity

# Run comparison for different Lambda values 
lambdas = [0.5, 1.0, 5.0]
results = []
for l in lambdas:
    s = train_model(l)
    results.append(s)

print("\n--- Summary Results ---")
for i in range(len(lambdas)):
    print(f"Lambda: {lambdas[i]}, Sparsity: {results[i]:.2f}%")