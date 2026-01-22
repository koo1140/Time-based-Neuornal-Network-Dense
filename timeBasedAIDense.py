# Fixing the in_size calculation bug and rerunning training.
import torch
import torch.nn as nn
import torch.optim as optim
torch.manual_seed(0)

# ===== Dataset: XOR =====
X = torch.tensor([[0,0],[0,1],[1,0],[1,1]], dtype=torch.float32)
y = torch.tensor([[0.],[1.],[1.],[0.]], dtype=torch.float32)

# ===== Hyperparameters =====
input_size = 2
hidden_sizes = [8, 8, 8]  # increase width for capacity
output_size = 1
time_ticks = 3             # allow multiple ticks for accumulation
lr = 0.01
epochs = 2000

class TemporalDenseNet(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super().__init__()
        self.num_layers = len(hidden_sizes)
        self.hidden_sizes = hidden_sizes
        self.input_size = input_size
        self.prev_concat_size = sum(hidden_sizes)  # concatenated size of all layers' outputs
        
        # Current-tick linear layers U[i]
        self.U = nn.ModuleList()
        for i in range(self.num_layers):
            in_size = input_size if i == 0 else sum(hidden_sizes[:i])
            self.U.append(nn.Linear(in_size, hidden_sizes[i]))
        
        # Previous-tick linear layers W[i] (take concatenated prev outputs)
        self.W = nn.ModuleList([nn.Linear(self.prev_concat_size, hidden_sizes[i]) for i in range(self.num_layers)])
        
        # Output layer reads concatenation of current tick layer outputs
        self.out = nn.Linear(self.prev_concat_size, output_size)
        self.activation = torch.tanh  # nonlinearity for hidden layers
        
    def forward(self, x, prev_outputs=None):
        layer_outputs = []
        # precompute prev concatenation if available
        prev_cat = None
        if prev_outputs is not None:
            prev_cat = torch.cat(prev_outputs, dim=1)  # (batch, sum(hidden_sizes))
        
        for i in range(self.num_layers):
            # current tick input
            if i == 0:
                current_input = x
            else:
                current_input = torch.cat(layer_outputs, dim=1)
            out = self.U[i](current_input)
            if prev_cat is not None:
                out = out + self.W[i](prev_cat)
            out = self.activation(out)
            layer_outputs.append(out)
        
        final_cat = torch.cat(layer_outputs, dim=1)
        final_out = torch.sigmoid(self.out(final_cat))  # sigmoid final for XOR target in [0,1]
        return layer_outputs, final_out

# ===== Initialize =====
model = TemporalDenseNet(input_size, hidden_sizes, output_size)
optimizer = optim.Adam(model.parameters(), lr=lr)
criterion = nn.MSELoss()

# ===== Training =====
for epoch in range(epochs):
    optimizer.zero_grad()
    prev_outputs = None
    for t in range(time_ticks):
        outputs, pred = model(X, prev_outputs=prev_outputs)
        prev_outputs = outputs
    loss = criterion(pred, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    if (epoch+1) % 200 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")

# ===== Test =====
with torch.no_grad():
    prev_outputs = None
    for t in range(time_ticks):
        outputs, pred = model(X, prev_outputs=prev_outputs)
        prev_outputs = outputs
    print("Final predictions (raw):\n", pred.detach().numpy())
    print("Rounded predictions:\n", (pred>0.5).float().numpy())