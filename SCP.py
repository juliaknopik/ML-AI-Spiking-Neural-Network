import torch
import torch.nn as nn
import snntorch as snn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import matplotlib.pyplot as plt

import time
import psutil  


# -------------------------
# DATA PREPARATION
# -------------------------
ram_usage_at_start = psutil.virtual_memory().used / (1024 ** 3)
cpu_usage_at_start = psutil.cpu_percent(interval=1)

file_path = 'Data.xlsx'
df = pd.read_excel(file_path)

X = df.iloc[:, :-2]     
y = df.iloc[:, -1]

X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X.values, y.values, test_size=0.2, random_state=42
)

scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train_np)
X_test_scaled = scaler_X.transform(X_test_np)

y_train_scaled = scaler_y.fit_transform(y_train_np.reshape(-1, 1)).flatten()
y_test_scaled = scaler_y.transform(y_test_np.reshape(-1, 1)).flatten()

X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_t = torch.tensor(y_test_scaled, dtype=torch.float32)

train_dataset = TensorDataset(X_train_t, y_train_t)
test_dataset = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# --------------------------
# SNN DEFINITION
# --------------------------
class CustomSNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=1, time_steps=10):
        super(CustomSNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        
        self.lif1 = snn.Leaky(beta=0.9)
        self.lif2 = snn.Leaky(beta=0.9)
        
        self.relu = nn.ReLU()
        self.time_steps = time_steps

    def forward(self, x, return_acts=False, measure_spikes=False):
        batch_size = x.size(0)
        # Initialization of membrane states for LIF
        mem1 = torch.zeros(batch_size, self.fc1.out_features, device=x.device)
        mem2 = torch.zeros(batch_size, self.fc2.out_features, device=x.device)
        act1_acc = torch.zeros(batch_size, self.fc1.out_features, device=x.device)
        
        spike_count1, spike_count2 = 0, 0

        # Multi-step dynamics simulation
        for t in range(self.time_steps):
            pre1 = self.fc1(x)
            spk1, mem1 = self.lif1(pre1, mem=mem1)
            spike_count1 += spk1.sum().item()
            act1 = self.relu(mem1)
            act1_acc += act1
        
        # Hidden layer activation averaging
        act1_avg = act1_acc / self.time_steps
        
        pre2 = self.fc2(act1_avg)
        spk2, mem2 = self.lif2(pre2, mem=mem2)
        spike_count2 += spk2.sum().item()
        out = mem2
        
        if return_acts:
            return out, x, act1_avg,spike_count1, spike_count2
        if measure_spikes:
            return out, spike_count1, spike_count2
        return out

# Model initialization
input_dim = X_train_t.shape[1]
model = CustomSNN(input_dim=input_dim, hidden_dim=128, output_dim=1, time_steps=10)

# -------------------------------
# Locally applied learning rules
# -------------------------------

def hebbian_update(layer, pre, post, lr=1e-4, clip_val=10.0):
    batch_size = pre.shape[0]
    delta_w = lr * (post.t() @ pre) / batch_size
    layer.weight.data += delta_w
    # Update bias: average neuron activation
    delta_bias = lr * torch.mean(post, dim=0)
    layer.bias.data += delta_bias
    layer.weight.data.clamp_(-clip_val, clip_val)
    layer.bias.data.clamp_(-clip_val, clip_val)

def delta_rule_update(layer, pre, output, target, lr=1e-3, clip_val=10.0):
    error = target.unsqueeze(1) - output  
    delta_w = lr * torch.mean(error * pre, dim=0)  
    layer.weight.data += delta_w.unsqueeze(0)
    delta_bias = lr * torch.mean(error, dim=0)
    layer.bias.data += delta_bias
    layer.weight.data.clamp_(-clip_val, clip_val)
    layer.bias.data.clamp_(-clip_val, clip_val)
    
def get_cpu_usage():
    return psutil.cpu_percent(interval=1)
    
def test_input_perturbation(model, data_loader, scaler_y, noise_levels=np.linspace(0, 0.5, 10)):
    model.eval()
    # Get the base output for the first batch
    for x_batch, _ in data_loader:
        baseline_out, _, _ = model(x_batch, measure_spikes=True)
        baseline = baseline_out.detach().cpu().numpy()
        break
    
    differences = []
    for noise in noise_levels:
        # For each noise value we process one batch
        for x_batch, _ in data_loader:
            noisy_input = x_batch + torch.randn_like(x_batch) * noise
            out, _, _ = model(noisy_input, measure_spikes=True)
            noisy_out = out.detach().cpu().numpy()
            diff = np.mean(np.abs(baseline - noisy_out))
            differences.append(diff)
            break  # we only process the first batch for a given noise level
    
    # Visualization
    plt.figure(figsize=(8,6))
    plt.plot(noise_levels, differences, marker='o')
    plt.xlabel("Noise level added to inputs")
    plt.ylabel("Average output difference (mV)")
    plt.title("The influence of input noise on the output of the SNN network")
    plt.grid(True)
    plt.show()
    
    return noise_levels, differences

def test_weight_perturbation(model, data_loader, scaler_y, noise_levels=np.linspace(0, 0.5, 10)):
    model.eval()
    # Get the base output for the first batch
    for x_batch, _ in data_loader:
        baseline_out, _, _ = model(x_batch, measure_spikes=True)
        baseline = baseline_out.detach().cpu().numpy()
        break
    
    differences = []
    # Save the original weights
    original_fc1_weight = model.fc1.weight.data.clone()
    original_fc2_weight = model.fc2.weight.data.clone()
    
    for noise in noise_levels:
        # Add noise to scales
        model.fc1.weight.data = original_fc1_weight + torch.randn_like(original_fc1_weight) * noise
        model.fc2.weight.data = original_fc2_weight + torch.randn_like(original_fc2_weight) * noise
        for x_batch, _ in data_loader:
            out, _, _ = model(x_batch, measure_spikes=True)
            noisy_out = out.detach().cpu().numpy()
            diff = np.mean(np.abs(baseline - noisy_out))
            differences.append(diff)
            break 
    # Restore original weights
    model.fc1.weight.data = original_fc1_weight
    model.fc2.weight.data = original_fc2_weight
    
    # Visualization
    plt.figure(figsize=(8,6))
    plt.plot(noise_levels, differences, marker='o', color='red')
    plt.xlabel("The level of noise added to the weights")
    plt.ylabel("Average output difference (mV)")
    plt.title("The effect of weight disturbances on the output of the SNN network")
    plt.grid(True)
    plt.show()
    
    return noise_levels, differences
    
class EarlyStopping:
    def __init__(self, patience=10, delta=0):
        self.patience = patience
        self.delta = delta
        self.best_loss = None
        self.counter = 0
        self.best_mae = None

    def __call__(self, val_loss, mae):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_mae = mae
        elif val_loss < self.best_loss - 1e-4:
            self.best_loss = val_loss
            self.best_mae = mae
            self.counter = 0
        else:
            self.counter += 1
            print(self.counter)
            if self.counter >= self.patience:
                return True, self.best_mae
        return False, self.best_mae

early_stopping = EarlyStopping(patience=10)

criterion = nn.MSELoss()

# -----------
# EVALUATION
# -----------

def evaluate(model, data_loader, scaler_y):
    model.eval()
    preds, trues = [], []
    total_spike_count1, total_spike_count2 = 0, 0

    with torch.no_grad():
        for x_batch, y_batch in data_loader:
            out,spikes1, spikes2 = model(x_batch, measure_spikes=True)
            preds.extend(out.squeeze(1).tolist())
            trues.extend(y_batch.tolist())
            total_spike_count1 += spikes1
            total_spike_count2 += spikes2
    
    preds = np.array(preds).reshape(-1, 1)
    trues = np.array(trues).reshape(-1, 1)
    
    preds_inv = scaler_y.inverse_transform(preds).flatten()
    trues_inv = scaler_y.inverse_transform(trues).flatten()
    
    mse_val = mean_squared_error(trues_inv, preds_inv)
    mae_val = mean_absolute_error(trues_inv, preds_inv)
    r2_val = r2_score(trues_inv, preds_inv)
    rmse_val = np.sqrt(mse_val)
    mape_val = np.mean(np.abs((trues_inv - preds_inv) / trues_inv)) * 100
    
    print(f"Total Spikes: Layer 1: {total_spike_count1}, Layer 2: {total_spike_count2}")
    return mse_val, rmse_val, r2_val, mae_val, mape_val, preds_inv, trues_inv, total_spike_count1, total_spike_count2
    
# ----------------
# NETWORK TRAINING
# ----------------

num_epochs = 200
lr_hid =0.00002     
lr_out =0.01     
clip_val = 10.0

cpu_usage_list = []


train_losses, mse_list, rmse_list, r2_list, mae_list = [], [], [], [], []
start_time = time.time()
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    for inputs, targets in train_loader:
        outputs, inp_acts, hid_acts, spike_count1, spike_count2 = model(inputs, return_acts=True)
        
        loss = criterion(outputs.squeeze(1), targets)
        epoch_loss += loss.item()
        
        hebbian_update(model.fc1, inp_acts, hid_acts, lr=lr_hid, clip_val=clip_val)
        delta_rule_update(model.fc2, hid_acts, outputs, targets, lr=lr_out, clip_val=clip_val)
    
    avg_loss = epoch_loss / len(train_loader)
    train_losses.append(avg_loss)
    mse_val, rmse_val, r2_val, mae_val, mape_val, preds_final, trues_final, spike_count1, spike_count2 = evaluate(model, test_loader, scaler_y)
    mse_list.append(mse_val)
    rmse_list.append(rmse_val)
    r2_list.append(r2_val)
    mae_list.append(mae_val)
    print(f"[Epoch {epoch+1:3d}/{num_epochs}] Training loss: {avg_loss:.4f}")
    stop, best_mae = early_stopping(avg_loss, mae_val)
    if stop:
        print(f"Early stopping at epoch {epoch+1}. Best MAE: {best_mae:.4f}")
        break

end_time = time.time()
# Total execution time
total_time = end_time - start_time
print(f"\nTotal program execution time: {total_time:.4f} sekund")

mse, rmse, r2, mae, mape, preds_final, trues_final, spike_count1, spike_count2 = evaluate(model, test_loader, scaler_y)

print("\nResults on the test set:")
print(f" MSE  = {mse:.4f}")
print(f" RMSE  = {rmse:.4f}")
print(f" R^2  = {r2:.4f}")
print(f" MAE  = {mae:.4f}")
print(f" MAPE  = {mape:.4f}")

# Input interference testing
noise_levels_input, differences_input = test_input_perturbation(model, test_loader, scaler_y)

# Weight Interference Testing
noise_levels_weight, differences_weight = test_weight_perturbation(model, test_loader, scaler_y)

# -------------------------------------------------
# VISUALIZATION OF TRAINING AND PREDICTION PROCESS
# -------------------------------------------------

plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Training Loss (MSE)', color='blue')
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("SNN training process (local learning)")
plt.grid(True)
plt.legend()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(trues_final, label='Actual SCP values', color='green')
plt.plot(preds_final, label='SCP predictions', color='red', linestyle='--')
plt.xlabel("Sample index in the test")
plt.ylabel("SCP")
plt.title("Comparison of predictions vs. actual values (test set)")
plt.grid(True)
plt.legend()
plt.show()

epochs =  range(1, len(mse_list) + 1)

plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.plot(epochs, mse_list, label='MSE', color='blue')
plt.title('MSE on the test set')
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.grid()

plt.subplot(2, 2, 2)
plt.plot(epochs, rmse_list, label='RMSE', color='orange')
plt.title('RMSE on the test set')
plt.xlabel('Epoch')
plt.ylabel('RMSE')
plt.grid()

plt.subplot(2, 2, 3)
plt.plot(epochs, r2_list, label='R²', color='green')
plt.title('R² on the test set')
plt.xlabel('Epoch')
plt.ylabel('R²')
plt.grid()

plt.subplot(2, 2, 4)
plt.plot(epochs, mae_list, label='MAE', color='red')
plt.title('MAE n the test set')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.grid()

plt.tight_layout()
plt.show()


results_df = pd.DataFrame({
    "True_SCP": trues_final,
    "Pred_SCP": preds_final
})
print("\nFirst 5 lines of prediction results:")
print(results_df.head(5))

df_results = pd.DataFrame({'Actual': trues_final, 'Predicted': preds_final})
df_results.to_csv('Predictions_SNN_SCP.csv', index=False)

print("Training completed. Results saved in the Predictions_SNN_SCP.csv file")
