import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt

# File setup
tk.Tk().withdraw()

selected_file = filedialog.askopenfilename(
    title="Select a PyTorch file WITH ENCODING", filetypes=[("PyTorch files", "*.pt")]
)

if not selected_file:
    raise ValueError("No file selected. Exiting.")

# ==========================================
# 1. CONFIGURATION (Adjust based on your hardware)
# ==========================================
BATCH_SIZE = 32        # Number of text chunks processed at once.
BLOCK_SIZE = 128       # Max context length (how far back the model looks).
N_EMBD = 128           # Size of token vector representations.
N_HEAD = 4             # Number of attention heads. 
N_LAYER = 4            # Number of transformer blocks.
VOCAB_SIZE = 50257     # Strict requirement for GPT-2 tokenizers.
LEARNING_RATE = 3e-4   # Standard optimizer step speed.
MAX_ITERS = 1000       # How many training batches to run.
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Using device: {DEVICE}")

# ==========================================
# 2. DATA PIPELINE (90% Train / 10% Validation).
# ==========================================
class TokenDataset(Dataset):
    def __init__(self, tokens, block_size):
        self.tokens = tokens
        self.block_size = block_size

    def __len__(self):
        return len(self.tokens) - self.block_size

    def __getitem__(self, idx):
        chunk = self.tokens[idx : idx + self.block_size + 1]
        return chunk[:-1], chunk[1:]

# Load the actual tensor from the file path and ensure Long dtype.
all_tokens = torch.load(selected_file).long()
print(f"Loaded {len(all_tokens)} total tokens.")

# Shrink BLOCK_SIZE automatically if the text file is short.
val_len = int(0.1 * len(all_tokens))
if val_len <= BLOCK_SIZE:
    BLOCK_SIZE = max(4, val_len - 2)
    print(f"Dataset is small — automatically lowered BLOCK_SIZE to {BLOCK_SIZE}.")

# Splits the tokens into training and validation datasets.
split_idx = int(0.9 * len(all_tokens))
# The training dataset is 90%, including from 0 to 90%.
train_dataset = TokenDataset(all_tokens[:split_idx], BLOCK_SIZE)
# The validation dataset is 10%, including from 90% to the end.
val_dataset = TokenDataset(all_tokens[split_idx:], BLOCK_SIZE)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 3. THE TRANSFORMER ARCHITECTURE (Self-Attention)
# ==========================================
class SelfAttentionHead(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        
        # Compute attention scores (affinities)
        wei = q @ k.transpose(-2, -1) * (N_EMBD // N_HEAD) # (B, T, T)
        # Prevent the model from looking into the future (causal mask)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        
        v = self.value(x)  # (B, T, head_size)
        return wei @ v     # (B, T, head_size)

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([SelfAttentionHead(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(N_EMBD, N_EMBD)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(out)

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(VOCAB_SIZE, N_EMBD)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[TransformerBlock(N_EMBD, n_head=N_HEAD) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, VOCAB_SIZE)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx) # (B, T, N_EMBD)
        pos_emb = self.position_embedding_table(torch.arange(T, device=DEVICE)) # (T, N_EMBD)
        x = tok_emb + pos_emb # (B, T, N_EMBD)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x) # (B, T, VOCAB_SIZE)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

# Instantiate the model
model = LanguageModel().to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 4. THE TRAINING LOOP & LOSS LOGGING
# ==========================================
@torch.no_grad()
def estimate_val_loss(eval_iters=10):
    model.eval()
    val_iter = iter(val_loader)
    losses = []
    for _ in range(eval_iters):
        try:
            vx, vy = next(val_iter)
        except StopIteration:
            val_iter = iter(val_loader)
            vx, vy = next(val_iter)
        vx, vy = vx.to(DEVICE), vy.to(DEVICE)
        _, v_loss = model(vx, vy)
        losses.append(v_loss.item())
    model.train()
    return sum(losses) / len(losses)

print("Starting training...")
model.train()
train_iter = iter(train_loader)

eval_steps = []
train_losses = []
val_losses = []

for step in range(MAX_ITERS):
    try:
        xb, yb = next(train_iter)
    except StopIteration:
        train_iter = iter(train_loader)
        xb, yb = next(train_iter)

    xb, yb = xb.to(DEVICE), yb.to(DEVICE)

    # Evaluate the loss
    logits, loss = model(xb, yb)

    # Backpropagation
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    # Log both losses every 50 steps (and on the final step)
    if step % 50 == 0 or step == MAX_ITERS - 1:
        val_loss = estimate_val_loss()
        eval_steps.append(step)
        train_losses.append(loss.item())
        val_losses.append(val_loss)
        print(f"Step {step:4d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f}")

# Save the finished brain weights
weights_path = f"{selected_file}.pth"
torch.save(model.state_dict(), weights_path)
print(f"Training complete! Model weights saved to '{weights_path}'")

# ==========================================
# 5. PLOT & SAVE THE LOSS GRAPH
# ==========================================
plt.figure(figsize=(10, 5))
plt.plot(eval_steps, train_losses, label="Training Loss", color="#1f77b4", linewidth=2)
plt.plot(eval_steps, val_losses, label="Validation Loss", color="#ff7f0e", linewidth=2, linestyle="--")
plt.title("LLM Training vs. Validation Loss")
plt.xlabel("Training Steps")
plt.ylabel("Cross-Entropy Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

graph_path = f"{selected_file}_loss_curve.png"
plt.savefig(graph_path, dpi=300)
print(f"Loss graph saved to '{graph_path}'")
plt.show()
