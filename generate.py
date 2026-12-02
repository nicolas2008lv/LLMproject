from tkinter import filedialog
import tkinter as tk
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Tokenizer

print("LLM V.01")
prompt = input("Enter your prompt:")

# File setup (preferrably .txt)
tk.Tk().withdraw()

selected_file = filedialog.askopenfilename(
    title="Select a PyTorch file WITH ENCODING", filetypes=[("Text files", "*.pth")]
)

# ==========================================
# 1. EXACT CONFIGURATION FROM TRAINING
# ==========================================
BLOCK_SIZE = 128       
N_EMBD = 128          
N_HEAD = 4            
N_LAYER = 4           
VOCAB_SIZE = 50257     
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

WEIGHTS_PATH = selected_file  
PROMPT = prompt
GENERATION_LENGTH = 100
TEMPERATURE = 0.7  
TOP_K = 40        

# ==========================================
# 2. EXACT ARCHITECTURE FROM TRAINING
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
        k = self.key(x)    
        q = self.query(x)  
        wei = q @ k.transpose(-2, -1) * (C ** -0.5) 
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        v = self.value(x)  
        return wei @ v     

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
        tok_emb = self.token_embedding_table(idx) 
        pos_emb = self.position_embedding_table(torch.arange(T, device=DEVICE)) 
        x = tok_emb + pos_emb 
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x) 
        return logits, None

# ==========================================
# 3. INITIALIZATION & INFERENCE LOOP
# ==========================================
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

model = LanguageModel()

# Load using weights_only=False and strict=False to bypass static 'tril' buffer checks
model.load_state_dict(
    torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=False), 
    strict=False
)
model.to(DEVICE)
model.eval()

input_ids = tokenizer.encode(PROMPT, return_tensors="pt").to(DEVICE)
print(f"--- Generating text from prompt: '{PROMPT.strip()}' ---\n")

with torch.no_grad():
    for _ in range(GENERATION_LENGTH):
        idx_cond = input_ids[:, -BLOCK_SIZE:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / TEMPERATURE
        
        v, _ = torch.topk(logits, TOP_K)
        logits[logits < v[:, [-1]]] = float('-inf')
        
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat((input_ids, next_token), dim=1)

generated_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
print(generated_text)
