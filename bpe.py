import os
import re
import tkinter as tk
import tiktoken
import torch
from tkinter import filedialog, messagebox

# File setup (preferrably .txt)
root = tk.Tk()
root.withdraw()

selected_file = filedialog.askopenfilename(
    title="Select a .txt file", 
    filetypes=[("Text files", "*.txt")]
)

with open(selected_file, "r") as f:
    raw_text = f.read()
print("Total number of characters:", len(raw_text))

# Tokenization using tiktoken and the same model as GPT-4o-mini.
encoding = tiktoken.encoding_for_model("gpt2")
ids = encoding.encode(raw_text)

tensor_tokens = torch.tensor(ids, dtype=torch.long)
torch.save(tensor_tokens, f"{selected_file}-bpe-tokenized.pt")

# Output statistics to the console.
print("Total number of tokens:", len(ids))
print(f"Saved information to {selected_file}-bpe-tokenized.pt!")
