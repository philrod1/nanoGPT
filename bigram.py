
import torch     # Using torch tensor so we can put it on the GPU
import torch.nn as nn
import torch.nn.functional as F # for the loss function

# Hyperparameters
batch_size = 64    # how many independent sequences will we process in parallel?
block_size = 258   # what is the maximum context length for predictions?
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embed = 384       # size of the character embedding vectors
dropout_rate = 0.2  # Regularisation 'trick' to prevent overfitting
n_heads = 6         # number of attention heads in the multi-head attention layer
n_layers = 6        # number of transformer blocks
# ------------

torch.manual_seed(1337)

print(f"Using device: {device}")

# Read the tiny Shakespeare text file
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Create a set of all unique characters in the text (the vocabulary)
chars = sorted(list(set(text)))
vocab_size = len(chars)

# Create mappings from characters to integers and vice versa
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]  # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l])  # decoder: take a list of integers, output a string

# Encode the input text to integers
data = torch.tensor(encode(text), dtype=torch.long)  # embedding layers and loss (e.g. CrossEntropyLoss) expect torch.long

# Split the data into train and validation sets
n = int(0.9*len(data)) # first 90% will be train
train_data = data[:n]
val_data = data[n:]

# Load the data in batches
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)  # Send to device (CPU or GPU)
    return x, y

@torch.no_grad()  # we don't need gradients for evaluation
def estimate_loss():
    out = {}
    model.eval()  # set the model to evaluation mode
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            logits, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()  # set the model back to training mode
    return out

# Head class for self-attention
# Heads represent communication channels between tokens
class Head(nn.Module):
    # Single head of attention
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        # We need to register the lower triangular matrix as a buffer (tril)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)   # (B, T, head_size)
        q = self.query(x) # (B, T, head_size)

        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2, -1) * C**-0.5  # (B, T, head_size) @ (B, head_size, T) --> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # (B, T, T)
        wei = F.softmax(wei, dim=-1)  # (B, T, T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B, T, head_size)
        out = wei @ v     # (B, T, T) @ (B, T, head_size) --> (B, T, head_size)
        return out

# Multi-head self-attention
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        # out = self.proj(out)
        out = self.dropout(out)
        return out

# Feed-forward neural network
# Introduces computational power and non-linearity
class FeedForward(nn.Module):
    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),  # Residual connection
            nn.Dropout(dropout_rate)
        )

    def forward(self, x):
        return self.net(x)

# Represents a Transformer block
class Block(nn.Module):
    # Transformer block: communication followed by computation
    # n_embed: embedding dimension, n_heads: number of attention heads
    def __init__(self, n_embed, n_heads):
        super().__init__()
        head_size = n_embed // n_heads
        self.sa_heads = MultiHeadAttention(num_heads=n_heads, head_size=head_size) # N heads of self-attention
        self.ffwd = FeedForward(n_embed)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.sa_heads(self.ln1(x))  # residual connection
        x = x + self.ffwd(self.ln2(x))      # residual connection
        return x

# Simple Bigram Language Model
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        # self.sa_heads = MultiHeadAttention(num_heads=4, head_size=n_embed//4) # 4 heads of 8self-attention
        # self.ffwd = FeedForward(n_embed)
        # self.lm_head = nn.Linear(n_embed, vocab_size)
        self.blocks = nn.Sequential(*[Block(n_embed, n_heads=n_heads) for _ in range(n_layers)])  # stack of N transformer blocks
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        # idx and targets are both (B, T) tensor of integers
        token_emb = self.token_embedding_table(idx) # (B, T, n_embed)
        position_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T, n_embed)
        x = token_emb + position_emb  # (B, T, n_embed)
        # x = self.sa_heads(x)        # (B, T, n_embed)  Applying one round of multi-headed self-attention
        # x = self.ffwd(x)            # (B, T, n_embed)  Feedforward layer
        x = self.blocks(x)            # (B, T, n_embed)  stack of transformer blocks
        x = self.ln_f(x)              # (B, T, n_embed)  final layer norm
        logits = self.lm_head(x)      # (B, T, C) where C is vocab_size

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            # reshape logits and targets to be 2D tensors for the loss computation
            logits = logits.view(B*T, C)
            targets = targets.view(B*T) # (B*T,)  flatten targets to match logits shape
            # Compute the loss function.  Negative log likelihood loss.
            loss = F.cross_entropy(logits, targets)  

        return logits, loss

    # autoregressive generation
    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # Crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]  # (B, T)
            # get the predictions ignoring the loss because no targets
            logits, _ = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :]  # (B, C)
            # apply softmax to get probabilities from logits
            probs = F.softmax(logits, dim=-1)  # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx

model = BigramLanguageModel()
model = model.to(device) # Send the model to the device (CPU or GPU)

# AdamW optimiser
# which does: weight decay regularisation
# Because: "L2 regularization" is not quite correct for neural networks
# How?: it decouples the weight decay from the gradient update
# Why?: see https://arxiv.org/abs/1711.05101
optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    # every eval_interval iterations evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    # backpropagate the gradients
    optimiser.zero_grad(set_to_none=True)
    loss.backward()  # compute gradients
    optimiser.step() # update parameters

# generate some text after training
context = torch.zeros((1, 1), dtype=torch.long, device=device)  # start with a single zero token, sent to device
generated_indices = model.generate(context, max_new_tokens=500)[0].tolist()  # generate 500 tokens
print(decode(generated_indices))  # decode and print the generated text