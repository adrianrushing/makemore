import random
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Qt5Agg")  # Forces a separate Qt window

words = open("names.txt", "r").read().splitlines()
print(f"Num words={len(words)}")
ex_wrds = words[:8]
# print(ex_wrds)


chars = sorted(list(set("".join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}
# print(itos)


block_size = 3


# training/validate/test
def build_dataset(words):
    block_size = 3
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]
    X = torch.tensor(X)
    Y = torch.tensor(Y)
    print(X.shape, Y.shape)
    return X, Y


random.seed(42)
random.shuffle(words)

# print(len(words))
n1 = int(0.8 * len(words))
# print(len(words[:n1]))
n2 = int(0.9 * len(words))
# print(len(words[:n2]))

# len(words[:n1])
# len(words[n1:n2])
# len(words[n2:])

Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xtr, Yte = build_dataset(words[n2:])

# Building lookup table
# Using embedding table
C = torch.randn((27, 2))
C[5]  # Row index of 5
C[[5, 6, 7]]  # index list of rows
# Read more on pytorch indexing
emb = C[Xtr]
print(emb.shape)
# HIDDEN LAYER
# 3*2=6
# 3 is block_size
W1 = torch.randn((block_size * 2, 100))
b1 = torch.randn(100)
emb @ W1 + b1
# Not dynamic to block_size
torch.cat([emb[:, 0, :], emb[:, 1, :], emb[:, 2, :]], 1)
# Dyanmic to block size
torch.cat(torch.unbind(emb, 1), 1)
emb.view(32, 6) @ W1 + b1
h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
W2 = torch.randn((100, 27))
b2 = torch.randn(27)
parameters = [C, W1, b1, W2, b2]
sum(p.nelement() for p in parameters)
# logits = h @ W2 + b2
# counts = logits.exp()
# prob = counts / counts.sum(1, keepdim=True)
# print(prob.shape)
# loss = -prob[torch.arange(32), Y].log().mean()
# loss = F.cross_entropy(logits, Ytr)
# sum(p.nelement() for p in parameters)
hdn_lyr_sz = 300
g = torch.Generator().manual_seed(2147483647)
C = torch.randn((27, 2), generator=g)
W1 = torch.randn((block_size * 2, hdn_lyr_sz), generator=g)
b1 = torch.randn(hdn_lyr_sz, generator=g)
W2 = torch.randn((hdn_lyr_sz, 27), generator=g)
b2 = torch.randn(27, generator=g)
parameters = [C, W1, b1, W2, b2]
sum(p.nelement() for p in parameters)

for p in parameters:
    p.requires_grad = True

lre = torch.linspace(-3, 0, 1000)
lrs = 10**lre

lri = []
lossi = []
stepi = []

for i in range(50_000):
    # Minibatch construct
    ix = torch.randint(0, Xtr.shape[0], (32,))

    # forward pass
    emb = C[Xtr[ix]]
    h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, Ytr[ix])

    # backward pass
    for p in parameters:
        p.grad = None
    loss.backward()
    # lr = lrs[i]
    lr = 0.1

    # track stats
    # lri.append(lre[i])
    stepi.append(i)
    lossi.append(loss.item())

    # UPDATE
    for p in parameters:
        p.data += -lr * p.grad

print(loss.item())

plt.plot(stepi, lossi)
plt.show()

emb = C[Xtr]
h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits, Ytr)
loss.item()
