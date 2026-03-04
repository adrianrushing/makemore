import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch

import matplotlib
from torch.signal.windows import general_cosine
matplotlib.use('QtAgg')  # Forces a separate Qt window

words = open("names.txt", "r").read().splitlines()

# 26 letters + '.' = 27
# 27 X 27 array for each character
# Rows = first char, cols = second char
# Index into torch arrays by [i, j]
# zero indexed. a[0,0] is the first val

N = torch.zeros((27, 27), dtype=torch.int32)
chars = sorted(list(set(''.join(words))))

# s to i mapping of chars to ints
stoi = {s: i+1 for i, s in enumerate(chars)}
stoi['.'] = 0
itos = {i: s for s, i in stoi.items()}

for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        N[ix1, ix2] += 1

plt.figure(figsize=(16, 16))
plt.imshow(N, cmap='Blues')

for i in range(27):
    for j in range(27):
        chstr = itos[i] + itos[j]
        plt.text(j, i, chstr, ha='center', va='bottom', color='gray')
        plt.text(j, i, str(N[i, j].item()),
                 ha='center', va='top', color='gray')
plt.imshow(N, cmap='Blues')
plt.axis('off')
plt.show()

P = (N+1).float()
# Broadcasting in Pytorch
# Respect this - Andrej
# keepdim very important
P /= P.sum(1, keepdim=True)
g = torch.Generator().manual_seed(2147483647)

for i in range(10):
    out = []
    ix = 0
    while True:

        p = P[ix]

        ix = torch.multinomial(
            p, num_samples=1, replacement=True, generator=g).item()
        out.append(itos[ix])
        if ix == 0:
            break
    print(''.join(out))

log_likelihood = 0.0
n = 0

for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        prob = P[ix1, ix2]
        logprob = torch.log(prob)
        log_likelihood += logprob
        n += 1
        # print(f"{ch1}{ch2}: {prob:.4f} {logprob:.4f}")

print(f'{log_likelihood=}')
nll = -log_likelihood

print(f'{nll=}')
print(f'{nll/n}')

# NN approach instead of distro
# Create training set
xs, ys = [], []
for w in words[:1]:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)

xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()
print(f'num examples: {num}')

xenc = F.one_hot(xs, num_classes=27).float()

W = torch.randn((27, 27))
xenc @ W

# When looking at words[0] (emma)
# (5, 27) @ (27, 1) -> (5,27)

# Exponentiate
# Approximates compile
# Interpret these as log counts AKA logits
logits = xenc @ W
# this is softmax below
counts = logits.exp()
probs = counts / counts.sum(1, keepdims=True)


g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27, 27), generator=g, requires_grad=True).float()

# forward pass
xenc = F.one_hot(xs, num_classes=27).float()
logits = xenc @ W
counts = logits.exp()
probs = counts / counts.sum(1, keepdims=True)
loss = -probs[torch.arange(5), ys].log().mean()
print(loss.item())

# backward pass
W.grad = None  # set grad to 0
loss.backward()

W.data += -0.1 * W.grad
loss = -probs[torch.arange(5), ys].log().mean()
print(loss.item())

# create the dataset
xs, ys = [], []
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)

xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()
print(f'num examples: {num}')

# initialize 'network'
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27, 27), generator=g, requires_grad=True).float()

# gradient descent
for k in range(100):
    # forward pass
    xenc = F.one_hot(xs, num_classes=27).float()
    logits = xenc @ W
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdims=True)
    loss = -probs[torch.arange(num), ys].log().mean()
    print(loss.item())

    # backward pass
    W.grad = None  # set grad to 0
    loss.backward()

    W.data += -50 * W.grad
