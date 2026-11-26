import numpy as np
import torch
from torch import nn
from sklearn.datasets import make_classification, load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
from pathlib import Path
import hashlib

rng = np.random.default_rng(42)
torch.manual_seed(42)
torch.set_num_threads(2)
X, y = make_classification(n_samples=2000, n_features=2,
    n_informative=2, n_redundant=0, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3,
    random_state=42, stratify=y)

def evaluate(x, labels):
    model = LogisticRegression().fit(x, labels)
    pred = model.predict(Xte)
    print('accuracy:', accuracy_score(yte, pred))
    print(confusion_matrix(yte, pred))
    return model

print('Clean:')
teacher = evaluate(Xtr, ytr)
poisoned = Xtr.copy()
idx = rng.permutation(len(Xtr))
# Подменяем признаки объектов признаками объектов другого класса.
for i in idx[:int(.4 * len(idx))]:
    candidates = np.flatnonzero(ytr != ytr[i])
    poisoned[i] = Xtr[rng.choice(candidates)]
print('Feature poisoning:')
evaluate(poisoned, ytr)

# ЧАСТЬ 2. Label Poisoning
for fraction in (0, .1, .3, .45):
    labels = ytr.copy()
    selected = idx[:int(fraction * len(idx))]
    labels[selected] = 1 - labels[selected]
    print('Label poisoning:', fraction)
    evaluate(Xtr, labels)

# ЧАСТЬ 3. Adversarial Examples (FGSM)
digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target, dtype=torch.long)
a, b = train_test_split(np.arange(len(x)), test_size=.3,
    random_state=42, stratify=digits.target)
net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.Adam(net.parameters(), lr=.01)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(80):
    opt.zero_grad()
    loss = loss_fn(net(x[a]), y[a])
    loss.backward()
    opt.step()
net.eval()
xt, yt = x[b], y[b]
with torch.no_grad():
    clean = net(xt).argmax(1)
correct = clean.eq(yt)
print('Clean accuracy:', correct.float().mean().item())
for eps in (.05, .1, .2):
    z = xt.clone().requires_grad_(True)
    grad, = torch.autograd.grad(loss_fn(net(z), yt), z)
    adv = (z + eps * grad.sign()).clamp(0, 1).detach()
    noise = (xt + eps * (2 * torch.rand_like(xt) - 1)).clamp(0, 1)
    with torch.no_grad():
        pa = net(adv).argmax(1)
        pn = net(noise).argmax(1)
    print(eps, 'FGSM accuracy', pa.eq(yt).float().mean().item(),
          'noise accuracy', pn.eq(yt).float().mean().item(),
          'attack success', pa[correct].ne(yt[correct]).float().mean().item())
fig, axes = plt.subplots(1, 2)
axes[0].imshow(xt[0].reshape(8, 8), cmap='gray', vmin=0, vmax=1)
axes[0].set_title(f'Clean: {clean[0].item()}')
axes[1].imshow(adv[0].reshape(8, 8), cmap='gray', vmin=0, vmax=1)
axes[1].set_title(f'FGSM: {pa[0].item()}')
fig.savefig('fgsm.png'); plt.close(fig)

# ЧАСТЬ 4. Model Extraction (локальный учитель)
queries = rng.uniform(Xtr.min(axis=0), Xtr.max(axis=0), size=(2000, 2))
for budget in (20, 100, 500, 2000):
    q = queries[:budget]
    answers = teacher.predict(q)
    if len(np.unique(answers)) < 2:
        continue
    student = LogisticRegression().fit(q, answers)
    print('Budget:', budget, 'fidelity:',
          accuracy_score(teacher.predict(Xte), student.predict(Xte)),
          'accuracy:', accuracy_score(yte, student.predict(Xte)))

# ЧАСТЬ 5. Model Inversion (прототип класса, не исходная запись)
prototype = torch.full((1, 64), .5, requires_grad=True)
optimizer = torch.optim.Adam([prototype], lr=.05)
target = torch.tensor([3])
for step in range(150):
    optimizer.zero_grad()
    loss = loss_fn(net(prototype), target) + .01 * prototype.square().mean()
    prototype.grad, = torch.autograd.grad(loss, prototype)
    optimizer.step()
    with torch.no_grad():
        prototype.clamp_(0, 1)
with torch.no_grad():
    print('Prototype probability:', net(prototype).softmax(1)[0, 3].item())
plt.imshow(prototype.detach().reshape(8, 8), cmap='gray', vmin=0, vmax=1)
plt.title('Synthetic class prototype'); plt.savefig('prototype.png'); plt.close()

# ЧАСТЬ 6. Membership Inference
# Намеренно склонная к переобучению модель; шумные метки.
mx, my = make_classification(n_samples=1200, n_features=20,
    n_informative=5, flip_y=.2, random_state=42)
ma, mb, ya, yb = train_test_split(mx, my, test_size=.5, random_state=42)
tree = DecisionTreeClassifier(random_state=42).fit(ma, ya)
# Используем вероятность истинной метки, известной в учебном опыте.
sa = tree.predict_proba(ma)[np.arange(len(ya)), ya]
sb = tree.predict_proba(mb)[np.arange(len(yb)), yb]
truth = np.r_[np.ones(len(sa)), np.zeros(len(sb))]
scores = np.r_[sa, sb]
print('Membership ROC AUC:', roc_auc_score(truth, scores))
print('Member/nonmember mean:', sa.mean(), sb.mean())

# ЧАСТЬ 7. Проверка целостности модели
path = Path('weights.pt')
torch.save(net.state_dict(), path)
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
expected = digest(path)  # В реальной системе хранится в доверенной области.
def verified_load(file, expected_hash):
    if digest(file) != expected_hash:
        raise ValueError('Integrity check failed')
    return torch.load(file, weights_only=True, map_location='cpu')
net.load_state_dict(verified_load(path, expected))
print('Original verified')
modified = Path('weights_modified.pt')
modified.write_bytes(path.read_bytes() + b'changed')
try:
    verified_load(modified, expected)
except ValueError as exc:
    print('Rejected:', exc)
