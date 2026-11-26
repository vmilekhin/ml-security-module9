import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import torch
import torch.nn as nn

plt.rcParams['font.family'] = 'DejaVu Sans'

# ==========================================
# ЭКСПЕРИМЕНТ 1: Data Poisoning (Изменение признаков)
# (Иллюстрация к слайду 8)
# ==========================================
def experiment_feature_poisoning():
    print("[*] Запуск Эксперимента 1: Отравление признаков (Data Poisoning)...")
    # Генерируем простую линейную зависимость y = 2x
    X, y = make_regression(n_samples=20, n_features=1, noise=2, random_state=42)
    
    # Добавляем "отравленные" точки: смещаем их по оси Y вниз
    X_poison = np.array([[12], [13], [14], [15]])
    y_poison = np.array([3, 4, 3, 5]) # Специально заниженные значения
    
    # Обучаем на чистых данных
    model_clean = LinearRegression().fit(X, y)
    # Обучаем на данных с отравой
    X_combined = np.vstack([X, X_poison])
    y_combined = np.concatenate([y, y_poison])
    model_poisoned = LinearRegression().fit(X_combined, y_combined)
    
    # График
    plt.figure(figsize=(10, 6))
    plt.scatter(X, y, color='teal', label='Исходные данные')
    plt.scatter(X_poison, y_poison, color='indianred', label='Добавленные (отравленные)')
    
    x_plot = np.linspace(0, 16, 100).reshape(-1, 1)
    plt.plot(x_plot, model_clean.predict(x_plot), color='teal', linestyle='--', label='Модель на чистых данных')
    plt.plot(x_plot, model_poisoned.predict(x_plot), color='indianred', label='Модель на отравленных данных')
    
    plt.title("Эксперимент 1: Data Poisoning (Изменение признаков)")
    plt.xlabel("Признак x")
    plt.ylabel("Целевое значение y")
    plt.legend()
    plt.grid(True)
    plt.savefig("exp1_data_poisoning.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("    [+] График сохранен в exp1_data_poisoning.png")

# ==========================================
# ЭКСПЕРИМЕНТ 2: Label Poisoning (Изменение меток)
# (Иллюстрация к слайду 10)
# ==========================================
def experiment_label_poisoning():
    print("[*] Запуск Эксперимента 2: Отравление меток (Label Poisoning)...")
    X, y = make_classification(n_samples=100, n_features=2, n_redundant=0, 
                               n_informative=2, random_state=42, class_sep=1.5)
    
    # Выбираем 15% точек и инвертируем их метки (0 -> 1, 1 -> 0)
    poison_rate = 0.15
    n_poison = int(len(y) * poison_rate)
    poison_indices = np.random.choice(len(y), n_poison, replace=False)
    
    y_poisoned = y.copy()
    y_poisoned[poison_indices] = 1 - y_poisoned[poison_indices] # Инверсия
    
    # Обучаем модель
    clf = LogisticRegression().fit(X, y_poisoned)
    
    # График
    plt.figure(figsize=(10, 6))
    # Рисуем границу решения
    xx, yy = np.meshgrid(np.linspace(X[:,0].min()-1, X[:,0].max()+1, 100),
                         np.linspace(X[:,1].min()-1, X[:,1].max()+1, 100))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.2, cmap='coolwarm')
    
    # Рисуем точки
    plt.scatter(X[y==0][:,0], X[y==0][:,1], color='teal', label='Класс 0 (чистый)')
    plt.scatter(X[y==1][:,0], X[y==1][:,1], color='steelblue', label='Класс 1 (чистый)')
    
    # Отмечаем отравленные точки красным контуром
    plt.scatter(X[poison_indices][:,0], X[poison_indices][:,1], 
                facecolors='none', edgecolors='indianred', s=150, linewidth=2, label='Подменённые метки')
    
    plt.title(f"Эксперимент 2: Label Poisoning (Отравлено {poison_rate*100}% меток)")
    plt.xlabel("Признак 1")
    plt.ylabel("Признак 2")
    plt.legend(loc='upper right')
    plt.savefig("exp2_label_poisoning.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("    [+] График сохранен в exp2_label_poisoning.png")

# ==========================================
# ЭКСПЕРИМЕНТ 3: Adversarial Example (FGSM)
# (Иллюстрация к слайдам 16 и 20)
# ==========================================
def experiment_fgsm():
    print("[*] Запуск Эксперимента 3: Состязательный пример (FGSM)...")
    # Создаем простую 2D задачу для нейросети PyTorch
    X_np, y_np = make_classification(n_samples=100, n_features=2, n_redundant=0, random_state=0)
    X = torch.tensor(X_np, dtype=torch.float32)
    y = torch.tensor(y_np, dtype=torch.float32).unsqueeze(1)
    
    # Простая модель (один линейный слой)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.BCEWithLogitsLoss()
    
    # Обучение
    for _ in range(100):
        optimizer.zero_grad()
        out = model(X)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        
    # Берем одну точку (например, из класса 0) и генерируем FGSM
    x_orig = X[0].clone().detach()
    y_true = y[0]
    
    # Считаем градиент по ВХОДУ
    x_orig.requires_grad = True
    out = model(x_orig)
    loss = loss_fn(out, y_true)
    loss.backward()
    
    # FGSM: x_adv = x + epsilon * sign(gradient)
    epsilon = 1.5
    x_adv = x_orig + epsilon * torch.sign(x_orig.grad)
    x_adv = x_adv.detach()
    
    # Проверяем предсказания
    pred_orig = (torch.sigmoid(model(x_orig)) > 0.5).float().item()
    pred_adv = (torch.sigmoid(model(x_adv)) > 0.5).float().item()
    
    print(f"    Исходный класс: {pred_orig}, после атаки: {pred_adv}")
    
    # График
    plt.figure(figsize=(10, 6))
    # Рисуем границу решения
    w = model.weight.detach().numpy()[0]
    b = model.bias.detach().numpy()[0]
    x_val = np.linspace(X_np[:,0].min()-1, X_np[:,0].max()+1, 100)
    y_val = -(w[0] * x_val + b) / w[1]
    plt.plot(x_val, y_val, 'k--', label='Граница решения')
    plt.fill_between(x_val, y_val, y_val.max()+5, color='indianred', alpha=0.1)
    plt.fill_between(x_val, y_val.min()-5, y_val, color='teal', alpha=0.1)

    plt.scatter(X_np[y_np==0][:,0], X_np[y_np==0][:,1], color='teal', label='Класс A')
    plt.scatter(X_np[y_np==1][:,0], X_np[y_np==1][:,1], color='indianred', label='Класс B')
    
    # Рисуем исходную и состязательную точку
    plt.scatter(x_orig.detach()[0], x_orig.detach()[1], color='teal', s=150, edgecolors='black', zorder=5)
    plt.scatter(x_adv[0], x_adv[1], color='indianred', s=150, edgecolors='black', zorder=5)
    
    # Рисуем стрелку возмущения
    plt.annotate('', xy=(x_adv[0], x_adv[1]), xytext=(x_orig.detach()[0], x_orig.detach()[1]),
                 arrowprops=dict(arrowstyle="->", color="black", lw=2))
    plt.text((x_orig.detach()[0]+x_adv[0])/2, (x_orig.detach()[1]+x_adv[1])/2 + 0.2, 
             'Возмущение (ε)', ha='center')

    plt.title("Эксперимент 3: Adversarial Example (FGSM)")
    plt.xlabel("Признак 1")
    plt.ylabel("Признак 2")
    plt.legend()
    plt.savefig("exp3_fgsm.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("    [+] График сохранен в exp3_fgsm.png")

if __name__ == "__main__":
    experiment_feature_poisoning()
    experiment_label_poisoning()
    experiment_fgsm()
