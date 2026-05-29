import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error


def f(x):
    return np.sin(np.pi * x)

x_plot = np.linspace(-1, 1, 100)
y_true = f(x_plot)


n_trials = 1000
n_samples = 2
errors_no_reg = []
errors_reg = []
all_preds_no_reg = []
all_preds_reg = []

for _ in range(n_trials):
    
    x_train = np.random.uniform(-1, 1, n_samples)
    y_train = f(x_train)
    x_train = x_train.reshape(-1, 1)
    
    model_no_reg = LinearRegression()
    model_no_reg.fit(x_train, y_train)
    y_pred_no_reg = model_no_reg.predict(x_plot.reshape(-1, 1))
    all_preds_no_reg.append(y_pred_no_reg)
    errors_no_reg.append(mean_squared_error(y_true, y_pred_no_reg))
    
    model_reg = Ridge(alpha=1.0)
    model_reg.fit(x_train, y_train)
    y_pred_reg = model_reg.predict(x_plot.reshape(-1, 1))
    all_preds_reg.append(y_pred_reg)
    errors_reg.append(mean_squared_error(y_true, y_pred_reg))

E_out_no_reg = np.mean(errors_no_reg)
E_out_reg = np.mean(errors_reg)

print(f"E_out (ไม่มี regularization): {E_out_no_reg:.2f}")
print(f"E_out (มี regularization): {E_out_reg:.2f}")

mean_pred_no_reg = np.mean(all_preds_no_reg, axis=0)
mean_pred_reg = np.mean(all_preds_reg, axis=0)

bias2_no_reg = np.mean((mean_pred_no_reg - y_true) ** 2)
bias2_reg = np.mean((mean_pred_reg - y_true) ** 2)

var_no_reg = np.mean(np.var(all_preds_no_reg, axis=0))
var_reg = np.mean(np.var(all_preds_reg, axis=0))

print(f"Bias^2 (ไม่มี regularization): {bias2_no_reg:.2f}")
print(f"Variance (ไม่มี regularization): {var_no_reg:.2f}")
print(f"Bias^2 (มี regularization): {bias2_reg:.2f}")
print(f"Variance (มี regularization): {var_reg:.2f}")

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for y_pred in all_preds_no_reg:
    plt.plot(x_plot, y_pred, color='gray', alpha=0.3)
plt.plot(x_plot, y_true, color='blue', linewidth=2, label='sin(pi x)')
plt.title('without regularization')
plt.xlabel('x')
plt.ylabel('y')

plt.subplot(1, 2, 2)
for y_pred in all_preds_reg:
    plt.plot(x_plot, y_pred, color='gray', alpha=0.3)
plt.plot(x_plot, y_true, color='blue', linewidth=2, label='sin(pi x)')
plt.title('with regularization')
plt.xlabel('x')
plt.ylabel('y')

plt.tight_layout()
plt.show()


plt.figure(figsize=(12, 5))


plt.subplot(1, 2, 1)
std_no_reg = np.std(all_preds_no_reg, axis=0)
plt.fill_between(x_plot, mean_pred_no_reg - std_no_reg, mean_pred_no_reg + std_no_reg, color='gray', alpha=0.3)
plt.plot(x_plot, mean_pred_no_reg, color='red', linewidth=2, label='ḡ(x)')
plt.plot(x_plot, y_true, color='blue', linewidth=2, label='sin(πx)')
plt.title('without regularization')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.text(-1, 1.1, f"bias = {bias2_no_reg:.2f}", fontsize=10)
plt.text(-1, 0.95, f"var = {var_no_reg:.2f}", fontsize=10)


plt.subplot(1, 2, 2)
std_reg = np.std(all_preds_reg, axis=0)
plt.fill_between(x_plot, mean_pred_reg - std_reg, mean_pred_reg + std_reg, color='gray', alpha=0.3)
plt.plot(x_plot, mean_pred_reg, color='red', linewidth=2, label='ḡ(x)')
plt.plot(x_plot, y_true, color='blue', linewidth=2, label='sin(πx)')
plt.title('with regularization')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.text(-1, 1.1, f"bias = {bias2_reg:.2f}", fontsize=10)
plt.text(-1, 0.95, f"var = {var_reg:.2f}", fontsize=10)

plt.tight_layout()
plt.show()