import numpy as np
import matplotlib.pyplot as plt

def poly_features(x: np.ndarray, degree: int) -> np.ndarray:
    # X has shape (N, degree + 1)
    return np.column_stack([x ** d for d in range(degree + 1)])

def fit_reg(X: np.ndarray, t: np.ndarray, lam: float) -> np.ndarray:
    D = X.shape[1]
    I = np.eye(D)
    w = np.linalg.inv(X.T @ X + lam * I) @ X.T @ t

    return w

def predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return X @ w

def loocv(X: np.ndarray, t: np.ndarray, lam: float) -> float:
    N = X.shape[0]
    errors = []

    for i in range(N):
        X_val = X[i:i+1]
        t_val = t[i:i+1]

        X_train = np.delete(X, i, axis=0)
        t_train = np.delete(t, i, axis=0)

        w = fit_reg(X_train, t_train, lam)
        t_pred = predict(X_val, w)

        errors.append(((t_val - t_pred) ** 2).item())

    return np.mean(errors)

  
raw = np.genfromtxt('men-olympics-100.txt', delimiter=' ')
x = raw[:, 0]                 # shape (27,)
t = raw[:, 1].reshape(-1, 1)  # shape (27, 1)
print("x:", x.shape)
print("t:", t.shape)

X = poly_features(x, 4)

lambdas = np.logspace(-8, 0, 100, base=10)
losses = [loocv(X, t, lam) for lam in lambdas]

best_idx = int(np.argmin(losses))
best_lam = lambdas[best_idx]
best_loss = losses[best_idx]

print("lam=%.10f and loss=%.10f" % (best_lam, best_loss))

w_no_reg = fit_reg(X, t, lam=0.0)
w_best = fit_reg(X, t, lam=best_lam)

np.set_printoptions(precision=10, suppress=False)
print("no regularization):\n", w_no_reg)
print("best lambda\n", w_best)

plt.xscale("log")
plt.xlabel(r"$\lambda$")
plt.ylabel("LOOCV Error (MSE)")
plt.title(r"4st-Order Polynomial: LOOCV Error vs. $\lambda$")
plt.plot(lambdas, losses)
plt.show()