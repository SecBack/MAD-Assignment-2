import numpy as np
import linreg
import matplotlib.pyplot as plt

def rmse(t: np.ndarray, tp: np.ndarray):
    return float(np.sqrt(np.mean(np.abs(t - tp) **2)))

# load data
train_data = np.loadtxt("boston_train.csv", delimiter=",")
test_data = np.loadtxt("boston_test.csv", delimiter=",")
X_train, t_train = train_data[:,:-1], train_data[:,-1]
X_test, t_test = test_data[:,:-1], test_data[:,-1]

# make sure that we have N-dimensional Numpy arrays (ndarray)
t_train = t_train.reshape((len(t_train), 1))
t_test = t_test.reshape((len(t_test), 1))
#print("Number of training instances: %i" % X_train.shape[0])
#print("Number of test instances: %i" % X_test.shape[0])
#print("Number of features: %i" % X_train.shape[1])

# fit linear regression model using all features
model_all = linreg.LinearRegression()
alpha = t_train **2
model_all.fit(X_train, t_train, alpha)
print("every parameter weights:\n", model_all.w)

# compute test predictions
pred = model_all.predict(X_test)
#print("predictions:\n", pred_all)

# compute the error for single and all
error = rmse(t_test, pred)
print("all error: ", error)

plt.scatter(t_test.ravel(), pred.ravel())
plt.title("All parameters")
plt.xlabel("Actual prices")
plt.ylabel("Predicted prices")
plt.show()