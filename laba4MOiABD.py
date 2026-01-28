import numpy as np
import matplotlib.pyplot as plt

class NeuralNetwork:
    def __init__(self, layers, learning_rate=0.01):

        self.layers = layers
        self.learning_rate = learning_rate

        self.weights = []
        self.biases = []
        
        for i in range(len(layers) - 1):

            weight = np.random.randn(layers[i], layers[i+1]) * 0.1
            bias = np.zeros((1, layers[i+1]))
            self.weights.append(weight)
            self.biases.append(bias)
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forward(self, X):
        self.activations = [X]
        self.z_values = []
        
        current_activation = X
        
        for i in range(len(self.weights)):
            z = np.dot(current_activation, self.weights[i]) + self.biases[i]
            self.z_values.append(z)
            
            if i == len(self.weights) - 1:
                current_activation = self.sigmoid(z)
            else:
                current_activation = self.sigmoid(z)
            
            self.activations.append(current_activation)
        
        return current_activation
    
    def backward(self, X, y, output):
        m = X.shape[0]

        self.deltas = [None] * len(self.weights)

        error = output - y
        self.deltas[-1] = error * self.sigmoid_derivative(output)

        for i in range(len(self.weights) - 2, -1, -1):
            delta = np.dot(self.deltas[i+1], self.weights[i+1].T) * self.sigmoid_derivative(self.activations[i+1])
            self.deltas[i] = delta

        for i in range(len(self.weights)):

            dW = np.dot(self.activations[i].T, self.deltas[i]) / m
            db = np.sum(self.deltas[i], axis=0, keepdims=True) / m

            self.weights[i] -= self.learning_rate * dW
            self.biases[i] -= self.learning_rate * db
    
    def train(self, X, y, epochs, verbose=True):
        self.loss_history = []
        
        for epoch in range(epochs):
            output = self.forward(X)
            
            loss = np.mean((output - y) ** 2)
            self.loss_history.append(loss)

            self.backward(X, y, output)
            
            if verbose and epoch % 1000 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.6f}")
    
    def predict(self, X):
        output = self.forward(X)
        return (output > 0.5).astype(int)
    
    def accuracy(self, X, y):
        predictions = self.predict(X)
        return np.mean(predictions == y)

def demonstrate_neural_network():
    np.random.seed(42)

    class0 = np.random.randn(50, 2) * 0.5

    class1 = np.random.randn(50, 2) * 0.5 + 2

    X = np.vstack([class0, class1])
    y = np.vstack([np.zeros((50, 1)), np.ones((50, 1))])
    
    indices = np.random.permutation(100)
    X = X[indices]
    y = y[indices]

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    print("Форма данных:")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")
    
    nn = NeuralNetwork(layers=[2, 4, 1], learning_rate=0.1)

    print("\nНачало обучения:")
    nn.train(X_train, y_train, epochs=10000, verbose=True)

    train_accuracy = nn.accuracy(X_train, y_train)
    test_accuracy = nn.accuracy(X_test, y_test)
    
    print(f"\nТочность на обучающей выборке: {train_accuracy:.2%}")
    print(f"Точность на тестовой выборке: {test_accuracy:.2%}")

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.scatter(class0[:, 0], class0[:, 1], c='red', label='Класс 0')
    plt.scatter(class1[:, 0], class1[:, 1], c='blue', label='Класс 1')
    plt.title('Исходные данные')
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(nn.loss_history)
    plt.title('История ошибок при обучении')
    plt.xlabel('Эпоха')
    plt.ylabel('Ошибка (MSE)')
    plt.grid(True)

    plt.subplot(1, 3, 3)

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                         np.arange(y_min, y_max, 0.1))

    Z = nn.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.4, cmap=plt.cm.RdYlBu)

    test_predictions = nn.predict(X_test)
    correct = test_predictions.flatten() == y_test.flatten()
    
    plt.scatter(X_test[correct, 0], X_test[correct, 1], 
                c=y_test[correct].flatten(), cmap=plt.cm.RdYlBu, 
                edgecolors='black', label='Правильно')
    plt.scatter(X_test[~correct, 0], X_test[~correct, 1], 
                c=y_test[~correct].flatten(), cmap=plt.cm.RdYlBu, 
                edgecolors='red', linewidths=2, label='Неправильно')
    
    plt.title('Результаты классификации')
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

    print("\nДемонстрация работы сети:")
    print("Входные данные -> Предсказание -> Фактический класс")
    for i in range(5):
        prediction = nn.predict(X_test[i:i+1])[0, 0]
        actual = y_test[i, 0]
        print(f"{X_test[i]} -> {prediction} -> {actual}")

if __name__ == "__main__":
    demonstrate_neural_network()