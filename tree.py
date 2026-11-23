import numpy as np

class tree:
    def __init__(self, max_depth=3):
        self.max_depth = max_depth

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.root = self.build(X, y, 0)
        return self

    def build(self, X, y, depth):
        node = {"value": self.leaf(y)}
        if depth == self.max_depth or len(np.unique(y)) == 1:
            return node

        best_loss = self.loss(y)
        best_split = None

        for feature in range(X.shape[1]):
            values = np.unique(X[:, feature])
            for threshold in (values[:-1] + values[1:]) / 2:
                left = X[:, feature] <= threshold
                right = ~left
                loss = (left.sum() * self.loss(y[left])
                        + right.sum() * self.loss(y[right])) / len(y)
                if loss < best_loss:
                    best_loss = loss
                    best_split = feature, threshold, left

        if best_split is not None:
            feature, threshold, left = best_split
            node["feature"] = feature
            node["threshold"] = threshold
            node["left"] = self.build(X[left], y[left], depth + 1)
            node["right"] = self.build(X[~left], y[~left], depth + 1)

        return node

    def predict_one(self, row, node):
        if "feature" not in node:
            return node["value"]
        if row[node["feature"]] <= node["threshold"]:
            return self.predict_one(row, node["left"])
        return self.predict_one(row, node["right"])

    def predict(self, X):
        return np.array([self.predict_one(row, self.root) for row in np.asarray(X)])\
    
    def loss(self, y): ...

    def leaf(self, y): ...


class treeRegr(tree):
    def loss(self, y):
        return np.var(y)

    def leaf(self, y):
        return np.mean(y)


class treeClf(tree):
    def loss(self, y):
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1 - np.sum(p ** 2)

    def leaf(self, y):
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]
    


class RandomForestRegr:
    tree_class = treeRegr

    def __init__(self, n_estimators=20, max_depth=3):
        self.n_estimators = n_estimators
        self.max_depth = max_depth

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.trees = []
        self.features = []

        for _ in range(self.n_estimators):
            rows = np.random.choice(len(X), len(X), replace=True)
            features = np.random.choice(
                X.shape[1], max(1, int(np.sqrt(X.shape[1]))), replace=False)
            model = self.tree_class(self.max_depth)
            model.fit(X[rows][:, features], y[rows])
            self.trees.append(model)
            self.features.append(features)

        return self

    def predictions(self, X):
        X = np.asarray(X)
        return np.array([model.predict(X[:, features])
                         for model, features in zip(self.trees, self.features)])

    def predict(self, X):
        return self.predictions(X).mean(axis=0)


class RandomForestClf(RandomForestRegr):
    tree_class = treeClf

    def predict(self, X):
        predictions = self.predictions(X)
        result = []
        for column in predictions.T:
            values, counts = np.unique(column, return_counts=True)
            result.append(values[np.argmax(counts)])
        return np.array(result)
    

class GradientBoostingRegr:
    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=2):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.initial = np.mean(y)
        prediction = np.full(len(y), self.initial)
        self.trees = []

        for _ in range(self.n_estimators):
            model = treeRegr(self.max_depth)
            model.fit(X, y - prediction)
            prediction += self.learning_rate * model.predict(X)
            self.trees.append(model)

        return self

    def predict(self, X):
        prediction = np.full(len(X), self.initial)
        for model in self.trees:
            prediction += self.learning_rate * model.predict(X)
        return prediction
    

class GradientBoostingClf:
    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=2):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def fit(self, X, y):
        X = np.asarray(X)
        self.classes, y = np.unique(y, return_inverse=True)
        score = np.zeros(len(y))
        self.trees = []

        for _ in range(self.n_estimators):
            model = treeRegr(self.max_depth)
            model.fit(X, y - self.sigmoid(score))
            score += self.learning_rate * model.predict(X)
            self.trees.append(model)

        return self

    def predict(self, X):
        score = np.zeros(len(X))
        for model in self.trees:
            score += self.learning_rate * model.predict(X)
        return self.classes[(score > 0).astype(int)]