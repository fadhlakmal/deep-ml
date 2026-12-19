import numpy as np

def majority(y):
    val, counts = np.unique(y, return_counts=True)
    return int(val[np.argmax(counts)])

def gini(y):
    if len(y) == 0:
        return 0.0
    _, c = np.unique(y, return_counts=True)
    p = c / len(y)
    return float(1.0 - np.sum(p**2))

def split(X, y, can):
    n = len(y)
    best = (float("inf"), None, None)

    for i in can:
        col = X[:, i]
        idx = np.argsort(col)
        col_s = col[idx]
        y_s = y[idx]
        col_u = np.unique(col_s)
        thresh = (col_u[:-1] + col_u[1:]) / 2

        for t in thresh:
            l_mask = col_s <= t
            y_r = y_s[~l_mask]
            y_l = y_s[l_mask]
            w_gini = (len(y_l) / n * gini(y_l)) + (len(y_r) / n * gini(y_r))
            if w_gini < best[0]:
                best = (w_gini, i, t)

    return best
    

def build_tree(X, y, depth, max_depth, max_features, rng):
    if depth >= max_depth or len(y) < 2 or np.all(y == y[0]):
        return {"value": majority(y)}

    can = rng.choice(len(X[0]), size=min(max_features, len(X[0])), replace=False)
    _, best_feature, best_thres = split(X, y, can)

    if best_feature is None:
        return {"value": majority(y)}

    l_mask = X[:, best_feature] <= best_thres

    return {
        "feature": best_feature,
        "threshold": best_thres,
        "left": build_tree(X[l_mask], y[l_mask], depth + 1, max_depth, max_features, rng),
        "right": build_tree(X[~l_mask], y[~l_mask], depth + 1, max_depth, max_features, rng)
    }

def pred(node, X):
    if 'value' in node:
        return node['value']
    if X[node['feature']] <= node['threshold']:
        return pred(node['left'], X)
    else:
        return pred(node['right'], X)

def random_forest_fit_predict(X_train, y_train, X_test, n_trees: int = 5, max_depth: int = 3, max_features: int = 2, seed: int = 0):
    """
    Train a random forest classifier and predict on X_test.
    Returns a list of integer class predictions.
    """
    # Your code here
    X_train = np.array(X_train)
    X_test = np.array(X_test)
    y_train = np.array(y_train)
    rng = np.random.RandomState(seed)
    forest = []
    for _ in range(n_trees):
        idx = rng.choice(len(y_train), size=len(y_train), replace=True)
        tree = build_tree(X_train[idx], y_train[idx], 0, max_depth, max_features, rng)
        forest.append(tree)
    ans = []
    for X in X_test:
        preds = []
        for tree in forest:
            preds.append(pred(tree, X))
        ans.append(majority(preds))
    return ans
