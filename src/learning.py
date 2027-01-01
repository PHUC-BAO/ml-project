"""Ba thuật toán dùng chung cho notebook và ứng dụng."""
import numpy as np


def linear_fit(X, y):
    # Thêm cột 1 để học hệ số tự do b trong công thức y = b + Xw.
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def linear_predict(weights, X):
    return np.clip(weights[0] + X @ weights[1:], 0, 100)


def grow_tree(X, y, depth):
    # Tại lá, xác suất nguy cơ bằng tỉ lệ nhãn 1.
    p = y.mean()
    if depth == 0 or len(y) < 60 or p == 0 or p == 1:
        return float(p)

    # Thử các mốc phân vị để tránh duyệt hàng nghìn giá trị liên tục.
    best = 2 * p * (1 - p)
    split = None
    for col in range(X.shape[1]):
        for cut in np.unique(np.percentile(X[:, col], range(10, 100, 10))):
            left = X[:, col] <= cut
            if min(left.sum(), (~left).sum()) < 30:
                continue
            a = y[left].mean()
            b = y[~left].mean()
            gini = left.mean() * 2*a*(1-a) + (~left).mean() * 2*b*(1-b)
            if gini < best:
                best = gini
                split = col, cut, left

    if split is None:
        return float(p)
    col, cut, left = split
    return (col, cut, grow_tree(X[left], y[left], depth-1),
            grow_tree(X[~left], y[~left], depth-1))


def tree_predict(tree, X):
    risks = []
    for row in X:
        node = tree
        while isinstance(node, tuple):
            col, cut, left, right = node
            node = left if row[col] <= cut else right
        risks.append(node)
    return np.array(risks)


def distances(X, centers):
    # Mỗi hàng có ba khoảng cách bình phương đến ba tâm.
    return np.column_stack([((X - c)**2).sum(axis=1) for c in centers])


def kmeans(X, seed):
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), 3, replace=False)].copy()
    for step in range(100):
        groups = distances(X, centers).argmin(axis=1)
        old = centers.copy()
        for i in range(3):
            members = X[groups == i]
            if len(members):
                centers[i] = members.mean(axis=0)
        if np.allclose(old, centers):
            break
    # Cột đầu là tổng lượt nhấp đã chuẩn hóa.
    return centers[centers[:, 0].argsort()]


def macro_f1(y, pred):
    scores = []
    for label in [0, 1]:
        correct = ((y == label) & (pred == label)).sum()
        scores.append(2 * correct / max(1, (y == label).sum() + (pred == label).sum()))
    return np.mean(scores)
