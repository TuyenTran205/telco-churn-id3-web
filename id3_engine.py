import numpy as np


def entropy(y):
    """Tính Entropy của nhãn mục tiêu: H(S) = - sum(p * log2(p))"""
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return float(-np.sum(probs * np.log2(probs)))


def information_gain(data, feature, target="Churn"):
    """Tính Information Gain: IG(S, A) = H(S) - sum(|Sv|/|S| * H(Sv))"""
    total_entropy = entropy(data[target])
    values, counts = np.unique(data[feature], return_counts=True)
    total_len = len(data)
    if total_len == 0:
        return 0.0

    weighted_entropy = sum(
        (count / total_len) * entropy(data[data[feature] == val][target])
        for val, count in zip(values, counts)
    )
    return float(total_entropy - weighted_entropy)


def id3(data, features, target="Churn", parent_majority=None, max_depth=5, depth=0):
    """
    Xây dựng cây quyết định ID3 đệ quy (code thuần Python):
    - data: tập dữ liệu huấn luyện tại nút hiện tại
    - features: danh sách thuộc tính còn lại
    - target: tên cột nhãn
    - parent_majority: nhãn chiếm đa số của nút cha
    - max_depth: giới hạn độ sâu để tránh overfitting
    - depth: độ sâu hiện tại
    """
    if len(data) == 0:
        return parent_majority

    target_values, counts = np.unique(data[target], return_counts=True)
    current_majority = str(target_values[np.argmax(counts)])

    # Điều kiện dừng 1: Thuần nhất (tất cả mẫu cùng một nhãn)
    if len(target_values) == 1:
        return str(target_values[0])

    # Điều kiện dừng 2: Hết thuộc tính để chia hoặc đạt độ sâu tối đa
    if len(features) == 0 or (max_depth is not None and depth >= max_depth):
        return current_majority

    # Tính Information Gain cho từng thuộc tính
    ig_scores = {feat: information_gain(data, feat, target) for feat in features}
    best_feature = max(ig_scores, key=ig_scores.get)

    if ig_scores[best_feature] <= 0:
        return current_majority

    tree = {best_feature: {}}
    remaining_features = [f for f in features if f != best_feature]

    for val in np.unique(data[best_feature]):
        subset = data[data[best_feature] == val]
        tree[best_feature][str(val)] = id3(
            subset,
            remaining_features,
            target=target,
            parent_majority=current_majority,
            max_depth=max_depth,
            depth=depth + 1,
        )

    return tree


def predict_sample(tree, sample, default_class="No"):
    """Dự đoán cho 1 dòng dữ liệu (mẫu)"""
    if not isinstance(tree, dict):
        return str(tree)

    feature = next(iter(tree))
    val = str(sample.get(feature, ""))

    if val in tree[feature]:
        return predict_sample(tree[feature][val], sample, default_class)
    return str(default_class)


def predict_with_path(tree, sample, default_class="No"):
    """Dự đoán 1 mẫu đồng thời ghi lại đường đi suy luận trên cây ID3."""
    path = []
    node = tree
    while isinstance(node, dict):
        feature = next(iter(node))
        val = str(sample.get(feature, ""))
        if val in node[feature]:
            path.append({"feature": feature, "value": val, "matched": True})
            node = node[feature][val]
        else:
            path.append({"feature": feature, "value": val, "matched": False})
            return {"prediction": str(default_class), "path": path, "matched_leaf": False}

    return {"prediction": str(node), "path": path, "matched_leaf": True}


def predict(tree, test_df, default_class="No"):
    """Dự đoán cho toàn bộ tập dữ liệu DataFrame."""
    return [predict_sample(tree, row, default_class) for _, row in test_df.iterrows()]


def calculate_metrics(y_true, y_pred, labels=None):
    """Tính Accuracy, Confusion Matrix và Precision/Recall/F1 bằng code thuần."""
    if labels is None:
        labels = sorted(list(set(y_true) | set(y_pred)))

    total = len(y_true)
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = correct / total if total > 0 else 0.0

    cm = {true_lbl: {pred_lbl: 0 for pred_lbl in labels} for true_lbl in labels}
    for yt, yp in zip(y_true, y_pred):
        if yt in cm and yp in cm[yt]:
            cm[yt][yp] += 1

    report = {}
    for lbl in labels:
        tp = cm[lbl][lbl]
        fp = sum(cm[other][lbl] for other in labels if other != lbl)
        fn = sum(cm[lbl][other] for other in labels if other != lbl)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        support = sum(cm[lbl].values())
        report[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(support),
        }

    return accuracy, cm, report


def tree_stats(tree):
    """Đếm số nút nhánh, số nút lá và độ sâu thực tế của cây."""
    if not isinstance(tree, dict):
        return {"internal_nodes": 0, "leaf_nodes": 1, "max_depth": 0}

    feature = next(iter(tree))
    internal = 1
    leaves = 0
    max_sub_depth = 0
    for subtree in tree[feature].values():
        st = tree_stats(subtree)
        internal += st["internal_nodes"]
        leaves += st["leaf_nodes"]
        if st["max_depth"] + 1 > max_sub_depth:
            max_sub_depth = st["max_depth"] + 1

    return {"internal_nodes": internal, "leaf_nodes": leaves, "max_depth": max_sub_depth}


def extract_if_then_rules(tree, prefix=None, limit=40):
    """Trích xuất danh sách luật IF-THEN từ cây quyết định."""
    if prefix is None:
        prefix = []
    rules = []

    if not isinstance(tree, dict):
        rules.append({"conditions": list(prefix), "prediction": str(tree)})
        return rules

    feature = next(iter(tree))
    for val, subtree in tree[feature].items():
        if len(rules) >= limit:
            break
        sub_rules = extract_if_then_rules(
            subtree, prefix + [f"{feature} == '{val}'"], limit=limit - len(rules)
        )
        rules.extend(sub_rules)
    return rules
