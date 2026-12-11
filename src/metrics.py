"""Evaluation metrics for binary VWW (positive class = person = 1)."""
import numpy as np


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict(model, ds):
    """Returns (labels, logits) for a batched (image, label) dataset with a fixed order."""
    logits = model.predict(ds.map(lambda x, y: x), verbose=0)
    labels = np.concatenate([y.numpy() for _, y in ds])
    return labels, logits


def person_probability(outputs, output='logits'):
    """P(person) from the 2 model outputs. 'logits': softmax. 'sigmoid': two independent sigmoid probabilities
    (original EdgeDCNet9 head); normalized p1 / (p0 + p1), so prob >= 0.5 exactly when argmax = person."""
    out = np.asarray(outputs, dtype=np.float64)
    if output == 'logits':
        return softmax(out)[:, 1]
    if output == 'sigmoid':
        return out[:, 1] / np.maximum(out[:, 0] + out[:, 1], 1e-12)
    raise ValueError(output)


def binary_metrics(labels, logits, output='logits'):
    """Metrics from the model outputs ('logits' or 'sigmoid' probabilities, see person_probability)."""
    labels = np.asarray(labels).astype(int)
    prob = person_probability(logits, output)
    pred = (prob >= 0.5).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    out = {
        'n': int(len(labels)),
        'accuracy': (tp + tn) / len(labels),
        'precision': precision,
        'recall': recall,
        'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        'specificity': specificity,
        'balanced_accuracy': (recall + specificity) / 2,
        'confusion': {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn},
    }
    try:
        from sklearn.metrics import roc_auc_score
        out['roc_auc'] = float(roc_auc_score(labels, prob))
    except Exception:
        pass
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}


def calibration(labels, logits, output='logits', bins=10):
    """How well the confidence matches the accuracy: mean confidence (probability of the predicted class), expected
    calibration error (ECE, `bins` equal-width confidence bins on [0.5, 1]), negative log-likelihood of the true label."""
    labels = np.asarray(labels).astype(int)
    prob = person_probability(logits, output)
    pred = (prob >= 0.5).astype(int)
    conf = np.maximum(prob, 1.0 - prob)
    correct = (pred == labels)
    edges = np.linspace(0.5, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    ece = sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
              for b in range(bins) if (idx == b).any())
    nll = -np.mean(np.log(np.clip(np.where(labels == 1, prob, 1.0 - prob), 1e-7, 1.0)))
    return {'accuracy': round(float(correct.mean()), 5), 'mean_confidence': round(float(conf.mean()), 5),
            'ece': round(float(ece), 5), 'nll': round(float(nll), 5)}
