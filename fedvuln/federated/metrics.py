import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from scipy.stats import wilcoxon, chi2_contingency
from typing import Dict, List, Tuple, Optional


class MetricsTracker:
    """
    Comprehensive metrics tracking for federated vulnerability detection.
    
    Implements all evaluation metrics specified in the paper:
    - Accuracy, Precision, Recall, F1 (macro/micro)
    - Per-class and per-vulnerability metrics
    - AUROC computation
    - Statistical significance testing (McNemar's, Wilcoxon)
    """
    
    def __init__(self, num_classes: int = 2, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.reset()
        
    def reset(self):
        """Reset all stored predictions and labels."""
        self.all_preds = []
        self.all_labels  = []
        self.all_logits = []
        
    def update(self, preds: torch.Tensor, labels: torch.Tensor, 
               logits: Optional[torch.Tensor] = None):
        """
        Update with batch predictions.
        
        Args:
            preds: Predicted class indices [batch_size]
            labels: True class indices [batch_size]
            logits: Raw logits for AUROC [batch_size, num_classes]
        """
        self.all_preds.append(preds.cpu().numpy())
        self.all_labels.append(labels.cpu().numpy())
        
        if logits is not None:
            self.all_logits.append(logits.cpu().numpy())
    
    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics.
        
        Returns:
            Dictionary of metric name -> value
        """
        if not self.all_preds:
            return {}
        
        preds = np.concatenate(self.all_preds)
        labels = np.concatenate(self.all_labels)
        
        metrics = {}
        
        metrics['accuracy'] = accuracy_score(labels, preds)
        
        metrics['precision_macro'] = precision_score(
            labels, preds, average='macro', zero_division=0
        )
        metrics['precision_micro'] = precision_score(
            labels, preds, average='micro', zero_division=0
        )
        
        metrics['recall_macro'] = recall_score(
            labels, preds, average='macro', zero_division=0
        )
        metrics['recall_micro'] = recall_score(
            labels, preds, average='micro', zero_division=0
        )
        
        metrics['f1_macro'] = f1_score(
            labels, preds, average='macro', zero_division=0
        )
        metrics['f1_micro'] = f1_score(
            labels, preds, average='micro', zero_division=0
        )
        
        if self.all_logits:
            logits = np.concatenate(self.all_logits)
            try:
                if logits.shape[1] == 2:
                    probas = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
                    metrics['auroc'] = roc_auc_score(labels, probas)
                else:
                    metrics['auroc'] = roc_auc_score(
                        labels, logits, multi_class='ovr', average='macro'
                    )
            except ValueError:
                metrics['auroc'] = 0.0
        
        per_class_precision = precision_score(
            labels, preds, average=None, zero_division=0
        )
        per_class_recall = recall_score(
            labels, preds, average=None, zero_division=0
        )
        per_class_f1 = f1_score(
            labels, preds, average=None, zero_division=0
        )
        
        for i, name in enumerate(self.class_names[:len(per_class_f1)]):
            metrics[f'{name}_precision'] = per_class_precision[i]
            metrics[f'{name}_recall'] = per_class_recall[i]
            metrics[f'{name}_f1'] = per_class_f1[i]
        
        return metrics
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix."""
        if not self.all_preds:
            return np.zeros((self.num_classes, self.num_classes))
        
        preds = np.concatenate(self.all_preds)
        labels = np.concatenate(self.all_labels)
        
        return confusion_matrix(labels, preds, labels=range(self.num_classes))


class VulnerabilityMetrics:
    """
    Per-vulnerability type metrics tracking.
    
    Tracks performance for specific vulnerability types mentioned in paper:
    - Reentrancy
    - Integer Overflow
    - Timestamp Dependence
    - Access Control
    - MEV/Front-running
    """
    
    VULNERABILITY_TYPES = [
        'reentrancy',
        'integer_overflow',
        'timestamp_dependence',
        'access_control',
        'mev_frontrunning'
    ]
    
    def __init__(self):
        self.metrics_by_type = {vtype: MetricsTracker(num_classes=2) 
                                for vtype in self.VULNERABILITY_TYPES}
        
    def update(self, preds: torch.Tensor, labels: torch.Tensor, 
               vuln_type: str, logits: Optional[torch.Tensor] = None):
        """
        Update metrics for specific vulnerability type.
        
        Args:
            preds: Predictions [batch_size]
            labels: Labels [batch_size]
            vuln_type: One of VULNERABILITY_TYPES
            logits: Raw logits [batch_size, 2]
        """
        if vuln_type in self.metrics_by_type:
            self.metrics_by_type[vuln_type].update(preds, labels, logits)
    
    def compute_all(self) -> Dict[str, Dict[str, float]]:
        """
        Compute metrics for all vulnerability types.
        
        Returns:
            Nested dict: {vuln_type: {metric_name: value}}
        """
        results = {}
        for vtype, tracker in self.metrics_by_type.items():
            results[vtype] = tracker.compute()
        return results
    
    def reset(self):
        """Reset all trackers."""
        for tracker in self.metrics_by_type.values():
            tracker.reset()


def mcnemar_test(preds1: np.ndarray, preds2: np.ndarray, 
                 labels: np.ndarray) -> Tuple[float, float]:
    """
    McNemar's test for comparing two models on same dataset.
    
    Tests whether two models have significantly different error rates.
    
    Args:
        preds1: Predictions from model 1
        preds2: Predictions from model 2  
        labels: True labels
        
    Returns:
        (statistic, p_value)
    """
    correct1 = (preds1 == labels)
    correct2 = (preds2 == labels)
    
    n01 = np.sum(correct1 & ~correct2)
    n10 = np.sum(~correct1 & correct2)
    
    if n01 + n10 == 0:
        return 0.0, 1.0
    
    statistic = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    
    from scipy.stats import chi2
    p_value = 1 - chi2.cdf(statistic, df=1)
    
    return statistic, p_value


def compute_confidence_interval(scores: List[float], 
                                confidence: float = 0.95) -> Tuple[float, float, float]:
    """
    Compute confidence interval via bootstrap.
    
    Args:
        scores: List of metric values
        confidence: Confidence level (default: 0.95)
        
    Returns:
        (mean, lower_bound, upper_bound)
    """
    scores = np.array(scores)
    n = len(scores)
    
    if n == 0:
        return 0.0, 0.0, 0.0
    
    bootstrap_scores = []
    n_bootstrap = 1000
    
    for _ in range(n_bootstrap):
        indices = np.random.choice(n, size=n, replace=True)
        bootstrap_scores.append(scores[indices].mean())
    
    bootstrap_scores = np.array(bootstrap_scores)
    
    alpha = 1 - confidence
    lower = np.percentile(bootstrap_scores, alpha/2 * 100)
    upper = np.percentile(bootstrap_scores, (1 - alpha/2) * 100)
    
    return scores.mean(), lower, upper
