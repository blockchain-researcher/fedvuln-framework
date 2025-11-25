"""
Comprehensive evaluation script for FedVuln.

Supports cross-dataset evaluation, per-vulnerability metrics,
and statistical significance testing.
"""

import argparse
import torch
import numpy as np
from pathlib import Path
from torch_geometric.loader import DataLoader

from fedvuln import FedVulnModel
from fedvuln.data.dataset import SmartContractDataset
from fedvuln.federated.metrics import MetricsTracker, mcnemar_test, compute_confidence_interval


def load_model(model_path: str, device: str) -> FedVulnModel:
    """Load trained FedVuln model."""
    model = FedVulnModel(in_channels=1247, hidden_channels=256, num_classes=2)
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def evaluate_dataset(model: FedVulnModel, dataset: SmartContractDataset, 
                     device: str, batch_size: int = 32):
    """Evaluate model on a dataset."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    metrics_tracker = MetricsTracker(num_classes=2, class_names=['Safe', 'Vulnerable'])
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            preds = torch.argmax(logits, dim=1)
            
            metrics_tracker.update(preds, batch.y, logits)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    
    metrics = metrics_tracker.compute()
    confusion = metrics_tracker.get_confusion_matrix()
    
    return metrics, confusion, np.array(all_preds), np.array(all_labels)


def cross_dataset_evaluation(model_path: str, datasets: dict, device: str):
    """Perform cross-dataset evaluation."""
    print("="*80)
    print("Cross-Dataset Evaluation")
    print("="*80)
    
    model = load_model(model_path, device)
    
    results = {}
    for dataset_name, dataset in datasets.items():
        print(f"\nEvaluating on {dataset_name}...")
        metrics, confusion, preds, labels = evaluate_dataset(model, dataset, device)
        
        results[dataset_name] = {
            'metrics': metrics,
            'confusion': confusion,
            'preds': preds,
            'labels': labels
        }
        
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision_macro']:.4f}")
        print(f"  Recall:    {metrics['recall_macro']:.4f}")
        print(f"  F1-Score:  {metrics['f1_macro']:.4f}")
        if 'auroc' in metrics:
            print(f"  AUROC:     {metrics['auroc']:.4f}")
        
        print(f"\n  Confusion Matrix:")
        print(f"  {confusion}")
    
    return results


def statistical_significance_test(results: dict):
    """Perform statistical significance tests between datasets."""
    print("\n" + "="*80)
    print("Statistical Significance Tests")
    print("="*80)
    
    dataset_names = list(results.keys())
    if len(dataset_names) < 2:
        print("Need at least 2 datasets for significance testing")
        return
    
    for i, name1 in enumerate(dataset_names):
        for name2 in dataset_names[i+1:]:
            preds1 = results[name1]['preds']
            preds2 = results[name2]['preds']
            labels = results[name1]['labels']
            
            if len(preds1) == len(preds2) == len(labels):
                stat, p_value = mcnemar_test(preds1, preds2, labels)
                print(f"\n{name1} vs {name2}:")
                print(f"  McNemar statistic: {stat:.4f}")
                print(f"  p-value: {p_value:.4f}")
                if p_value < 0.05:
                    print(f"  Result: Significantly different (p < 0.05)")
                else:
                    print(f"  Result: No significant difference")


def main():
    parser = argparse.ArgumentParser(description='FedVuln Evaluation Script')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to dataset directory')
    parser.add_argument('--cross-eval', action='store_true',
                       help='Perform cross-dataset evaluation')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    if args.cross_eval:
        datasets = {
            'Test': SmartContractDataset(root='./data_test', raw_dir=args.dataset)
        }
        
        results = cross_dataset_evaluation(args.model, datasets, device)
        statistical_significance_test(results)
    else:
        print("Loading dataset...")
        dataset = SmartContractDataset(root='./data_test', raw_dir=args.dataset)
        
        print("Evaluating...")
        model = load_model(args.model, device)
        metrics, confusion, _, _ = evaluate_dataset(model, dataset, device, args.batch_size)
        
        print("\n" + "="*80)
        print("Evaluation Results")
        print("="*80)
        print(f"Accuracy:        {metrics['accuracy']:.4f}")
        print(f"Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"Precision (micro): {metrics['precision_micro']:.4f}")
        print(f"Recall (macro):    {metrics['recall_macro']:.4f}")
        print(f"Recall (micro):    {metrics['recall_micro']:.4f}")
        print(f"F1-Score (macro):  {metrics['f1_macro']:.4f}")
        print(f"F1-Score (micro):  {metrics['f1_micro']:.4f}")
        
        if 'auroc' in metrics:
            print(f"AUROC:           {metrics['auroc']:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(confusion)
        
        print("\nPer-class metrics:")
        for key in metrics:
            if key.endswith('_f1') and not key.startswith('f1'):
                class_name = key.replace('_f1', '')
                print(f"  {class_name}:")
                print(f"    Precision: {metrics.get(f'{class_name}_precision', 0):.4f}")
                print(f"    Recall:    {metrics.get(f'{class_name}_recall', 0):.4f}")
                print(f"    F1-Score:  {metrics[key]:.4f}")


if __name__ == '__main__':
    main()
