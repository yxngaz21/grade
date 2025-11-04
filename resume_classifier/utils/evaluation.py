import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    hamming_loss,
    jaccard_score,
    classification_report,
    multilabel_confusion_matrix,
    roc_auc_score,
    average_precision_score
)
from typing import Dict, List
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class MultiLabelEvaluator:
    def __init__(self, label_names: List[str]):
        self.label_names = label_names
        
    def calculate_ndcg(self, y_true: np.ndarray, y_scores: np.ndarray, k: int = 10) -> float:
        def dcg_at_k(r, k):
            r = np.asfarray(r)[:k]
            if r.size:
                return np.sum(r / np.log2(np.arange(2, r.size + 2)))
            return 0.
        
        def ndcg_at_k(r, k):
            dcg_max = dcg_at_k(sorted(r, reverse=True), k)
            if not dcg_max:
                return 0.
            return dcg_at_k(r, k) / dcg_max
        
        ndcg_scores = []
        for i in range(len(y_true)):
            sorted_indices = np.argsort(y_scores[i])[::-1]
            relevance = y_true[i][sorted_indices]
            ndcg_scores.append(ndcg_at_k(relevance, k))
        
        return np.mean(ndcg_scores)
    
    def calculate_map(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        def average_precision(y_true_sample, y_score_sample):
            sorted_indices = np.argsort(y_score_sample)[::-1]
            y_true_sorted = y_true_sample[sorted_indices]
            
            precisions = []
            num_relevant = 0
            
            for i, label in enumerate(y_true_sorted):
                if label == 1:
                    num_relevant += 1
                    precision_at_i = num_relevant / (i + 1)
                    precisions.append(precision_at_i)
            
            if not precisions:
                return 0.0
            
            return np.mean(precisions)
        
        ap_scores = []
        for i in range(len(y_true)):
            ap = average_precision(y_true[i], y_scores[i])
            ap_scores.append(ap)
        
        return np.mean(ap_scores)
    
    def calculate_recall_at_k(self, y_true: np.ndarray, y_scores: np.ndarray, k: int = 5) -> float:
        recall_scores = []
        
        for i in range(len(y_true)):
            top_k_indices = np.argsort(y_scores[i])[-k:]
            true_positives = np.sum(y_true[i][top_k_indices])
            total_relevant = np.sum(y_true[i])
            
            if total_relevant > 0:
                recall = true_positives / total_relevant
                recall_scores.append(recall)
        
        return np.mean(recall_scores)
    
    def evaluate_comprehensive(self, y_true: np.ndarray, y_pred: np.ndarray, 
                               y_scores: np.ndarray = None) -> Dict:
        results = {}
        
        results['accuracy'] = accuracy_score(y_true, y_pred)
        results['precision_micro'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
        results['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        results['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        
        results['recall_micro'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
        results['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        results['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        
        results['f1_micro'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
        results['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        results['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        results['hamming_loss'] = hamming_loss(y_true, y_pred)
        results['jaccard_micro'] = jaccard_score(y_true, y_pred, average='micro', zero_division=0)
        results['jaccard_macro'] = jaccard_score(y_true, y_pred, average='macro', zero_division=0)
        
        if y_scores is not None:
            try:
                results['roc_auc_micro'] = roc_auc_score(y_true, y_scores, average='micro')
                results['roc_auc_macro'] = roc_auc_score(y_true, y_scores, average='macro')
            except ValueError:
                results['roc_auc_micro'] = 0.0
                results['roc_auc_macro'] = 0.0
            
            results['ndcg@5'] = self.calculate_ndcg(y_true, y_scores, k=5)
            results['ndcg@10'] = self.calculate_ndcg(y_true, y_scores, k=10)
            
            results['map'] = self.calculate_map(y_true, y_scores)
            
            results['recall@5'] = self.calculate_recall_at_k(y_true, y_scores, k=5)
            results['recall@10'] = self.calculate_recall_at_k(y_true, y_scores, k=10)
        
        return results
    
    def get_per_label_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
        precision_per_label = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_label = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_label = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        support = y_true.sum(axis=0)
        
        df = pd.DataFrame({
            'Label': self.label_names,
            'Precision': precision_per_label,
            'Recall': recall_per_label,
            'F1-Score': f1_per_label,
            'Support': support
        })
        
        return df
    
    def print_evaluation_report(self, results: Dict, per_label_metrics: pd.DataFrame = None):
        print("=" * 80)
        print("COMPREHENSIVE EVALUATION REPORT")
        print("=" * 80)
        
        print("\n--- Overall Metrics ---")
        print(f"Accuracy (Exact Match): {results['accuracy']:.4f}")
        print(f"Hamming Loss: {results['hamming_loss']:.4f}")
        
        print("\n--- Precision ---")
        print(f"Micro: {results['precision_micro']:.4f}")
        print(f"Macro: {results['precision_macro']:.4f}")
        print(f"Weighted: {results['precision_weighted']:.4f}")
        
        print("\n--- Recall ---")
        print(f"Micro: {results['recall_micro']:.4f}")
        print(f"Macro: {results['recall_macro']:.4f}")
        print(f"Weighted: {results['recall_weighted']:.4f}")
        
        print("\n--- F1 Score ---")
        print(f"Micro: {results['f1_micro']:.4f}")
        print(f"Macro: {results['f1_macro']:.4f}")
        print(f"Weighted: {results['f1_weighted']:.4f}")
        
        print("\n--- Jaccard Score ---")
        print(f"Micro: {results['jaccard_micro']:.4f}")
        print(f"Macro: {results['jaccard_macro']:.4f}")
        
        if 'roc_auc_micro' in results:
            print("\n--- ROC AUC ---")
            print(f"Micro: {results['roc_auc_micro']:.4f}")
            print(f"Macro: {results['roc_auc_macro']:.4f}")
        
        if 'ndcg@5' in results:
            print("\n--- Ranking Metrics ---")
            print(f"NDCG@5: {results['ndcg@5']:.4f}")
            print(f"NDCG@10: {results['ndcg@10']:.4f}")
            print(f"MAP: {results['map']:.4f}")
            print(f"Recall@5: {results['recall@5']:.4f}")
            print(f"Recall@10: {results['recall@10']:.4f}")
        
        if per_label_metrics is not None:
            print("\n--- Per-Label Metrics ---")
            print(per_label_metrics.to_string(index=False))
        
        print("=" * 80)
    
    def plot_metrics_comparison(self, results: Dict, save_path: str = None):
        metrics = ['precision_micro', 'precision_macro', 'recall_micro', 
                  'recall_macro', 'f1_micro', 'f1_macro']
        values = [results[m] for m in metrics]
        labels = ['Precision\n(Micro)', 'Precision\n(Macro)', 'Recall\n(Micro)', 
                 'Recall\n(Macro)', 'F1\n(Micro)', 'F1\n(Macro)']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(labels, values, color=['#3498db', '#2ecc71', '#e74c3c', 
                                              '#f39c12', '#9b59b6', '#1abc9c'])
        
        ax.set_ylim([0, 1.0])
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Multi-Label Classification Metrics', fontsize=14, fontweight='bold')
        ax.axhline(y=0.8, color='gray', linestyle='--', alpha=0.5)
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    def plot_per_label_performance(self, per_label_metrics: pd.DataFrame, save_path: str = None):
        fig, axes = plt.subplots(3, 1, figsize=(14, 12))
        
        x = np.arange(len(per_label_metrics))
        
        axes[0].bar(x, per_label_metrics['Precision'], color='#3498db', alpha=0.7)
        axes[0].set_title('Precision per Label', fontsize=12, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(per_label_metrics['Label'], rotation=45, ha='right')
        axes[0].set_ylim([0, 1.0])
        axes[0].axhline(y=0.8, color='red', linestyle='--', alpha=0.3)
        
        axes[1].bar(x, per_label_metrics['Recall'], color='#2ecc71', alpha=0.7)
        axes[1].set_title('Recall per Label', fontsize=12, fontweight='bold')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(per_label_metrics['Label'], rotation=45, ha='right')
        axes[1].set_ylim([0, 1.0])
        axes[1].axhline(y=0.8, color='red', linestyle='--', alpha=0.3)
        
        axes[2].bar(x, per_label_metrics['F1-Score'], color='#9b59b6', alpha=0.7)
        axes[2].set_title('F1-Score per Label', fontsize=12, fontweight='bold')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(per_label_metrics['Label'], rotation=45, ha='right')
        axes[2].set_ylim([0, 1.0])
        axes[2].axhline(y=0.8, color='red', linestyle='--', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()


if __name__ == "__main__":
    print("Evaluation module loaded successfully")
