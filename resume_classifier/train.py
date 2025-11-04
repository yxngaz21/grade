import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from config import MODEL_CONFIG, JOB_CATEGORIES, DATA_DIR, MODELS_DIR, RESULTS_DIR
from utils.data_preprocessor import ResumePreprocessor
from models.transformer_classifier import ResumeClassifier
from utils.evaluation import MultiLabelEvaluator
from utils.ats_checker import ATSCompatibilityChecker
from utils.explainability import ExplainabilityAnalyzer, plot_confusion_matrix


def parse_args():
    parser = argparse.ArgumentParser(description='Train Resume Classifier')
    parser.add_argument('--data_path', type=str, required=True, 
                       help='Path to resume dataset (CSV format)')
    parser.add_argument('--model_name', type=str, default='bert-base-uncased',
                       choices=['bert-base-uncased', 'distilbert-base-uncased', 
                               'roberta-base', 'albert-base-v2'],
                       help='Transformer model to use')
    parser.add_argument('--max_length', type=int, default=512,
                       help='Maximum sequence length')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for model and results')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    

def main():
    args = parse_args()
    set_seed(args.seed)
    
    output_dir = args.output_dir if args.output_dir else RESULTS_DIR / "experiment_1"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("TRANSFORMER-BASED RESUME CLASSIFIER TRAINING")
    print("=" * 80)
    print(f"Model: {args.model_name}")
    print(f"Data: {args.data_path}")
    print(f"Output: {output_dir}")
    print(f"Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 80)
    
    print("\n[1/7] Loading and preprocessing data...")
    preprocessor = ResumePreprocessor()
    
    if not os.path.exists(args.data_path):
        print(f"Error: Data file not found at {args.data_path}")
        print("Creating sample dataset for demonstration...")
        from utils.data_preprocessor import create_sample_dataset
        args.data_path = str(DATA_DIR / "sample_resumes.csv")
        create_sample_dataset(args.data_path, num_samples=500)
    
    df = preprocessor.load_resume_dataset(args.data_path)
    print(f"Loaded {len(df)} resumes")
    
    df = preprocessor.preprocess_dataset(df)
    print(f"After preprocessing: {len(df)} resumes")
    
    print("\n[2/7] Preparing multi-label data...")
    df, mlb = preprocessor.prepare_multilabel_data(df)
    num_labels = len(mlb.classes_)
    print(f"Number of labels: {num_labels}")
    print(f"Labels: {list(mlb.classes_)}")
    
    preprocessor.save_preprocessor(str(output_dir / "label_binarizer.pkl"))
    
    print("\n[3/7] Splitting data...")
    train_df, val_df, test_df = preprocessor.split_data(df, test_size=0.2, val_size=0.1)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    train_texts = train_df['cleaned_text'].tolist()
    val_texts = val_df['cleaned_text'].tolist()
    test_texts = test_df['cleaned_text'].tolist()
    
    train_labels = train_df[mlb.classes_].values
    val_labels = val_df[mlb.classes_].values
    test_labels = test_df[mlb.classes_].values
    
    print("\n[4/7] Initializing model...")
    classifier = ResumeClassifier(
        model_name=args.model_name,
        num_labels=num_labels,
        max_length=args.max_length
    )
    classifier.label_names = list(mlb.classes_)
    
    print("\n[5/7] Preparing data loaders...")
    train_loader, val_loader = classifier.prepare_data_loaders(
        train_texts, train_labels,
        val_texts, val_labels,
        batch_size=args.batch_size
    )
    
    print("\n[6/7] Training model...")
    history = classifier.train(
        train_loader, val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate
    )
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['val_accuracy'], label='Val Accuracy', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "training_history.png", dpi=300, bbox_inches='tight')
    print(f"Training history saved to {output_dir / 'training_history.png'}")
    
    print("\n[7/7] Evaluating on test set...")
    classifier.load_model(str(output_dir / "best_model.pt"))
    
    test_predictions, test_probabilities, test_attentions = classifier.predict(test_texts)
    
    evaluator = MultiLabelEvaluator(list(mlb.classes_))
    results = evaluator.evaluate_comprehensive(test_labels, test_predictions, test_probabilities)
    
    per_label_metrics = evaluator.get_per_label_metrics(test_labels, test_predictions)
    
    evaluator.print_evaluation_report(results, per_label_metrics)
    
    results_df = pd.DataFrame([results])
    results_df.to_csv(output_dir / "evaluation_results.csv", index=False)
    per_label_metrics.to_csv(output_dir / "per_label_metrics.csv", index=False)
    
    evaluator.plot_metrics_comparison(results, save_path=output_dir / "metrics_comparison.png")
    evaluator.plot_per_label_performance(per_label_metrics, save_path=output_dir / "per_label_performance.png")
    
    plot_confusion_matrix(
        test_labels, test_predictions, list(mlb.classes_),
        save_path=output_dir / "confusion_matrices.png"
    )
    
    print("\n[BONUS] Testing Explainability & ATS Checker...")
    
    sample_idx = 0
    sample_text = test_texts[sample_idx]
    sample_pred = test_predictions[sample_idx]
    sample_prob = test_probabilities[sample_idx]
    
    explainer = ExplainabilityAnalyzer(classifier.model, classifier.tokenizer, list(mlb.classes_))
    
    explanation_report = explainer.generate_explanation_report(
        sample_text, sample_pred, sample_prob
    )
    
    print("\n--- Sample Explanation Report ---")
    print(f"Text preview: {sample_text[:200]}...")
    print(f"\nPredicted Labels: {explanation_report['predicted_labels']}")
    print(f"Summary: {explanation_report['summary']}")
    
    for label, details in explanation_report['detailed_explanations'].items():
        print(f"\n{label}:")
        print(f"  Probability: {details['probability']:.4f}")
        print(f"  Top tokens: {[t[0] for t in details['top_contributing_tokens'][:5]]}")
    
    if len(explanation_report['predicted_labels']) > 0:
        predicted_label_idx = list(mlb.classes_).index(explanation_report['predicted_labels'][0])
        explainer.visualize_attention(
            sample_text, 
            save_path=output_dir / "attention_visualization.png"
        )
    
    ats_checker = ATSCompatibilityChecker()
    ats_results = ats_checker.perform_full_check(sample_text)
    
    print("\n--- ATS Compatibility Check ---")
    print(f"Overall Score: {ats_results['overall_score']}/100")
    print(f"ATS Friendly: {ats_results['ats_friendly']}")
    print(f"Summary: {ats_results['summary']}")
    if ats_results['all_issues']:
        print(f"Issues: {', '.join(ats_results['all_issues'])}")
    if ats_results['all_recommendations']:
        print(f"Recommendations: {', '.join(ats_results['all_recommendations'])}")
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE!")
    print(f"Model saved to: {output_dir / 'best_model.pt'}")
    print(f"Results saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
