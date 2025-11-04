"""
End-to-End Resume Classification Workflow Example

This script demonstrates the complete workflow from data preparation
to model training, evaluation, and inference with explainability.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from utils.data_preprocessor import ResumePreprocessor, create_sample_dataset
from models.transformer_classifier import ResumeClassifier
from utils.evaluation import MultiLabelEvaluator
from utils.ats_checker import ATSCompatibilityChecker
from utils.explainability import ExplainabilityAnalyzer
import numpy as np


def main():
    print("=" * 80)
    print("RESUME CLASSIFIER - END-TO-END WORKFLOW EXAMPLE")
    print("=" * 80)
    
    # Step 1: Create sample dataset
    print("\n[Step 1] Creating sample dataset...")
    data_path = "data/sample_resumes.csv"
    create_sample_dataset(data_path, num_samples=100)  # Small for demo
    print(f"✓ Created dataset at {data_path}")
    
    # Step 2: Load and preprocess data
    print("\n[Step 2] Loading and preprocessing data...")
    preprocessor = ResumePreprocessor()
    df = preprocessor.load_resume_dataset(data_path)
    df = preprocessor.preprocess_dataset(df)
    print(f"✓ Loaded {len(df)} resumes")
    print(f"✓ Categories: {df['category'].unique()}")
    
    # Step 3: Prepare multi-label data
    print("\n[Step 3] Preparing multi-label data...")
    df, mlb = preprocessor.prepare_multilabel_data(df)
    print(f"✓ Number of labels: {len(mlb.classes_)}")
    
    # Step 4: Split data
    print("\n[Step 4] Splitting data...")
    train_df, val_df, test_df = preprocessor.split_data(df, test_size=0.2, val_size=0.1)
    print(f"✓ Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    train_texts = train_df['cleaned_text'].tolist()
    val_texts = val_df['cleaned_text'].tolist()
    test_texts = test_df['cleaned_text'].tolist()
    
    train_labels = train_df[mlb.classes_].values
    val_labels = val_df[mlb.classes_].values
    test_labels = test_df[mlb.classes_].values
    
    # Step 5: Initialize model
    print("\n[Step 5] Initializing transformer model...")
    classifier = ResumeClassifier(
        model_name='bert-base-uncased',
        num_labels=len(mlb.classes_),
        max_length=512
    )
    classifier.label_names = list(mlb.classes_)
    print(f"✓ Model: {classifier.model_name}")
    print(f"✓ Device: {classifier.device}")
    
    # Step 6: Prepare data loaders
    print("\n[Step 6] Preparing data loaders...")
    train_loader, val_loader = classifier.prepare_data_loaders(
        train_texts, train_labels,
        val_texts, val_labels,
        batch_size=8  # Small batch for demo
    )
    print(f"✓ Training batches: {len(train_loader)}")
    print(f"✓ Validation batches: {len(val_loader)}")
    
    # Step 7: Train model (only 2 epochs for demo)
    print("\n[Step 7] Training model (2 epochs for demo)...")
    print("NOTE: For real training, use more epochs (10-15)")
    history = classifier.train(
        train_loader, val_loader,
        epochs=2,
        learning_rate=2e-5
    )
    print("✓ Training complete!")
    
    # Step 8: Evaluate on test set
    print("\n[Step 8] Evaluating on test set...")
    test_predictions, test_probabilities, _ = classifier.predict(test_texts)
    
    evaluator = MultiLabelEvaluator(list(mlb.classes_))
    results = evaluator.evaluate_comprehensive(
        test_labels, test_predictions, test_probabilities
    )
    
    print("\n--- Test Results ---")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"F1-Score (Macro): {results['f1_macro']:.4f}")
    print(f"Precision (Macro): {results['precision_macro']:.4f}")
    print(f"Recall (Macro): {results['recall_macro']:.4f}")
    
    if 'ndcg@5' in results:
        print(f"NDCG@5: {results['ndcg@5']:.4f}")
        print(f"MAP: {results['map']:.4f}")
    
    # Step 9: Test on sample resume with explainability
    print("\n[Step 9] Testing with explainability on sample resume...")
    
    sample_resume = """
    John Smith - Senior Data Scientist
    Email: john.smith@email.com
    
    EXPERIENCE
    Senior Data Scientist at Tech Corp (2020-2023)
    - Developed machine learning models using Python, TensorFlow, scikit-learn
    - Built NLP pipelines for text classification
    - Led team of 3 data scientists
    
    SKILLS
    Python, TensorFlow, PyTorch, scikit-learn, Machine Learning, Deep Learning
    
    EDUCATION
    Master of Science in Computer Science, XYZ University (2018)
    """
    
    # Preprocess
    cleaned_sample = preprocessor.clean_text(sample_resume)
    
    # Predict
    pred, prob, _ = classifier.predict([cleaned_sample])
    
    predicted_indices = np.where(pred[0] == 1)[0]
    predicted_labels = [mlb.classes_[i] for i in predicted_indices]
    
    print("\n--- Sample Resume Predictions ---")
    if predicted_labels:
        for label in predicted_labels:
            idx = list(mlb.classes_).index(label)
            print(f"  • {label}: {prob[0][idx]:.4f}")
    else:
        print("No categories predicted above threshold")
        top_5 = np.argsort(prob[0])[-5:][::-1]
        print("\nTop 5 probabilities:")
        for idx in top_5:
            print(f"  • {mlb.classes_[idx]}: {prob[0][idx]:.4f}")
    
    # Generate explanation
    print("\n[Step 10] Generating explanation...")
    explainer = ExplainabilityAnalyzer(
        classifier.model,
        classifier.tokenizer,
        list(mlb.classes_)
    )
    
    explanation_report = explainer.generate_explanation_report(
        cleaned_sample, pred[0], prob[0]
    )
    
    print("\n--- Explanation Report ---")
    print(f"Summary: {explanation_report['summary']}")
    
    for label, details in explanation_report['detailed_explanations'].items():
        print(f"\n{label}:")
        print(f"  Explanation: {details['explanation']}")
        print(f"  Top 5 tokens: {[t[0] for t in details['top_contributing_tokens'][:5]]}")
    
    # Step 11: ATS Compatibility Check
    print("\n[Step 11] Checking ATS compatibility...")
    ats_checker = ATSCompatibilityChecker()
    ats_results = ats_checker.perform_full_check(sample_resume)
    
    print("\n--- ATS Compatibility Report ---")
    print(f"Overall Score: {ats_results['overall_score']:.2f}/100")
    print(f"ATS Friendly: {'✓ Yes' if ats_results['ats_friendly'] else '✗ No'}")
    print(f"Summary: {ats_results['summary']}")
    
    print("\nBreakdown:")
    print(f"  Formatting: {ats_results['formatting']['formatting_score']:.2f}/100")
    print(f"  Keywords: {ats_results['keywords']['keyword_score']:.2f}/100")
    print(f"  Structure: {ats_results['structure']['structure_score']:.2f}/100")
    print(f"  Readability: {ats_results['readability']['readability_score']:.2f}/100")
    
    if ats_results['all_recommendations']:
        print("\nRecommendations:")
        for rec in ats_results['all_recommendations'][:3]:
            print(f"  • {rec}")
    
    # Summary
    print("\n" + "=" * 80)
    print("WORKFLOW COMPLETE!")
    print("=" * 80)
    print("\nWhat was demonstrated:")
    print("✓ Data preprocessing and multi-label preparation")
    print("✓ Transformer model training with BERT")
    print("✓ Comprehensive evaluation (classification + ranking metrics)")
    print("✓ Explainability with attention analysis")
    print("✓ ATS compatibility checking")
    print("\nNext steps:")
    print("- Train with larger dataset for better performance")
    print("- Experiment with different transformer models")
    print("- Deploy as REST API using app.py")
    print("- Integrate into your recruitment pipeline")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nWorkflow interrupted by user.")
    except Exception as e:
        print(f"\n\nError occurred: {str(e)}")
        print("Please check the error message above and try again.")
        import traceback
        traceback.print_exc()
