import sys
import argparse
import torch
import numpy as np
import pickle
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from models.transformer_classifier import ResumeClassifier
from utils.ats_checker import ATSCompatibilityChecker
from utils.explainability import ExplainabilityAnalyzer
from utils.data_preprocessor import ResumePreprocessor


def parse_args():
    parser = argparse.ArgumentParser(description='Resume Classification Inference')
    parser.add_argument('--resume_text', type=str, required=True,
                       help='Resume text or path to resume file')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--mlb_path', type=str, required=True,
                       help='Path to MultiLabelBinarizer pickle file')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Prediction threshold')
    parser.add_argument('--check_ats', action='store_true',
                       help='Perform ATS compatibility check')
    parser.add_argument('--explain', action='store_true',
                       help='Generate explanation for predictions')
    
    return parser.parse_args()


def load_resume_text(text_or_path: str) -> str:
    if Path(text_or_path).exists():
        preprocessor = ResumePreprocessor()
        if text_or_path.endswith('.pdf'):
            return preprocessor.extract_text_from_pdf(text_or_path)
        elif text_or_path.endswith('.docx'):
            return preprocessor.extract_text_from_docx(text_or_path)
        else:
            with open(text_or_path, 'r', encoding='utf-8') as f:
                return f.read()
    else:
        return text_or_path


def main():
    args = parse_args()
    
    print("=" * 80)
    print("RESUME CLASSIFICATION INFERENCE")
    print("=" * 80)
    
    print("\n[1/5] Loading resume...")
    resume_text = load_resume_text(args.resume_text)
    print(f"Resume length: {len(resume_text)} characters")
    print(f"Preview: {resume_text[:200]}...")
    
    print("\n[2/5] Loading model...")
    with open(args.mlb_path, 'rb') as f:
        mlb = pickle.load(f)
    
    num_labels = len(mlb.classes_)
    classifier = ResumeClassifier(num_labels=num_labels)
    classifier.load_model(args.model_path)
    classifier.label_names = list(mlb.classes_)
    print(f"Model loaded from {args.model_path}")
    print(f"Number of labels: {num_labels}")
    
    print("\n[3/5] Preprocessing resume...")
    preprocessor = ResumePreprocessor()
    cleaned_text = preprocessor.clean_text(resume_text)
    
    print("\n[4/5] Predicting job categories...")
    predictions, probabilities, attentions = classifier.predict(
        [cleaned_text], 
        threshold=args.threshold
    )
    
    prediction = predictions[0]
    probability = probabilities[0]
    
    predicted_indices = np.where(prediction == 1)[0]
    predicted_labels = [mlb.classes_[i] for i in predicted_indices]
    predicted_probs = {mlb.classes_[i]: probability[i] for i in predicted_indices}
    
    print("\n" + "=" * 80)
    print("PREDICTION RESULTS")
    print("=" * 80)
    
    if len(predicted_labels) == 0:
        print("No categories predicted above threshold.")
        print("\nTop 5 probabilities:")
        top_indices = np.argsort(probability)[-5:][::-1]
        for idx in top_indices:
            print(f"  {mlb.classes_[idx]}: {probability[idx]:.4f}")
    else:
        print(f"\nPredicted Categories ({len(predicted_labels)}):")
        sorted_predictions = sorted(predicted_probs.items(), key=lambda x: x[1], reverse=True)
        for label, prob in sorted_predictions:
            confidence = "HIGH" if prob > 0.8 else "MEDIUM" if prob > 0.6 else "LOW"
            print(f"  • {label}: {prob:.4f} ({confidence} confidence)")
    
    print("=" * 80)
    
    if args.explain and len(predicted_labels) > 0:
        print("\n[5/5] Generating explanations...")
        explainer = ExplainabilityAnalyzer(
            classifier.model, 
            classifier.tokenizer, 
            list(mlb.classes_)
        )
        
        explanation_report = explainer.generate_explanation_report(
            cleaned_text, prediction, probability
        )
        
        print("\n" + "=" * 80)
        print("EXPLAINABILITY REPORT")
        print("=" * 80)
        print(f"\n{explanation_report['summary']}\n")
        
        for label, details in explanation_report['detailed_explanations'].items():
            print(f"\n--- {label} ({details['probability']*100:.2f}%) ---")
            print(f"Explanation: {details['explanation']}")
            print(f"\nTop Contributing Tokens:")
            for i, (token, score) in enumerate(details['top_contributing_tokens'][:10], 1):
                print(f"  {i}. {token}: {score:.4f}")
        
        print("=" * 80)
    
    if args.check_ats:
        print("\n[BONUS] ATS Compatibility Check...")
        ats_checker = ATSCompatibilityChecker()
        ats_results = ats_checker.perform_full_check(resume_text)
        
        print("\n" + "=" * 80)
        print("ATS COMPATIBILITY REPORT")
        print("=" * 80)
        print(f"\nOverall Score: {ats_results['overall_score']:.2f}/100")
        print(f"ATS Friendly: {'✓ YES' if ats_results['ats_friendly'] else '✗ NO'}")
        print(f"\nSummary: {ats_results['summary']}")
        
        print(f"\n--- Breakdown ---")
        print(f"Formatting Score: {ats_results['formatting']['formatting_score']:.2f}/100")
        print(f"Keyword Score: {ats_results['keywords']['keyword_score']:.2f}/100")
        print(f"Structure Score: {ats_results['structure']['structure_score']:.2f}/100")
        print(f"Readability Score: {ats_results['readability']['readability_score']:.2f}/100")
        
        print(f"\nTotal Keywords Found: {ats_results['keywords']['total_keywords']}")
        print(f"  • Technical Skills: {len(ats_results['keywords']['keyword_matches']['technical_skills'])}")
        print(f"  • Soft Skills: {len(ats_results['keywords']['keyword_matches']['soft_skills'])}")
        print(f"  • Education: {len(ats_results['keywords']['keyword_matches']['education'])}")
        print(f"  • Experience: {len(ats_results['keywords']['keyword_matches']['experience'])}")
        
        if ats_results['all_issues']:
            print(f"\n--- Issues Found ({len(ats_results['all_issues'])}) ---")
            for i, issue in enumerate(ats_results['all_issues'], 1):
                print(f"  {i}. {issue}")
        
        if ats_results['all_recommendations']:
            print(f"\n--- Recommendations ({len(ats_results['all_recommendations'])}) ---")
            for i, rec in enumerate(ats_results['all_recommendations'], 1):
                print(f"  {i}. {rec}")
        
        print("=" * 80)
    
    print("\n✓ Inference complete!")


if __name__ == "__main__":
    main()
