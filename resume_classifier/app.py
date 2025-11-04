from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import numpy as np
import pickle
from pathlib import Path
import os
import sys

sys.path.append(str(Path(__file__).parent))

from models.transformer_classifier import ResumeClassifier
from utils.ats_checker import ATSCompatibilityChecker
from utils.explainability import ExplainabilityAnalyzer
from utils.data_preprocessor import ResumePreprocessor

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.getenv("MODEL_PATH", "results/experiment_1/best_model.pt")
MLB_PATH = os.getenv("MLB_PATH", "results/experiment_1/label_binarizer.pkl")

model = None
mlb = None
preprocessor = None
ats_checker = None
explainer = None


def load_model():
    global model, mlb, preprocessor, ats_checker, explainer
    
    if not os.path.exists(MODEL_PATH):
        print(f"Warning: Model not found at {MODEL_PATH}")
        print("Please train a model first using train.py")
        return False
    
    with open(MLB_PATH, 'rb') as f:
        mlb = pickle.load(f)
    
    num_labels = len(mlb.classes_)
    model = ResumeClassifier(num_labels=num_labels)
    model.load_model(MODEL_PATH)
    model.label_names = list(mlb.classes_)
    
    preprocessor = ResumePreprocessor()
    ats_checker = ATSCompatibilityChecker()
    explainer = ExplainabilityAnalyzer(model.model, model.tokenizer, list(mlb.classes_))
    
    print(f"Model loaded successfully from {MODEL_PATH}")
    print(f"Number of labels: {num_labels}")
    return True


@app.route('/')
def home():
    return jsonify({
        "message": "Resume Classifier API",
        "version": "1.0",
        "endpoints": {
            "/health": "Health check",
            "/predict": "POST - Classify resume",
            "/predict_with_explanation": "POST - Classify with explanations",
            "/ats_check": "POST - Check ATS compatibility",
            "/full_analysis": "POST - Complete analysis"
        }
    })


@app.route('/health')
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(model.device) if model else "N/A"
    })


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    try:
        data = request.get_json()
        resume_text = data.get('resume_text', '')
        threshold = data.get('threshold', 0.5)
        
        if not resume_text:
            return jsonify({"error": "resume_text is required"}), 400
        
        cleaned_text = preprocessor.clean_text(resume_text)
        
        predictions, probabilities, _ = model.predict([cleaned_text], threshold=threshold)
        
        prediction = predictions[0]
        probability = probabilities[0]
        
        predicted_indices = np.where(prediction == 1)[0]
        predicted_labels = [mlb.classes_[i] for i in predicted_indices]
        predicted_probs = {mlb.classes_[i]: float(probability[i]) for i in predicted_indices}
        
        all_probs = {mlb.classes_[i]: float(probability[i]) for i in range(len(mlb.classes_))}
        
        return jsonify({
            "success": True,
            "predicted_labels": predicted_labels,
            "predicted_probabilities": predicted_probs,
            "all_probabilities": all_probs,
            "threshold": threshold
        })
    
    except Exception as e:
        return jsonify({"error": str(e), "success": False}), 500


@app.route('/predict_with_explanation', methods=['POST'])
def predict_with_explanation():
    if model is None or explainer is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    try:
        data = request.get_json()
        resume_text = data.get('resume_text', '')
        threshold = data.get('threshold', 0.5)
        
        if not resume_text:
            return jsonify({"error": "resume_text is required"}), 400
        
        cleaned_text = preprocessor.clean_text(resume_text)
        
        predictions, probabilities, _ = model.predict([cleaned_text], threshold=threshold)
        
        prediction = predictions[0]
        probability = probabilities[0]
        
        explanation_report = explainer.generate_explanation_report(
            cleaned_text, prediction, probability
        )
        
        top_tokens_by_label = {}
        for label, details in explanation_report['detailed_explanations'].items():
            top_tokens_by_label[label] = [
                {"token": t[0], "score": float(t[1])} 
                for t in details['top_contributing_tokens']
            ]
        
        return jsonify({
            "success": True,
            "predicted_labels": explanation_report['predicted_labels'],
            "probabilities": explanation_report['probabilities'],
            "summary": explanation_report['summary'],
            "explanations": {
                label: {
                    "probability": details['probability'],
                    "explanation": details['explanation'],
                    "top_tokens": top_tokens_by_label.get(label, [])
                }
                for label, details in explanation_report['detailed_explanations'].items()
            }
        })
    
    except Exception as e:
        return jsonify({"error": str(e), "success": False}), 500


@app.route('/ats_check', methods=['POST'])
def ats_check():
    if ats_checker is None:
        return jsonify({"error": "ATS checker not loaded"}), 500
    
    try:
        data = request.get_json()
        resume_text = data.get('resume_text', '')
        
        if not resume_text:
            return jsonify({"error": "resume_text is required"}), 400
        
        ats_results = ats_checker.perform_full_check(resume_text)
        
        return jsonify({
            "success": True,
            "overall_score": ats_results['overall_score'],
            "ats_friendly": ats_results['ats_friendly'],
            "summary": ats_results['summary'],
            "breakdown": {
                "formatting_score": ats_results['formatting']['formatting_score'],
                "keyword_score": ats_results['keywords']['keyword_score'],
                "structure_score": ats_results['structure']['structure_score'],
                "readability_score": ats_results['readability']['readability_score']
            },
            "keyword_matches": ats_results['keywords']['keyword_matches'],
            "total_keywords": ats_results['keywords']['total_keywords'],
            "issues": ats_results['all_issues'],
            "recommendations": ats_results['all_recommendations']
        })
    
    except Exception as e:
        return jsonify({"error": str(e), "success": False}), 500


@app.route('/full_analysis', methods=['POST'])
def full_analysis():
    if model is None or ats_checker is None or explainer is None:
        return jsonify({"error": "Services not loaded"}), 500
    
    try:
        data = request.get_json()
        resume_text = data.get('resume_text', '')
        threshold = data.get('threshold', 0.5)
        
        if not resume_text:
            return jsonify({"error": "resume_text is required"}), 400
        
        cleaned_text = preprocessor.clean_text(resume_text)
        
        predictions, probabilities, _ = model.predict([cleaned_text], threshold=threshold)
        
        prediction = predictions[0]
        probability = probabilities[0]
        
        explanation_report = explainer.generate_explanation_report(
            cleaned_text, prediction, probability
        )
        
        ats_results = ats_checker.perform_full_check(resume_text)
        
        return jsonify({
            "success": True,
            "classification": {
                "predicted_labels": explanation_report['predicted_labels'],
                "probabilities": explanation_report['probabilities'],
                "summary": explanation_report['summary']
            },
            "explainability": {
                label: {
                    "probability": details['probability'],
                    "explanation": details['explanation'],
                    "top_tokens": [
                        {"token": t[0], "score": float(t[1])} 
                        for t in details['top_contributing_tokens'][:10]
                    ]
                }
                for label, details in explanation_report['detailed_explanations'].items()
            },
            "ats_compatibility": {
                "overall_score": ats_results['overall_score'],
                "ats_friendly": ats_results['ats_friendly'],
                "summary": ats_results['summary'],
                "breakdown": {
                    "formatting_score": ats_results['formatting']['formatting_score'],
                    "keyword_score": ats_results['keywords']['keyword_score'],
                    "structure_score": ats_results['structure']['structure_score'],
                    "readability_score": ats_results['readability']['readability_score']
                },
                "issues": ats_results['all_issues'],
                "recommendations": ats_results['all_recommendations']
            }
        })
    
    except Exception as e:
        return jsonify({"error": str(e), "success": False}), 500


if __name__ == '__main__':
    print("=" * 80)
    print("RESUME CLASSIFIER API")
    print("=" * 80)
    
    if load_model():
        print("\nStarting Flask server...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("\nERROR: Could not load model. Please train a model first:")
        print("  python train.py --data_path data/resumes.csv")
        print("\nStarting API anyway (some endpoints will not work)...")
        app.run(debug=True, host='0.0.0.0', port=5000)
