#!/bin/bash

# Resume Classifier Quick Start Script
# This script helps you get started with the resume classifier

set -e  # Exit on error

echo "=========================================="
echo "Resume Classifier - Quick Start"
echo "=========================================="
echo ""

# Check Python version
echo "[1/6] Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"
echo ""

# Install dependencies
echo "[2/6] Installing dependencies..."
echo "This may take a few minutes..."
pip install -q -r requirements.txt
echo "✓ Dependencies installed"
echo ""

# Create directories
echo "[3/6] Creating directories..."
mkdir -p data results models notebooks
echo "✓ Directories created"
echo ""

# Generate sample dataset
echo "[4/6] Generating sample dataset..."
python3 << EOF
from utils.data_preprocessor import create_sample_dataset
create_sample_dataset('data/sample_resumes.csv', num_samples=200)
print("✓ Sample dataset created (200 resumes)")
EOF
echo ""

# Train a quick demo model
echo "[5/6] Training demo model (2 epochs)..."
echo "Note: For production, train with more epochs (10-15)"
python3 train.py \
    --data_path data/sample_resumes.csv \
    --epochs 2 \
    --batch_size 8 \
    --output_dir results/quickstart_demo

echo ""
echo "[6/6] Testing inference..."

# Test inference
python3 << EOF
import sys
import pickle
from models.transformer_classifier import ResumeClassifier
from utils.ats_checker import ATSCompatibilityChecker
from utils.data_preprocessor import ResumePreprocessor

# Load model
with open('results/quickstart_demo/label_binarizer.pkl', 'rb') as f:
    mlb = pickle.load(f)

classifier = ResumeClassifier(num_labels=len(mlb.classes_))
classifier.load_model('results/quickstart_demo/best_model.pt')

# Test resume
test_resume = """
John Smith - Data Scientist
Email: john@email.com

EXPERIENCE
Senior Data Scientist at Tech Corp (2020-2023)
- Developed ML models using Python, TensorFlow, scikit-learn
- Built NLP pipelines for text classification
- Led team of 3 data scientists

SKILLS
Python, TensorFlow, PyTorch, Machine Learning, Deep Learning

EDUCATION
Master of Science in Computer Science (2018)
"""

# Predict
preprocessor = ResumePreprocessor()
cleaned = preprocessor.clean_text(test_resume)
predictions, probabilities, _ = classifier.predict([cleaned])

print("\n" + "="*60)
print("SAMPLE PREDICTION")
print("="*60)

predicted_labels = [mlb.classes_[i] for i, p in enumerate(predictions[0]) if p == 1]

if predicted_labels:
    print("\nPredicted Categories:")
    for label in predicted_labels:
        idx = list(mlb.classes_).index(label)
        print(f"  • {label}: {probabilities[0][idx]:.4f}")
else:
    print("\nNo categories above threshold. Top 3:")
    import numpy as np
    top_3 = np.argsort(probabilities[0])[-3:][::-1]
    for idx in top_3:
        print(f"  • {mlb.classes_[idx]}: {probabilities[0][idx]:.4f}")

# ATS Check
ats_checker = ATSCompatibilityChecker()
ats_results = ats_checker.perform_full_check(test_resume)

print("\nATS Compatibility:")
print(f"  Overall Score: {ats_results['overall_score']:.2f}/100")
print(f"  ATS Friendly: {'✓ Yes' if ats_results['ats_friendly'] else '✗ No'}")
print("="*60)

print("\n✓ Inference test complete!")
EOF

echo ""
echo "=========================================="
echo "Quick Start Complete!"
echo "=========================================="
echo ""
echo "What's Next?"
echo ""
echo "1. Try the interactive notebook:"
echo "   jupyter notebook notebooks/resume_classifier_demo.ipynb"
echo ""
echo "2. Run the example workflow:"
echo "   python example_workflow.py"
echo ""
echo "3. Start the API server:"
echo "   python app.py"
echo "   Then test with: python test_api.py"
echo ""
echo "4. Train with your own data:"
echo "   python train.py --data_path path/to/your/data.csv --epochs 10"
echo ""
echo "5. Read the documentation:"
echo "   - README.md (overview)"
echo "   - USAGE_GUIDE.md (detailed instructions)"
echo "   - RESEARCH_IMPLEMENTATION.md (research details)"
echo ""
echo "=========================================="
