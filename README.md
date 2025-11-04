# Repository Overview

This repository contains two main projects:

1. **GradeReveal** - AI-powered exam grading system
2. **Resume Classifier** - Transformer-based resume screening and classification system

---

## 1. GradeReveal

A Flask web application for automated exam grading using AI.

### Location
`/gradereveal`

### Features
- AI-assisted grading using OpenRouter (Gemini model)
- Static HTML dashboards for teachers and students
- JSON API for grade submission
- Supabase integration for result persistence

### Quick Start
```bash
cd gradereveal
pip install -r requirements.txt
python app.py
```

### Documentation
See `/gradereveal/README.md` for detailed documentation.

---

## 2. Resume Classifier

A comprehensive resume screening and classification system using deep neural networks (transformers).

### Location
`/resume_classifier`

### Key Features

#### 🤖 Transformer-Based Classification
- Uses BERT, DistilBERT, RoBERTa, or ALBERT
- Multi-label classification (resumes can match multiple job categories)
- Contextual embeddings for semantic understanding

#### 🔍 Explainability
- Attention weight visualization
- LIME explanations
- Gradient-based token importance
- Human-readable explanation reports

#### 📄 ATS Compatibility Checker
- Formatting analysis
- Keyword detection (technical/soft skills)
- Structure validation
- Readability scoring
- Actionable recommendations

#### 📊 Comprehensive Evaluation
- Classification metrics: Accuracy, Precision, Recall, F1
- Multi-label metrics: Hamming Loss, Jaccard Score
- Ranking metrics: NDCG@K, MAP, Recall@K
- Per-label performance analysis

### Quick Start

```bash
cd resume_classifier

# Install dependencies
pip install -r requirements.txt

# Create sample dataset
python -c "from utils.data_preprocessor import create_sample_dataset; create_sample_dataset('data/sample_resumes.csv', 500)"

# Train model
python train.py --data_path data/sample_resumes.csv --epochs 5

# Run inference
python inference.py \
    --resume_text "Your resume text..." \
    --model_path results/experiment_1/best_model.pt \
    --mlb_path results/experiment_1/label_binarizer.pkl \
    --explain \
    --check_ats

# Start API server
python app.py
```

### Documentation

- **README.md** - Overview and features
- **USAGE_GUIDE.md** - Detailed usage instructions
- **RESEARCH_IMPLEMENTATION.md** - Research paper implementation details
- **notebooks/** - Jupyter notebook demos

### Research Background

This implementation addresses research gaps identified in the literature survey:
1. ✅ Transformer architectures for resume classification
2. ✅ Explainable AI for transparency
3. ✅ Multi-label classification support
4. ✅ ATS compatibility checking
5. ✅ Comprehensive evaluation metrics (NDCG, MAP)
6. ✅ Open, reproducible implementation

### Use Cases

1. **Recruitment Automation**
   - Automatically screen incoming resumes
   - Categorize by job role
   - Rank candidates by relevance

2. **Career Counseling**
   - Help job seekers identify suitable roles
   - Provide feedback on resume quality
   - Suggest improvements

3. **ATS Optimization**
   - Check resume compatibility with ATS systems
   - Identify formatting issues
   - Recommend keyword improvements

### API Endpoints

When running `app.py`, the following endpoints are available:

- `GET /health` - Health check
- `POST /predict` - Classify resume
- `POST /predict_with_explanation` - Classify with explanations
- `POST /ats_check` - Check ATS compatibility
- `POST /full_analysis` - Complete analysis

### Example API Request

```python
import requests

response = requests.post('http://localhost:5000/full_analysis', json={
    'resume_text': 'Your resume text here...',
    'threshold': 0.5
})

result = response.json()
print(f"Predicted: {result['classification']['predicted_labels']}")
print(f"ATS Score: {result['ats_compatibility']['overall_score']}/100")
```

---

## Project Structure

```
.
├── gradereveal/                 # Exam grading system
│   ├── app.py
│   ├── requirements.txt
│   ├── static/
│   └── templates/
│
└── resume_classifier/           # Resume classification system
    ├── app.py                   # Flask API
    ├── train.py                 # Training script
    ├── inference.py             # Inference script
    ├── config.py                # Configuration
    ├── requirements.txt
    │
    ├── models/                  # Model implementations
    │   └── transformer_classifier.py
    │
    ├── utils/                   # Utilities
    │   ├── data_preprocessor.py
    │   ├── ats_checker.py
    │   ├── explainability.py
    │   └── evaluation.py
    │
    ├── data/                    # Datasets
    ├── results/                 # Training results
    ├── notebooks/               # Jupyter notebooks
    │
    └── docs/                    # Documentation
        ├── README.md
        ├── USAGE_GUIDE.md
        └── RESEARCH_IMPLEMENTATION.md
```

---

## Requirements

### GradeReveal
- Python 3.8+
- Flask
- OpenRouter API key
- Supabase credentials

### Resume Classifier
- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- 8GB+ RAM (16GB recommended)
- GPU optional (but recommended for training)

---

## Installation

### Install Both Projects

```bash
# Install GradeReveal
cd gradereveal
pip install -r requirements.txt
cd ..

# Install Resume Classifier
cd resume_classifier
pip install -r requirements.txt
cd ..
```

### Install Only Resume Classifier

```bash
cd resume_classifier
pip install -r requirements.txt
```

---

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

## License

MIT License - See LICENSE file for details.

---

## Citation

If you use the Resume Classifier in your research:

```bibtex
@software{resume_classifier_2025,
  title={Transformer-Based Resume Classifier with ATS and Explainability},
  year={2025},
  url={https://github.com/yourusername/repository},
  note={Implementation addressing research gaps in automated resume screening}
}
```

---

## Support

- **Issues**: Open a GitHub issue
- **Documentation**: See project-specific README files
- **Questions**: Check USAGE_GUIDE.md in resume_classifier/

---

## Acknowledgments

### Resume Classifier
Based on comprehensive literature survey covering:
- Deep learning approaches (CNN, RNN, Transformers)
- Graph Neural Networks
- Explainable AI
- Fair and ethical AI considerations

### GradeReveal
- OpenRouter API for LLM access
- Supabase for database
- Flask for web framework

---

**Last Updated**: 2025
