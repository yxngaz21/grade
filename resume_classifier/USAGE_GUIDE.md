# Resume Classifier - Usage Guide

## Quick Start Guide

### 1. Installation

```bash
# Navigate to project directory
cd resume_classifier

# Install dependencies
pip install -r requirements.txt

# Optional: Download spaCy model
python -m spacy download en_core_web_sm
```

### 2. Prepare Your Dataset

#### Option A: Use Your Own Dataset

Create a CSV file with the following format:

```csv
resume_text,category
"Resume content here...",Data Science
"Another resume...",Software Engineer
```

#### Option B: Generate Sample Dataset

```python
from utils.data_preprocessor import create_sample_dataset

create_sample_dataset("data/my_resumes.csv", num_samples=1000)
```

### 3. Train the Model

Basic training:

```bash
python train.py --data_path data/resumes.csv
```

Advanced training with custom parameters:

```bash
python train.py \
    --data_path data/resumes.csv \
    --model_name roberta-base \
    --epochs 15 \
    --batch_size 32 \
    --learning_rate 3e-5 \
    --output_dir results/my_experiment
```

### 4. Use the Trained Model

#### Command Line Inference

```bash
# Basic prediction
python inference.py \
    --resume_text "Your resume text here..." \
    --model_path results/experiment_1/best_model.pt \
    --mlb_path results/experiment_1/label_binarizer.pkl

# With explanations and ATS check
python inference.py \
    --resume_text path/to/resume.pdf \
    --model_path results/experiment_1/best_model.pt \
    --mlb_path results/experiment_1/label_binarizer.pkl \
    --explain \
    --check_ats
```

#### Python API

```python
import pickle
from models.transformer_classifier import ResumeClassifier
from utils.ats_checker import ATSCompatibilityChecker

# Load model
with open('results/experiment_1/label_binarizer.pkl', 'rb') as f:
    mlb = pickle.load(f)

classifier = ResumeClassifier(num_labels=len(mlb.classes_))
classifier.load_model('results/experiment_1/best_model.pt')

# Predict
resume_text = "Data Scientist with Python, ML..."
predictions, probabilities, _ = classifier.predict([resume_text])

# Get predicted labels
predicted_labels = [mlb.classes_[i] for i, pred in enumerate(predictions[0]) if pred == 1]
print(f"Predicted: {predicted_labels}")

# ATS check
ats_checker = ATSCompatibilityChecker()
ats_results = ats_checker.perform_full_check(resume_text)
print(f"ATS Score: {ats_results['overall_score']}/100")
```

#### REST API

Start the Flask server:

```bash
python app.py
```

Make API requests:

```python
import requests

# Predict
response = requests.post('http://localhost:5000/predict', json={
    'resume_text': 'Your resume text...',
    'threshold': 0.5
})
print(response.json())

# Full analysis
response = requests.post('http://localhost:5000/full_analysis', json={
    'resume_text': 'Your resume text...',
    'threshold': 0.5
})
print(response.json())
```

## Configuration

### Model Configuration

Edit `config.py` to customize:

```python
MODEL_CONFIG = {
    "model_name": "bert-base-uncased",  # or distilbert, roberta, albert
    "max_length": 512,
    "batch_size": 16,
    "learning_rate": 2e-5,
    "num_epochs": 10,
}
```

### Job Categories

Add or modify job categories in `config.py`:

```python
JOB_CATEGORIES = [
    "Data Science",
    "Software Engineer",
    # Add more...
]
```

### ATS Keywords

Customize ATS keyword detection in `config.py`:

```python
ATS_KEYWORDS = {
    "technical_skills": ["python", "java", "sql", ...],
    "soft_skills": ["leadership", "communication", ...],
    # Add more categories...
}
```

## Advanced Usage

### Multi-GPU Training

```python
import torch

# Automatically uses all available GPUs
if torch.cuda.device_count() > 1:
    model = torch.nn.DataParallel(model)
```

### Custom Data Preprocessing

```python
from utils.data_preprocessor import ResumePreprocessor

preprocessor = ResumePreprocessor()

# Add custom cleaning rules
def custom_clean(text):
    text = preprocessor.clean_text(text)
    # Add your custom logic
    return text
```

### Custom Evaluation Metrics

```python
from utils.evaluation import MultiLabelEvaluator

evaluator = MultiLabelEvaluator(label_names)

# Calculate custom metrics
results = evaluator.evaluate_comprehensive(y_true, y_pred, y_scores)

# Add custom metrics
custom_metric = calculate_my_metric(y_true, y_pred)
results['custom_metric'] = custom_metric
```

### Explainability Customization

```python
from utils.explainability import ExplainabilityAnalyzer

explainer = ExplainabilityAnalyzer(model, tokenizer, label_names)

# Get attention weights for specific layer
tokens, importance = explainer.get_attention_weights(text, layer=-2)

# Visualize top K tokens
explainer.visualize_attention(text, save_path='attention.png', top_k=30)
```

## Troubleshooting

### Out of Memory (OOM) Errors

1. Reduce batch size: `--batch_size 8`
2. Reduce max sequence length: `--max_length 256`
3. Use smaller model: `--model_name distilbert-base-uncased`
4. Enable gradient checkpointing (add to model code)

### Low Accuracy

1. Train for more epochs: `--epochs 20`
2. Try different model: `--model_name roberta-base`
3. Increase dataset size
4. Adjust learning rate: `--learning_rate 1e-5`
5. Check data quality and balance

### Slow Training

1. Use GPU if available (automatically detected)
2. Increase batch size: `--batch_size 32`
3. Use DistilBERT for faster training
4. Reduce max_length: `--max_length 256`

### API Connection Issues

1. Check server is running: `python app.py`
2. Verify port is not in use: `lsof -i :5000`
3. Check firewall settings
4. Use correct URL: `http://localhost:5000`

## Performance Optimization

### Inference Speed

```python
# Use half precision (FP16)
model.half()

# Batch predictions
predictions, probs, _ = classifier.predict(batch_of_texts)

# Use smaller model for production
classifier = ResumeClassifier(model_name='distilbert-base-uncased')
```

### Model Serving

#### Using Flask (Development)

```bash
python app.py
```

#### Using Gunicorn (Production)

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

#### Using Docker

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 5000
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
```

## Best Practices

### Data Preparation

1. **Clean data**: Remove duplicates, fix encoding issues
2. **Balance classes**: Use stratified sampling
3. **Split properly**: 70% train, 15% val, 15% test
4. **Augmentation**: Paraphrase, synonym replacement (optional)

### Training

1. **Monitor metrics**: Watch both training and validation loss
2. **Early stopping**: Stop if validation loss increases
3. **Save checkpoints**: Save best model based on validation metrics
4. **Log experiments**: Use TensorBoard or Weights & Biases

### Evaluation

1. **Multiple metrics**: Don't rely on accuracy alone
2. **Per-label analysis**: Check performance for each category
3. **Error analysis**: Review misclassified samples
4. **Cross-validation**: Use K-fold for small datasets

### Deployment

1. **Version control**: Track model versions
2. **API rate limiting**: Prevent abuse
3. **Logging**: Log all predictions for monitoring
4. **A/B testing**: Compare model versions
5. **Monitoring**: Track performance metrics in production

## Integration Examples

### Job Application System

```python
def process_application(resume_file, job_posting):
    # Extract text
    resume_text = extract_text(resume_file)
    
    # Classify
    predictions, probs, _ = classifier.predict([resume_text])
    
    # Check ATS compatibility
    ats_score = ats_checker.perform_full_check(resume_text)
    
    # Calculate match score
    job_categories = get_job_categories(job_posting)
    match_score = calculate_match(predictions, job_categories)
    
    return {
        'categories': predictions,
        'ats_score': ats_score['overall_score'],
        'match_score': match_score,
        'recommendations': ats_score['all_recommendations']
    }
```

### Resume Feedback Tool

```python
def generate_feedback(resume_text):
    # Classify
    predictions, probs, _ = classifier.predict([resume_text])
    
    # Explain
    explainer = ExplainabilityAnalyzer(model, tokenizer, labels)
    explanation = explainer.generate_explanation_report(
        resume_text, predictions[0], probs[0]
    )
    
    # ATS check
    ats_results = ats_checker.perform_full_check(resume_text)
    
    return {
        'suitable_roles': explanation['predicted_labels'],
        'strengths': extract_strengths(explanation),
        'ats_score': ats_results['overall_score'],
        'improvements': ats_results['all_recommendations']
    }
```

## FAQ

**Q: Can I use this for resumes in other languages?**
A: Yes, but you'll need to use multilingual models like `bert-base-multilingual-cased` or language-specific models.

**Q: How many resumes do I need for training?**
A: Minimum 50-100 per category. More is better - aim for 500+ total.

**Q: Can I add new job categories after training?**
A: You'll need to retrain the model with the new categories included.

**Q: How do I improve ATS compatibility scores?**
A: Check the recommendations in the ATS report and modify the resume accordingly.

**Q: Can I use this commercially?**
A: Yes, the code is MIT licensed. Check transformer model licenses separately.

**Q: How accurate is the classifier?**
A: Depends on data quality and size. Typically 80-95% accuracy with good data.

## Support

For issues, questions, or contributions:
- Open an issue on GitHub
- Check the documentation
- Review example notebooks

## Next Steps

1. **Experiment**: Try different models and hyperparameters
2. **Customize**: Adapt ATS checker for your use case
3. **Scale**: Deploy with proper infrastructure
4. **Monitor**: Track performance in production
5. **Improve**: Continuously retrain with new data
