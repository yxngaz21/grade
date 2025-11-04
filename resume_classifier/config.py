import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

MODEL_CONFIG = {
    "model_name": "bert-base-uncased",
    "max_length": 512,
    "batch_size": 16,
    "learning_rate": 2e-5,
    "num_epochs": 10,
    "warmup_steps": 500,
    "weight_decay": 0.01,
    "dropout": 0.1,
}

JOB_CATEGORIES = [
    "Advocate",
    "Arts",
    "Automation Testing",
    "Blockchain",
    "Business Analyst",
    "Civil Engineer",
    "Data Science",
    "Database",
    "DevOps Engineer",
    "DotNet Developer",
    "ETL Developer",
    "Electrical Engineering",
    "HR",
    "Hadoop",
    "Health and fitness",
    "Java Developer",
    "Mechanical Engineer",
    "Network Security Engineer",
    "Operations Manager",
    "PMO",
    "Python Developer",
    "SAP Developer",
    "Sales",
    "Testing",
    "Web Designing",
]

ATS_KEYWORDS = {
    "technical_skills": [
        "python", "java", "javascript", "c++", "sql", "html", "css",
        "react", "angular", "node", "django", "flask", "spring",
        "aws", "azure", "gcp", "docker", "kubernetes", "jenkins",
        "git", "agile", "scrum", "jira", "tensorflow", "pytorch",
        "machine learning", "deep learning", "nlp", "computer vision"
    ],
    "soft_skills": [
        "leadership", "communication", "teamwork", "problem solving",
        "critical thinking", "time management", "adaptability",
        "creativity", "attention to detail", "interpersonal"
    ],
    "education": [
        "bachelor", "master", "phd", "mba", "degree", "diploma",
        "certification", "graduate", "undergraduate"
    ],
    "experience": [
        "years", "experience", "worked", "developed", "managed",
        "led", "implemented", "designed", "created", "built"
    ]
}

EVALUATION_METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "hamming_loss",
    "jaccard_score",
    "ndcg",
    "map",
]
