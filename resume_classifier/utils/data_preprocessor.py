import re
import string
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import PyPDF2
import docx
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import pickle


class ResumePreprocessor:
    def __init__(self):
        self.mlb = MultiLabelBinarizer()
        
    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text()
                return text
        except Exception as e:
            print(f"Error extracting PDF: {e}")
            return ""
    
    def extract_text_from_docx(self, docx_path: str) -> str:
        try:
            doc = docx.Document(docx_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            print(f"Error extracting DOCX: {e}")
            return ""
    
    def load_resume_dataset(self, data_path: str) -> pd.DataFrame:
        if data_path.endswith('.csv'):
            df = pd.read_csv(data_path)
        elif data_path.endswith('.json'):
            df = pd.read_json(data_path)
        else:
            raise ValueError("Unsupported file format. Use CSV or JSON.")
        
        required_columns = ['resume_text', 'category']
        if not all(col in df.columns for col in required_columns):
            if 'Resume' in df.columns:
                df = df.rename(columns={'Resume': 'resume_text'})
            if 'Category' in df.columns:
                df = df.rename(columns={'Category': 'category'})
        
        return df
    
    def preprocess_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        df['cleaned_text'] = df['resume_text'].apply(self.clean_text)
        
        df = df[df['cleaned_text'].str.len() > 50]
        
        df['text_length'] = df['cleaned_text'].apply(len)
        df['word_count'] = df['cleaned_text'].apply(lambda x: len(x.split()))
        
        return df
    
    def prepare_multilabel_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, MultiLabelBinarizer]:
        if 'categories' in df.columns:
            df['category_list'] = df['categories'].apply(lambda x: x if isinstance(x, list) else [x])
        else:
            df['category_list'] = df['category'].apply(lambda x: [x] if isinstance(x, str) else x)
        
        labels = self.mlb.fit_transform(df['category_list'])
        
        label_df = pd.DataFrame(labels, columns=self.mlb.classes_)
        df = pd.concat([df.reset_index(drop=True), label_df], axis=1)
        
        return df, self.mlb
    
    def split_data(self, df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1, 
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, 
                                             stratify=df['category'] if 'category' in df.columns else None)
        
        val_size_adjusted = val_size / (1 - test_size)
        train_df, val_df = train_test_split(train_df, test_size=val_size_adjusted, 
                                            random_state=random_state,
                                            stratify=train_df['category'] if 'category' in train_df.columns else None)
        
        return train_df, val_df, test_df
    
    def save_preprocessor(self, save_path: str):
        with open(save_path, 'wb') as f:
            pickle.dump(self.mlb, f)
    
    def load_preprocessor(self, load_path: str):
        with open(load_path, 'rb') as f:
            self.mlb = pickle.load(f)


def create_sample_dataset(output_path: str, num_samples: int = 100):
    categories = [
        "Data Science", "Software Engineer", "Web Developer", 
        "Machine Learning Engineer", "DevOps Engineer"
    ]
    
    sample_resumes = []
    for i in range(num_samples):
        category = np.random.choice(categories)
        
        if category == "Data Science":
            text = f"Data Scientist with {np.random.randint(1, 10)} years experience in Python, machine learning, deep learning, NLP, and data analysis. Expertise in scikit-learn, TensorFlow, PyTorch. Strong background in statistics and mathematics."
        elif category == "Software Engineer":
            text = f"Software Engineer with {np.random.randint(1, 10)} years experience in Java, C++, Python. Developed scalable applications, worked with microservices, REST APIs. Experience with Agile methodologies."
        elif category == "Web Developer":
            text = f"Web Developer with {np.random.randint(1, 10)} years experience in HTML, CSS, JavaScript, React, Angular, Node.js. Built responsive web applications, e-commerce platforms. Strong UI/UX skills."
        elif category == "Machine Learning Engineer":
            text = f"ML Engineer with {np.random.randint(1, 10)} years experience in deploying machine learning models, MLOps, computer vision, NLP. Expertise in TensorFlow, PyTorch, Docker, Kubernetes."
        else:
            text = f"DevOps Engineer with {np.random.randint(1, 10)} years experience in AWS, Azure, Docker, Kubernetes, Jenkins, CI/CD pipelines. Infrastructure as code, monitoring, automation."
        
        sample_resumes.append({
            'resume_text': text,
            'category': category
        })
    
    df = pd.DataFrame(sample_resumes)
    df.to_csv(output_path, index=False)
    print(f"Sample dataset created at {output_path}")
    return df


if __name__ == "__main__":
    preprocessor = ResumePreprocessor()
    
    sample_path = "../data/sample_resumes.csv"
    create_sample_dataset(sample_path, num_samples=500)
    
    df = preprocessor.load_resume_dataset(sample_path)
    df = preprocessor.preprocess_dataset(df)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Categories: {df['category'].unique()}")
