import requests
import json

API_URL = "http://localhost:5000"

sample_resume = """
Jane Doe
Data Scientist & Machine Learning Engineer
Email: jane.doe@email.com | Phone: (555) 987-6543
LinkedIn: linkedin.com/in/janedoe | GitHub: github.com/janedoe

PROFESSIONAL SUMMARY
Experienced Data Scientist with 6+ years in machine learning, deep learning, and statistical analysis.
Expert in Python, TensorFlow, PyTorch, and deploying ML models to production.

EXPERIENCE

Senior Data Scientist | Tech Innovations Inc. | 2020 - Present
- Developed and deployed 15+ machine learning models using Python, TensorFlow, and scikit-learn
- Built NLP pipelines for sentiment analysis and text classification achieving 92% accuracy
- Led cross-functional team of 5 data scientists on customer churn prediction project
- Implemented MLOps best practices using Docker, Kubernetes, and CI/CD pipelines
- Reduced model inference time by 40% through optimization and distributed computing

Machine Learning Engineer | Data Solutions Corp | 2018 - 2020
- Created computer vision models for object detection using PyTorch and OpenCV
- Developed recommendation systems using collaborative filtering and deep learning
- Managed AWS infrastructure for model training and deployment
- Mentored 3 junior data scientists on ML best practices

TECHNICAL SKILLS
- Languages: Python, R, SQL, Java
- ML/DL: TensorFlow, PyTorch, scikit-learn, Keras, XGBoost
- NLP: NLTK, spaCy, Transformers, BERT, GPT
- Big Data: Spark, Hadoop, Hive
- Cloud: AWS (SageMaker, EC2, S3), GCP, Azure
- Tools: Docker, Kubernetes, Git, Jenkins, Airflow

EDUCATION
Master of Science in Data Science | Stanford University | 2018
Bachelor of Science in Computer Science | MIT | 2016

CERTIFICATIONS
- AWS Certified Machine Learning - Specialty
- TensorFlow Developer Certificate
- Deep Learning Specialization (Coursera)

PUBLICATIONS
- "Advanced Deep Learning Techniques for NLP" - Journal of AI Research, 2022
- "Scalable ML Systems in Production" - ML Conference, 2021
"""


def test_health():
    print("\n" + "="*80)
    print("Testing /health endpoint...")
    print("="*80)
    
    response = requests.get(f"{API_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_predict():
    print("\n" + "="*80)
    print("Testing /predict endpoint...")
    print("="*80)
    
    payload = {
        "resume_text": sample_resume,
        "threshold": 0.5
    }
    
    response = requests.post(f"{API_URL}/predict", json=payload)
    print(f"Status Code: {response.status_code}")
    
    result = response.json()
    if result.get('success'):
        print(f"\nPredicted Labels: {result['predicted_labels']}")
        print(f"\nPredicted Probabilities:")
        for label, prob in sorted(result['predicted_probabilities'].items(), 
                                  key=lambda x: x[1], reverse=True):
            print(f"  {label}: {prob:.4f}")
    else:
        print(f"Error: {result.get('error')}")


def test_predict_with_explanation():
    print("\n" + "="*80)
    print("Testing /predict_with_explanation endpoint...")
    print("="*80)
    
    payload = {
        "resume_text": sample_resume,
        "threshold": 0.5
    }
    
    response = requests.post(f"{API_URL}/predict_with_explanation", json=payload)
    print(f"Status Code: {response.status_code}")
    
    result = response.json()
    if result.get('success'):
        print(f"\nSummary: {result['summary']}")
        print(f"\nDetailed Explanations:")
        for label, details in result['explanations'].items():
            print(f"\n--- {label} ({details['probability']*100:.2f}%) ---")
            print(f"Explanation: {details['explanation']}")
            print(f"Top 5 Contributing Tokens:")
            for i, token_info in enumerate(details['top_tokens'][:5], 1):
                print(f"  {i}. {token_info['token']}: {token_info['score']:.4f}")
    else:
        print(f"Error: {result.get('error')}")


def test_ats_check():
    print("\n" + "="*80)
    print("Testing /ats_check endpoint...")
    print("="*80)
    
    payload = {
        "resume_text": sample_resume
    }
    
    response = requests.post(f"{API_URL}/ats_check", json=payload)
    print(f"Status Code: {response.status_code}")
    
    result = response.json()
    if result.get('success'):
        print(f"\nOverall Score: {result['overall_score']:.2f}/100")
        print(f"ATS Friendly: {result['ats_friendly']}")
        print(f"Summary: {result['summary']}")
        
        print(f"\nBreakdown:")
        for key, value in result['breakdown'].items():
            print(f"  {key}: {value:.2f}/100")
        
        print(f"\nTotal Keywords: {result['total_keywords']}")
        print(f"Keyword Matches:")
        for category, keywords in result['keyword_matches'].items():
            print(f"  {category}: {len(keywords)} keywords")
        
        if result['issues']:
            print(f"\nIssues ({len(result['issues'])}):")
            for issue in result['issues']:
                print(f"  • {issue}")
        
        if result['recommendations']:
            print(f"\nRecommendations ({len(result['recommendations'])}):")
            for rec in result['recommendations']:
                print(f"  • {rec}")
    else:
        print(f"Error: {result.get('error')}")


def test_full_analysis():
    print("\n" + "="*80)
    print("Testing /full_analysis endpoint...")
    print("="*80)
    
    payload = {
        "resume_text": sample_resume,
        "threshold": 0.5
    }
    
    response = requests.post(f"{API_URL}/full_analysis", json=payload)
    print(f"Status Code: {response.status_code}")
    
    result = response.json()
    if result.get('success'):
        print("\n--- CLASSIFICATION RESULTS ---")
        print(f"Summary: {result['classification']['summary']}")
        print(f"Predicted Labels: {result['classification']['predicted_labels']}")
        
        print("\n--- EXPLAINABILITY ---")
        for label, details in result['explainability'].items():
            print(f"\n{label} ({details['probability']*100:.2f}%):")
            print(f"  Top 3 tokens: {[t['token'] for t in details['top_tokens'][:3]]}")
        
        print("\n--- ATS COMPATIBILITY ---")
        print(f"Overall Score: {result['ats_compatibility']['overall_score']:.2f}/100")
        print(f"ATS Friendly: {result['ats_compatibility']['ats_friendly']}")
        print(f"Summary: {result['ats_compatibility']['summary']}")
    else:
        print(f"Error: {result.get('error')}")


def main():
    print("=" * 80)
    print("RESUME CLASSIFIER API TEST SUITE")
    print("=" * 80)
    print(f"API URL: {API_URL}")
    print("Make sure the API server is running: python app.py")
    
    try:
        test_health()
        test_predict()
        test_predict_with_explanation()
        test_ats_check()
        test_full_analysis()
        
        print("\n" + "="*80)
        print("ALL TESTS COMPLETED!")
        print("="*80)
        
    except requests.exceptions.ConnectionError:
        print("\n" + "="*80)
        print("ERROR: Could not connect to API server")
        print("Please start the server: python app.py")
        print("="*80)
    except Exception as e:
        print(f"\nError occurred: {str(e)}")


if __name__ == "__main__":
    main()
