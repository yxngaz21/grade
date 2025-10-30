import requests

data = {
    "student_name": "John",
    "exam_title": "Science Quiz 1",
    "questions": [
        {"question_number": 1, "question_text": "What is photosynthesis?", "max_marks": 3},
        {"question_number": 2, "question_text": "What is H2O commonly known as?", "max_marks": 2}
    ],
    "answer_key": [
        "Photosynthesis is the process by which green plants use sunlight to make food from carbon dioxide and water.",
        "H2O is the chemical formula for water."
    ],
    "student_answers": [
        "Photosynthesis is how plants make food using sunlight.",
        "H2O means water."
    ]
}

response = requests.post("http://127.0.0.1:5000/grade_exam", json=data)
print(response.json())
