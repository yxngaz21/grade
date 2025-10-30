from flask import Flask, request, jsonify, render_template

import os
import requests
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# ============== CONFIG ==============
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# ============== UNIVERSAL PROMPT ==============
GRADING_PROMPT = """
You are an experienced teacher who grades student exams and provides warm, constructive feedback.

Your task is to assess a student's answers to a quiz or exam in any subject using the provided:
- Exam questions and their maximum marks
- Official answer key
- Student's answers

For each question:
1. Compare the student's answer to the correct one.
2. Award marks fairly (full, partial, or zero).
3. Give concise, personalized feedback based on accuracy, reasoning, structure, and understanding.

At the end, total the marks and provide an encouraging summary.

Return ONLY valid JSON in this exact format:
{
 "student_name": "Student Name",
 "exam_title": "Exam Title",
 "answers": [
   {
     "question_number": 1,
     "question_text": "...",
     "student_answer": "...",
     "correct_answer": "...",
     "marks_awarded": 0,
     "max_marks": 0,
     "feedback": "..."
   }
 ],
 "total_marks_awarded": 0,
 "total_marks_possible": 0,
 "overall_feedback": "..."
}
"""

# ============== ROUTE ==============
# Route for the homepage
@app.route('/')
def home():
    # Renders the 'index.html' file from the 'templates' folder
    return render_template('pages/index.html')

@app.route('/pages/homepage.html')
def homepage():
    # Renders the 'index.html' file from the 'templates' folder
    return render_template('pages/homepage.html')

@app.route('/pages/student_access.html')
def student_access():
    # Renders the 'index.html' file from the 'templates' folder
    return render_template('pages/student_access.html')

@app.route('/pages/student_dashboard.html')
def student_dashboard():
    # Renders the 'index.html' file from the 'templates' folder
    return render_template('pages/student_dashboard.html')

@app.route('/pages/student_signup.html')
def student_signup():
    # Renders the 'index.html' file from the 'templates' folder
    return render_template('pages/student_signup.html')

@app.route('/pages/teacher_dashboard.html')
def teacher_dashboard():
    # Renders the 'index.html' file from the 'templates' folder
    return render_template('pages/teacher_dashboard.html')

@app.route('/pages/teacher_login.html')
def teacher_login():
    # Renders the 'index.html' file from the 'templates' folder
    return render_template('pages/teacher_login.html')

@app.route('/pages/teacher_signup.html')
def teacher_signup():
    # Renders the 'index.html' file from the 'templates' folder
    return render_template('pages/teacher_signup.html')

@app.route("/grade_exam", methods=["POST"])
def grade_exam():
    try:
        data = request.get_json()
        student_name = data.get("student_name")
        exam_title = data.get("exam_title")
        questions = data.get("questions", [])
        answer_key = data.get("answer_key", [])
        student_answers = data.get("student_answers", [])

        if not (student_name and exam_title and questions and answer_key and student_answers):
            return jsonify({"error": "Missing required fields"}), 400

        # Compose input text for LLM
        llm_input = {
            "model": "google/gemini-2.5-flash-lite-preview-09-2025",
            "messages": [
                {"role": "system", "content": GRADING_PROMPT},
                {"role": "user", "content": f"""
Student Name: {student_name}
Exam Title: {exam_title}

Questions:
{questions}

Answer Key:
{answer_key}

Student Answers:
{student_answers}
"""}
            ],
        }

        # Call OpenRouter
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }
        response = requests.post("https://api.openrouter.ai/v1/chat/completions", headers=headers, json=llm_input)
        if response.status_code != 200:
            return jsonify({"error": f"OpenRouter error: {response.text}"}), 500

        result_text = response.json()["choices"][0]["message"]["content"]

        # Try parsing LLM output JSON safely
        import json
        try:
            graded = json.loads(result_text)
        except json.JSONDecodeError:
            return jsonify({"error": "Invalid JSON from model", "raw_output": result_text}), 500

        # Insert result into Supabase
        insert_data = {
            "student_name": graded.get("student_name"),
            "exam_title": graded.get("exam_title"),
            "total_marks_awarded": graded.get("total_marks_awarded"),
            "total_marks_possible": graded.get("total_marks_possible"),
            "overall_feedback": graded.get("overall_feedback"),
            "answers": graded.get("answers")
        }
        supabase.table("graded_results").insert(insert_data).execute()

        return jsonify({"success": True, "graded_result": graded})

    except Exception as e:
        return jsonify({"error": str(e), "success": False}), 500


if __name__ == "__main__":
    app.run(debug=True)
