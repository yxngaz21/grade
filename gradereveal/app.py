from flask import Flask, request, jsonify, render_template

import json
import os
import re
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from supabase import Client, create_client

load_dotenv()

app = Flask(__name__)

# ============== CONFIG ==============
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash-lite-preview-09-2025")
OPENROUTER_FILE_PURPOSE = os.getenv("OPENROUTER_FILE_PURPOSE", "assistants")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase: Optional[Client] = None
if SUPABASE_URL and SUPABASE_KEY:
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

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

# ============== ROUTES ==============
@app.route('/')
def home():
    return render_template('pages/index.html')


@app.route('/pages/homepage.html')
def homepage():
    return render_template('pages/homepage.html')


@app.route('/pages/student_access.html')
def student_access():
    return render_template('pages/student_access.html')


@app.route('/pages/student_dashboard.html')
def student_dashboard():
    return render_template('pages/student_dashboard.html')


@app.route('/pages/student_signup.html')
def student_signup():
    return render_template('pages/student_signup.html')


@app.route('/pages/teacher_dashboard.html')
def teacher_dashboard():
    return render_template('pages/teacher_dashboard.html')


@app.route('/pages/teacher_login.html')
def teacher_login():
    return render_template('pages/teacher_login.html')


@app.route('/pages/teacher_signup.html')
def teacher_signup():
    return render_template('pages/teacher_signup.html')


# ============== HELPERS ==============
def _openrouter_url(path: str) -> str:
    return f"{OPENROUTER_BASE_URL.rstrip('/')}/{path.lstrip('/')}"


def _add_optional_headers(headers: Dict[str, str]) -> Dict[str, str]:
    site_url = os.getenv("OPENROUTER_SITE_URL")
    app_name = os.getenv("OPENROUTER_APP_NAME")
    if site_url:
        headers["HTTP-Referer"] = site_url
    if app_name:
        headers["X-Title"] = app_name
    return headers


def _build_exam_prompt_text(student_name: str, exam_title: str, questions: Any, answer_key: Any, student_answers: Any) -> str:
    lines: List[str] = [
        f"Student Name: {student_name}",
        f"Exam Title: {exam_title}",
        "",
        "Questions:",
    ]

    if isinstance(questions, list):
        for idx, question in enumerate(questions, start=1):
            if isinstance(question, dict):
                question_number = question.get("question_number") or question.get("number") or idx
                question_text = question.get("question_text") or question.get("text") or ""
                max_marks = question.get("max_marks")
                formatted = f"{question_number}. {question_text}".strip()
                if max_marks is not None:
                    formatted += f" (Max Marks: {max_marks})"
                lines.append(formatted)
            else:
                lines.append(f"{idx}. {question}")
    else:
        lines.append(str(questions))

    lines.extend(["", "Answer Key:"])
    if isinstance(answer_key, list):
        for idx, answer in enumerate(answer_key, start=1):
            if isinstance(answer, dict):
                answer_text = answer.get("correct_answer") or answer.get("answer") or ""
                lines.append(f"{idx}. {answer_text}")
            else:
                lines.append(f"{idx}. {answer}")
    else:
        lines.append(str(answer_key))

    lines.extend(["", "Student Answers:"])
    if isinstance(student_answers, list):
        for idx, answer in enumerate(student_answers, start=1):
            if isinstance(answer, dict):
                student_text = answer.get("student_answer") or answer.get("answer") or ""
                lines.append(f"{idx}. {student_text}")
            else:
                lines.append(f"{idx}. {answer}")
    else:
        lines.append(str(student_answers))

    return "\n".join(lines)


def _extract_text_from_response(payload: Dict[str, Any]) -> Optional[str]:
    if not isinstance(payload, dict):
        return None

    if "output" in payload:
        texts: List[str] = []
        for item in payload.get("output", []):
            if not isinstance(item, dict):
                continue
            if item.get("type") == "message":
                for content in item.get("content", []):
                    if not isinstance(content, dict):
                        continue
                    text_value = content.get("text") or content.get("output_text")
                    if isinstance(text_value, dict):
                        text_value = text_value.get("text")
                    if text_value:
                        texts.append(str(text_value))
            else:
                text_value = item.get("text")
                if text_value:
                    texts.append(str(text_value))
        if texts:
            return "\n".join(texts).strip()

    choices = payload.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message", {})
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict):
                        text_value = part.get("text") or part.get("output_text")
                        if text_value:
                            parts.append(str(text_value))
                if parts:
                    return "\n".join(parts).strip()
            elif isinstance(content, str):
                return content.strip()

    return None


def _extract_json_from_text(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
        if match:
            candidate = match.group(1)
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
        raise


def _call_openrouter(user_content: List[Dict[str, Any]], model: Optional[str] = None, system_prompt: Optional[str] = GRADING_PROMPT) -> Dict[str, Any]:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OpenRouter API key is not configured.")

    payload: Dict[str, Any] = {
        "model": model or OPENROUTER_MODEL,
        "input": [],
    }
    if system_prompt:
        payload["input"].append({
            "role": "system",
            "content": [{"type": "input_text", "text": system_prompt}],
        })
    payload["input"].append({
        "role": "user",
        "content": user_content,
    })

    headers = _add_optional_headers({
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    })

    response = requests.post(_openrouter_url("responses"), headers=headers, json=payload, timeout=90)
    if response.status_code >= 400:
        raise RuntimeError(f"OpenRouter error ({response.status_code}): {response.text}")
    return response.json()


def _upload_files_to_openrouter(files: List[Any]) -> List[Dict[str, Any]]:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OpenRouter API key is not configured.")

    uploaded: List[Dict[str, Any]] = []
    for file_storage in files:
        if not file_storage or not getattr(file_storage, "filename", None):
            continue

        stream = getattr(file_storage, "stream", None)
        if stream and hasattr(stream, "seek"):
            stream.seek(0)
        file_bytes = file_storage.read()
        if not file_bytes:
            continue

        files_payload = {
            "file": (file_storage.filename, file_bytes, file_storage.mimetype or "application/octet-stream"),
        }
        data = {"purpose": OPENROUTER_FILE_PURPOSE}
        headers = _add_optional_headers({"Authorization": f"Bearer {OPENROUTER_API_KEY}"})

        response = requests.post(
            _openrouter_url("files"),
            headers=headers,
            files=files_payload,
            data=data,
            timeout=90,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Failed to upload file '{file_storage.filename}': {response.text}")
        uploaded.append(response.json())

    if not uploaded:
        raise RuntimeError("No files were uploaded to OpenRouter.")

    return uploaded


def _insert_graded_result(graded: Dict[str, Any]) -> None:
    if not supabase or not isinstance(graded, dict):
        return

    insert_data = {
        "student_name": graded.get("student_name"),
        "exam_title": graded.get("exam_title"),
        "total_marks_awarded": graded.get("total_marks_awarded"),
        "total_marks_possible": graded.get("total_marks_possible"),
        "overall_feedback": graded.get("overall_feedback"),
        "answers": graded.get("answers"),
    }
    supabase.table("graded_results").insert(insert_data).execute()


def _grade_exam_with_json():
    data = request.get_json(force=True, silent=True)
    if data is None:
        raise ValueError("Invalid JSON payload.")

    required_fields = ["student_name", "exam_title", "questions", "answer_key", "student_answers"]
    missing = [field for field in required_fields if not data.get(field)]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    prompt_text = _build_exam_prompt_text(
        data["student_name"],
        data["exam_title"],
        data.get("questions", []),
        data.get("answer_key", []),
        data.get("student_answers", []),
    )

    response_payload = _call_openrouter([{"type": "input_text", "text": prompt_text}])
    response_text = _extract_text_from_response(response_payload)
    if not response_text:
        raise RuntimeError("OpenRouter returned an empty response.")

    try:
        graded = _extract_json_from_text(response_text)
    except json.JSONDecodeError:
        return jsonify({
            "error": "Invalid JSON from model",
            "raw_output": response_text,
            "openrouter_response": response_payload,
        }), 502

    _insert_graded_result(graded)
    return jsonify({"success": True, "graded_result": graded})


def _grade_exam_with_files():
    prompt = request.form.get("prompt")
    if not prompt:
        raise ValueError("Missing prompt text.")

    uploaded_files = request.files.getlist("files")
    if not uploaded_files:
        raise ValueError("At least one file must be provided.")

    uploaded_metadata = _upload_files_to_openrouter(uploaded_files)

    user_content: List[Dict[str, Any]] = [{"type": "input_text", "text": prompt}]
    attached_file_ids: List[str] = []
    for meta in uploaded_metadata:
        file_id = meta.get("id")
        if file_id:
            attached_file_ids.append(file_id)
            user_content.append({"type": "input_file", "file_id": file_id})

    if not attached_file_ids:
        raise RuntimeError("OpenRouter did not return file identifiers for the uploaded files.")

    response_payload = _call_openrouter(
        user_content,
        model=request.form.get("model") or OPENROUTER_MODEL,
        system_prompt=request.form.get("system_prompt") or GRADING_PROMPT,
    )

    response_text = _extract_text_from_response(response_payload)
    if not response_text:
        raise RuntimeError("OpenRouter returned an empty response.")

    try:
        graded = _extract_json_from_text(response_text)
    except json.JSONDecodeError:
        return jsonify({
            "error": "Invalid JSON from model",
            "raw_output": response_text,
            "openrouter_response": response_payload,
        }), 502

    _insert_graded_result(graded)
    return jsonify({
        "success": True,
        "graded_result": graded,
        "openrouter_response": response_payload,
        "uploaded_files": attached_file_ids,
    })


@app.route("/grade_exam", methods=["POST"])
def grade_exam():
    try:
        if request.content_type and request.content_type.startswith("multipart/form-data"):
            return _grade_exam_with_files()
        return _grade_exam_with_json()
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except requests.RequestException as exc:
        return jsonify({"error": f"OpenRouter request failed: {exc}"}), 502
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 502
    except Exception as exc:
        return jsonify({"error": str(exc), "success": False}), 500


if __name__ == "__main__":
    app.run(debug=True)
