from flask import Flask, request, jsonify, render_template

import json
import mimetypes
import os
import re
from typing import Any, Dict, Iterable, List, Optional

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
OPENROUTER_TIMEOUT = int(os.getenv("OPENROUTER_TIMEOUT", "90"))

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
SUPABASE_STORAGE_BUCKET = os.getenv("SUPABASE_STORAGE_BUCKET", "exam-materials")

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


def _normalize_to_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        result: List[str] = []
        for item in value:
            if item is None:
                continue
            result.append(str(item))
        return result
    return [str(value)]


def _get_response_attr(response: Any, attr: str) -> Any:
    if response is None:
        return None
    if hasattr(response, attr):
        return getattr(response, attr)
    if isinstance(response, dict):
        return response.get(attr)
    return None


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

    response = requests.post(
        _openrouter_url("responses"),
        headers=headers,
        json=payload,
        timeout=OPENROUTER_TIMEOUT,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"OpenRouter error ({response.status_code}): {response.text}")
    return response.json()


def _upload_file_payloads_to_openrouter(file_payloads: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OpenRouter API key is not configured.")

    uploaded: List[Dict[str, Any]] = []
    for payload in file_payloads:
        name = payload.get("name") or "file"
        content = payload.get("content")
        if isinstance(content, str):
            content = content.encode("utf-8")
        if not content:
            continue

        mime_type = payload.get("mime_type") or mimetypes.guess_type(name)[0] or "application/octet-stream"
        files_payload = {
            "file": (name, content, mime_type),
        }
        data = {"purpose": payload.get("purpose") or OPENROUTER_FILE_PURPOSE}
        headers = _add_optional_headers({"Authorization": f"Bearer {OPENROUTER_API_KEY}"})

        response = requests.post(
            _openrouter_url("files"),
            headers=headers,
            files=files_payload,
            data=data,
            timeout=OPENROUTER_TIMEOUT,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Failed to upload file '{name}': {response.text}")
        uploaded.append(response.json())

    if not uploaded:
        raise RuntimeError("No files were uploaded to OpenRouter.")

    return uploaded


def _upload_files_to_openrouter(files: Iterable[Any]) -> List[Dict[str, Any]]:
    file_payloads: List[Dict[str, Any]] = []
    for file_storage in files:
        if not file_storage or not getattr(file_storage, "filename", None):
            continue

        stream = getattr(file_storage, "stream", None)
        if stream and hasattr(stream, "seek"):
            stream.seek(0)
        file_bytes = file_storage.read()
        if not file_bytes:
            continue

        file_payloads.append({
            "name": file_storage.filename,
            "content": file_bytes,
            "mime_type": file_storage.mimetype or "application/octet-stream",
        })

    return _upload_file_payloads_to_openrouter(file_payloads)


def _download_supabase_files(paths: Iterable[str], bucket: Optional[str] = None) -> List[Dict[str, Any]]:
    if not supabase:
        raise RuntimeError("Supabase client is not configured.")

    bucket_name = bucket or SUPABASE_STORAGE_BUCKET
    storage_client = supabase.storage.from_(bucket_name)

    file_payloads: List[Dict[str, Any]] = []
    for raw_path in paths:
        path = str(raw_path or "").strip()
        if not path:
            continue
        normalized_path = path.lstrip("/")
        try:
            file_bytes = storage_client.download(normalized_path)
        except Exception as exc:  # pragma: no cover - network operation
            raise RuntimeError(f"Failed to download Supabase file '{path}': {exc}") from exc

        if isinstance(file_bytes, str):
            file_bytes = file_bytes.encode("utf-8")
        if not file_bytes:
            raise RuntimeError(f"Supabase file '{path}' is empty.")

        filename = os.path.basename(normalized_path) or f"file_{len(file_payloads) + 1}"
        file_payloads.append({
            "name": filename,
            "content": file_bytes,
            "mime_type": mimetypes.guess_type(filename)[0] or "application/octet-stream",
            "path": normalized_path,
            "bucket": bucket_name,
        })

    return file_payloads


def _insert_graded_result(graded: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Optional[List[Dict[str, Any]]]:
    if not supabase or not isinstance(graded, dict):
        return None

    minimal_insert = {
        "student_name": graded.get("student_name"),
        "exam_title": graded.get("exam_title"),
        "total_marks_awarded": graded.get("total_marks_awarded"),
        "total_marks_possible": graded.get("total_marks_possible"),
        "overall_feedback": graded.get("overall_feedback"),
        "answers": graded.get("answers"),
    }

    final_insert = dict(minimal_insert)
    if extra:
        for key, value in extra.items():
            if value is not None:
                final_insert[key] = value

    response = supabase.table("graded_results").insert(final_insert).execute()
    error = _get_response_attr(response, "error")
    if error and extra:
        app.logger.warning("Supabase insert failed with extra fields: %s", error)
        fallback_response = supabase.table("graded_results").insert(minimal_insert).execute()
        fallback_error = _get_response_attr(fallback_response, "error")
        if fallback_error:
            raise RuntimeError(f"Supabase insert error: {fallback_error}")
        return _get_response_attr(fallback_response, "data")
    if error:
        raise RuntimeError(f"Supabase insert error: {error}")
    return _get_response_attr(response, "data")


def _update_exam_status(exam_id: Optional[str], status: str) -> None:
    if not supabase or not exam_id:
        return
    response = supabase.table("exams").update({"status": status}).eq("id", exam_id).execute()
    error = _get_response_attr(response, "error")
    if error:
        app.logger.warning("Failed to update exam %s status to %s: %s", exam_id, status, error)


def _grade_exam_with_json(data: Optional[Dict[str, Any]] = None):
    if data is None:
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


def _grade_exam_from_supabase(data: Dict[str, Any]):
    if not isinstance(data, dict):
        raise ValueError("Invalid JSON payload.")
    if not supabase:
        raise RuntimeError("Supabase client is not configured.")

    bucket = data.get("supabase_bucket") or data.get("bucket") or SUPABASE_STORAGE_BUCKET
    exam_id = data.get("exam_id") or data.get("examId")

    exam_record: Optional[Dict[str, Any]] = None
    if exam_id:
        response = supabase.table("exams").select("*").eq("id", exam_id).single().execute()
        error = _get_response_attr(response, "error")
        if error:
            raise RuntimeError(f"Supabase exams lookup failed: {error}")
        exam_record = _get_response_attr(response, "data")
        if not exam_record:
            raise ValueError(f"Exam '{exam_id}' not found.")

    question_paths = _normalize_to_list(data.get("question_paper_paths") or data.get("question_paths"))
    answer_key_paths = _normalize_to_list(data.get("answer_key_paths") or data.get("answer_paths"))
    student_paths = _normalize_to_list(data.get("student_sheet_paths") or data.get("student_answers_paths"))

    if exam_record:
        if not question_paths:
            question_paths = _normalize_to_list(exam_record.get("question_paper_path"))
        if not answer_key_paths:
            answer_key_paths = _normalize_to_list(exam_record.get("answer_key_path"))
        if not student_paths:
            student_paths = _normalize_to_list(exam_record.get("student_sheet_paths"))

    if not any([question_paths, answer_key_paths, student_paths]):
        raise ValueError("No Supabase file paths provided for grading.")

    question_payloads = _download_supabase_files(question_paths, bucket) if question_paths else []
    answer_payloads = _download_supabase_files(answer_key_paths, bucket) if answer_key_paths else []
    student_payloads = _download_supabase_files(student_paths, bucket) if student_paths else []

    all_payloads = question_payloads + answer_payloads + student_payloads
    uploaded_meta = _upload_file_payloads_to_openrouter(all_payloads)

    if len(uploaded_meta) != len(all_payloads):
        raise RuntimeError("OpenRouter did not acknowledge all uploaded files.")

    subject = data.get("subject") or (exam_record.get("subject") if exam_record else None)
    semester = data.get("semester") or (exam_record.get("semester") if exam_record else None)
    tags = data.get("tags") or (exam_record.get("tags") if exam_record else None)

    student_name = data.get("student_name") or data.get("studentName")
    exam_title = (
        data.get("exam_title")
        or data.get("examTitle")
        or (exam_record.get("exam_name") if exam_record else None)
    )

    prompt = data.get("prompt")
    if not prompt:
        lines: List[str] = []
        if student_name:
            lines.append(f"Student Name: {student_name}")
        if exam_title:
            lines.append(f"Exam Title: {exam_title}")
        if subject:
            lines.append(f"Subject: {subject}")
        if semester:
            lines.append(f"Semester: {semester}")
        if tags:
            if isinstance(tags, (list, tuple, set)):
                tags_line = ", ".join(str(tag) for tag in tags if tag is not None)
            else:
                tags_line = str(tags)
            if tags_line:
                lines.append(f"Tags: {tags_line}")
        if lines:
            lines.append("")
        lines.append("The following exam materials are attached. Use them to grade the student response(s):")
        if question_payloads:
            lines.append(" - Question Paper(s): " + ", ".join(item['name'] for item in question_payloads))
        if answer_payloads:
            lines.append(" - Answer Key(s): " + ", ".join(item['name'] for item in answer_payloads))
        if student_payloads:
            lines.append(" - Student Answer Sheet(s): " + ", ".join(item['name'] for item in student_payloads))
        lines.append("")
        lines.append("Carefully review the attachments, apply the answer key when grading, and respond in the JSON format described in the system prompt.")
        prompt = "\n".join(lines)

    user_content: List[Dict[str, Any]] = [{"type": "input_text", "text": prompt}]
    attached_file_ids: List[str] = []
    for meta in uploaded_meta:
        file_id = meta.get("id")
        if not file_id:
            raise RuntimeError("OpenRouter did not return file identifiers for the uploaded files.")
        attached_file_ids.append(file_id)
        user_content.append({"type": "input_file", "file_id": file_id})

    response_payload = _call_openrouter(
        user_content,
        model=data.get("model") or OPENROUTER_MODEL,
        system_prompt=data.get("system_prompt") or data.get("systemPrompt") or GRADING_PROMPT,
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

    if exam_title and not graded.get("exam_title"):
        graded["exam_title"] = exam_title
    if student_name and not graded.get("student_name"):
        graded["student_name"] = student_name

    extra_insert_fields: Dict[str, Any] = {}
    if exam_id:
        extra_insert_fields["exam_id"] = exam_id
    if subject:
        extra_insert_fields.setdefault("subject", subject)
    if semester:
        extra_insert_fields.setdefault("semester", semester)

    inserted_rows = None
    if extra_insert_fields:
        inserted_rows = _insert_graded_result(graded, extra_insert_fields)
    else:
        inserted_rows = _insert_graded_result(graded)

    if exam_id:
        _update_exam_status(exam_id, "processed")

    upload_summary: List[Dict[str, Any]] = []
    for payload_item, meta in zip(all_payloads, uploaded_meta):
        upload_summary.append({
            "file_id": meta.get("id"),
            "name": payload_item.get("name"),
            "path": payload_item.get("path"),
            "bucket": payload_item.get("bucket", bucket),
        })

    return jsonify({
        "success": True,
        "graded_result": graded,
        "exam_id": exam_id,
        "uploaded_files": upload_summary,
        "openrouter_response": response_payload,
        "prompt": prompt,
        "inserted_rows": inserted_rows,
    })


@app.route("/grade_exam", methods=["POST"])
def grade_exam():
    try:
        content_type = request.content_type or ""
        if content_type.startswith("multipart/form-data"):
            return _grade_exam_with_files()

        data = request.get_json(force=True, silent=True)
        if isinstance(data, dict):
            supabase_keys = {
                "exam_id",
                "examId",
                "question_paper_paths",
                "question_paths",
                "answer_key_paths",
                "answer_paths",
                "student_sheet_paths",
                "student_answers_paths",
                "supabase_bucket",
                "bucket",
            }
            if any(key in data for key in supabase_keys):
                return _grade_exam_from_supabase(data)
            return _grade_exam_with_json(data)

        raise ValueError("Invalid JSON payload.")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except requests.RequestException as exc:
        return jsonify({"error": f"OpenRouter request failed: {exc}"}), 502
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 502
    except Exception as exc:  # pragma: no cover - safety net
        return jsonify({"error": str(exc), "success": False}), 500


if __name__ == "__main__":
    app.run(debug=True)
