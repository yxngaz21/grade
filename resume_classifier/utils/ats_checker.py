import re
from typing import Dict, List, Tuple
from config import ATS_KEYWORDS


class ATSCompatibilityChecker:
    def __init__(self):
        self.ats_keywords = ATS_KEYWORDS
        self.min_keyword_threshold = 5
        self.min_length = 200
        
    def check_formatting(self, text: str) -> Dict[str, any]:
        issues = []
        score = 100
        
        if len(text) < self.min_length:
            issues.append("Resume is too short (less than 200 characters)")
            score -= 20
        
        if re.search(r'[^\x00-\x7F]+', text):
            issues.append("Contains non-ASCII characters that may not be ATS-friendly")
            score -= 10
        
        if text.count('\t') > 5:
            issues.append("Uses excessive tabs - use spaces instead")
            score -= 5
        
        if len(re.findall(r'\n\n+', text)) > 20:
            issues.append("Excessive blank lines detected")
            score -= 5
        
        return {
            "formatting_score": max(0, score),
            "formatting_issues": issues
        }
    
    def check_keywords(self, text: str) -> Dict[str, any]:
        text_lower = text.lower()
        
        keyword_matches = {
            "technical_skills": [],
            "soft_skills": [],
            "education": [],
            "experience": []
        }
        
        for category, keywords in self.ats_keywords.items():
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    keyword_matches[category].append(keyword)
        
        total_keywords = sum(len(matches) for matches in keyword_matches.values())
        
        keyword_score = min(100, (total_keywords / self.min_keyword_threshold) * 20)
        
        recommendations = []
        if len(keyword_matches["technical_skills"]) < 3:
            recommendations.append("Add more technical skills relevant to your target role")
        if len(keyword_matches["soft_skills"]) < 2:
            recommendations.append("Include soft skills like 'leadership', 'communication', 'teamwork'")
        if len(keyword_matches["education"]) == 0:
            recommendations.append("Clearly mention your educational background")
        if len(keyword_matches["experience"]) < 2:
            recommendations.append("Use action words like 'developed', 'managed', 'led' to describe your experience")
        
        return {
            "keyword_score": keyword_score,
            "keyword_matches": keyword_matches,
            "total_keywords": total_keywords,
            "recommendations": recommendations
        }
    
    def check_structure(self, text: str) -> Dict[str, any]:
        score = 100
        issues = []
        
        sections = {
            "contact": r'(email|phone|mobile|linkedin|github)',
            "education": r'(education|degree|university|bachelor|master|phd)',
            "experience": r'(experience|work|employment|position|role)',
            "skills": r'(skills|competencies|expertise|proficient)',
        }
        
        missing_sections = []
        for section_name, pattern in sections.items():
            if not re.search(pattern, text.lower()):
                missing_sections.append(section_name)
                score -= 15
        
        if missing_sections:
            issues.append(f"Missing important sections: {', '.join(missing_sections)}")
        
        if not re.search(r'\b\d{4}\b', text):
            issues.append("No dates/years found - include timeline for education and experience")
            score -= 10
        
        return {
            "structure_score": max(0, score),
            "structure_issues": issues,
            "missing_sections": missing_sections
        }
    
    def check_readability(self, text: str) -> Dict[str, any]:
        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        
        avg_word_length = sum(len(word) for word in words) / len(words) if words else 0
        avg_sentence_length = len(words) / len(sentences) if sentences else 0
        
        score = 100
        issues = []
        
        if avg_word_length > 6:
            issues.append("Consider using simpler words for better ATS parsing")
            score -= 10
        
        if avg_sentence_length > 25:
            issues.append("Long sentences detected - use shorter, clearer sentences")
            score -= 10
        
        bullet_count = text.count('•') + text.count('-')
        if bullet_count < 5:
            issues.append("Use bullet points to improve readability")
            score -= 10
        
        return {
            "readability_score": max(0, score),
            "readability_issues": issues,
            "avg_word_length": round(avg_word_length, 2),
            "avg_sentence_length": round(avg_sentence_length, 2)
        }
    
    def perform_full_check(self, text: str) -> Dict[str, any]:
        formatting_results = self.check_formatting(text)
        keyword_results = self.check_keywords(text)
        structure_results = self.check_structure(text)
        readability_results = self.check_readability(text)
        
        overall_score = (
            formatting_results["formatting_score"] * 0.25 +
            keyword_results["keyword_score"] * 0.35 +
            structure_results["structure_score"] * 0.25 +
            readability_results["readability_score"] * 0.15
        )
        
        all_issues = (
            formatting_results["formatting_issues"] +
            structure_results["structure_issues"] +
            readability_results["readability_issues"]
        )
        
        all_recommendations = keyword_results["recommendations"]
        
        ats_friendly = overall_score >= 70
        
        return {
            "overall_score": round(overall_score, 2),
            "ats_friendly": ats_friendly,
            "formatting": formatting_results,
            "keywords": keyword_results,
            "structure": structure_results,
            "readability": readability_results,
            "all_issues": all_issues,
            "all_recommendations": all_recommendations,
            "summary": self._generate_summary(overall_score, ats_friendly)
        }
    
    def _generate_summary(self, score: float, ats_friendly: bool) -> str:
        if score >= 90:
            return "Excellent! Your resume is highly ATS-compatible."
        elif score >= 70:
            return "Good! Your resume is ATS-friendly with minor improvements possible."
        elif score >= 50:
            return "Fair. Your resume needs some improvements for better ATS compatibility."
        else:
            return "Poor. Your resume may not pass ATS screening. Significant improvements needed."


if __name__ == "__main__":
    checker = ATSCompatibilityChecker()
    
    sample_resume = """
    John Doe
    Software Engineer
    Email: john.doe@email.com | Phone: (555) 123-4567
    
    EDUCATION
    Bachelor of Science in Computer Science, XYZ University, 2018
    
    EXPERIENCE
    Software Engineer at ABC Corp (2018-2023)
    - Developed web applications using Python, Django, JavaScript
    - Implemented REST APIs and microservices
    - Led team of 5 developers on major project
    
    SKILLS
    Python, Java, JavaScript, React, SQL, AWS, Docker, Git, Agile
    """
    
    results = checker.perform_full_check(sample_resume)
    print(f"Overall ATS Score: {results['overall_score']}/100")
    print(f"ATS Friendly: {results['ats_friendly']}")
    print(f"Summary: {results['summary']}")
