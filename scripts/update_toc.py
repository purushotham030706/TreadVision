from pathlib import Path

script_path = Path("scripts/generate_final_report_docx.py")
content = script_path.read_text(encoding="utf-8")

old_toc_def = '''    toc_items = [
        ("Outer Title Sheet", "i"),
        ("College Certificate", "ii"),
        ("Declaration", "iii"),
        ("Abstract", "iv"),
        ("Acknowledgement", "v"),
        ("Author Profile & Individual Contribution", "vi"),
        ("CHAPTER 1 – INTRODUCTION", "1"),
        ("   1.1 Introduction to the Problem Domain", "1"),
        ("   1.2 Aim and Statement of the Problem", "2"),
        ("   1.3 Objectives of the Project Work", "3"),
        ("   1.4 Applications", "3"),
        ("CHAPTER 2 – TOOLS AND TECHNOLOGY USED", "5"),
        ("   2.1 Core Programming Language: Python 3.14", "5"),
        ("   2.2 Web Application & UI Framework: Streamlit", "5"),
        ("   2.3 Image Processing & Vision Libraries: OpenCV, SciPy, scikit-image", "6"),
        ("   2.4 Machine Learning & Explainability: scikit-learn, SHAP, Joblib", "7"),
        ("   2.5 Relational Database & Persistence: SQLite, SQLAlchemy ORM", "7"),
        ("   2.6 Testing, Verification & Tooling: Pytest, Pillow", "8"),
        ("   2.7 Architectural Breakdown: Established Tools vs. Author Implementation", "8"),
        ("CHAPTER 3 – SYSTEM DESIGN AND IMPLEMENTATION", "10"),
        ("   3.1 Overall System Architecture", "10"),
        ("   3.2 Classical Digital Image Processing Pipeline", "11"),
        ("   3.3 Adaptive Canny Edge Detection Derivations", "13"),
        ("   3.4 31-Dimensional Feature Engineering & Extraction", "14"),
        ("   3.5 Machine Learning Wear Classification Engine", "16"),
        ("   3.6 Forensic Tread Impression Matcher", "17"),
        ("   3.7 Tyre Database & Vehicle Fitment Intelligence", "19"),
        ("   3.8 User Interface & Operational Workflows", "20"),
        ("CHAPTER 4 – SYSTEM TESTING AND RESULTS ANALYSIS", "21"),
        ("   4.1 Comprehensive Unit & Integration Testing", "21"),
        ("   4.2 Leave-One-CAD-Pattern-Out (LOCPO) Cross-Validation", "22"),
        ("   4.3 Controlled Perturbation & Robustness Testing", "23"),
        ("   4.4 SHAP Explainability & Global Feature Importance", "24"),
        ("   4.5 Forensic Matching Evaluation & Candidate Ranking Verification", "26"),
        ("   4.6 Dataset Intelligence & Ground-Truth Limitations", "27"),
        ("CHAPTER 5 – CONCLUSION AND FUTURE WORK", "28"),
        ("   5.1 Summary of Completed Work", "28"),
        ("   5.2 Technical & Operational Limitations", "28"),
        ("   5.3 Future Scope & Enhancements", "29"),
        ("REFERENCES", "30")
    ]'''

new_toc_def = '''    toc_items = [
        ("Outer Title Sheet", "i"),
        ("College Certificate", "ii"),
        ("Declaration", "iii"),
        ("Abstract", "iv"),
        ("Acknowledgement", "v"),
        ("Author Profile & Individual Contribution", "vi"),
        ("CHAPTER 1 – INTRODUCTION", "1"),
        ("   1.1 Introduction to the Problem Domain", "1"),
        ("   1.2 Aim and Statement of the Problem", "1"),
        ("   1.3 Objectives of the Project Work", "2"),
        ("   1.4 Applications", "2"),
        ("CHAPTER 2 – TOOLS AND TECHNOLOGY USED", "4"),
        ("   2.1 Core Programming Language: Python 3.14", "4"),
        ("   2.2 Web Application & UI Framework: Streamlit", "4"),
        ("   2.3 Image Processing & Vision Libraries: OpenCV, SciPy, scikit-image", "4"),
        ("   2.4 Machine Learning & Explainability: scikit-learn, SHAP, Joblib", "4"),
        ("   2.5 Relational Database & Persistence: SQLite, SQLAlchemy ORM", "5"),
        ("   2.6 Testing, Verification & Tooling: Pytest, Pillow", "5"),
        ("   2.7 Architectural Breakdown: Established Tools vs. Author Implementation", "5"),
        ("CHAPTER 3 – SYSTEM DESIGN AND IMPLEMENTATION", "7"),
        ("   3.1 Overall System Architecture", "7"),
        ("   3.2 Classical Digital Image Processing Pipeline", "7"),
        ("   3.3 Adaptive Canny Edge Detection Derivations", "9"),
        ("   3.4 31-Dimensional Feature Engineering & Extraction", "9"),
        ("   3.5 Machine Learning Wear Classification Engine", "10"),
        ("   3.6 Forensic Tread Impression Matcher", "11"),
        ("   3.7 Tyre Database & Vehicle Fitment Intelligence", "12"),
        ("   3.8 User Interface & Operational Workflows", "12"),
        ("CHAPTER 4 – SYSTEM TESTING AND RESULTS ANALYSIS", "13"),
        ("   4.1 Comprehensive Unit & Integration Testing", "13"),
        ("   4.2 Leave-One-CAD-Pattern-Out (LOCPO) Cross-Validation", "13"),
        ("   4.3 Controlled Perturbation & Robustness Testing", "14"),
        ("   4.4 SHAP Explainability & Global Feature Importance", "15"),
        ("   4.5 Forensic Matching Evaluation & Candidate Ranking Verification", "18"),
        ("   4.6 Dataset Intelligence & Ground-Truth Limitations", "19"),
        ("CHAPTER 5 – CONCLUSION AND FUTURE WORK", "20"),
        ("   5.1 Summary of Completed Work", "20"),
        ("   5.2 Technical & Operational Limitations", "20"),
        ("   5.3 Future Scope & Enhancements", "20"),
        ("REFERENCES", "22")
    ]'''

# In case dash character differences exist, let's replace by finding "toc_items = ["
import re
pattern = r"toc_items = \[\s*\(.*?REFERENCES.*?\)\s*\]"
content = re.sub(pattern, new_toc_def.strip(), content, flags=re.DOTALL)

script_path.write_text(content, encoding="utf-8")
print("Updated TOC items with verified exact page numbers.")
