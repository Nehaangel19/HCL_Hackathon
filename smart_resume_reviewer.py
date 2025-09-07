"""
Smart Resume Reviewer - Enhanced Streamlit Application with Google Gemini API

Dependencies:
pip install streamlit pymupdf google-generativeai python-dotenv streamlit-option-menu

Usage:
1. Set GEMINI_API_KEY in environment or .env file
2. Run: pip install -r requirements.txt 
3. Run: streamlit run smart_resume_reviewer.py
"""

import os
import re
import json
import tempfile
import time
from typing import List, Dict, Tuple
from datetime import datetime
from io import BytesIO

import streamlit as st

# PDF processing
try:
    import fitz  # PyMuPDF
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# Google Gemini integration
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from streamlit_option_menu import option_menu
    OPTION_MENU_AVAILABLE = True
except ImportError:
    OPTION_MENU_AVAILABLE = False

# ========================= CONFIGURATION =========================

# Common job roles for the dropdown
JOB_ROLES = [
    "Data Scientist",
    "Software Engineer", 
    "Product Manager",
    "DevOps Engineer",
    "Machine Learning Engineer",
    "Frontend Developer",
    "Backend Developer",
    "Full Stack Developer",
    "Business Analyst",
    "UX/UI Designer",
    "Marketing Manager",
    "Sales Manager",
    "Financial Analyst",
    "Project Manager",
    "Cybersecurity Analyst",
    "Cloud Architect",
    "Mobile Developer",
    "Quality Assurance Engineer",
    "Technical Writer",
    "Data Engineer",
    "Research Scientist",
    "Operations Manager",
    "HR Manager",
    "Content Writer",
    "Digital Marketing Specialist",
    "Custom Role"
]

# ========================= HELPER FUNCTIONS =========================

def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract text from PDF using PyMuPDF."""
    if not PDF_AVAILABLE:
        raise RuntimeError("PyMuPDF not installed. Run: pip install pymupdf")
    
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text_parts = []
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text_parts.append(page.get_text())
        
        doc.close()
        return "\n".join(text_parts)
    except Exception as e:
        raise RuntimeError(f"Error extracting PDF text: {str(e)}")

def analyze_resume_structure(text: str) -> Dict[str, any]:
    """Analyze basic resume structure and provide metrics."""
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    words = text.split()
    word_count = len(words)
    
    # Check for common sections
    text_lower = text.lower()
    sections = {
        'contact_info': bool(re.search(r'(email|phone|linkedin|@)', text_lower)),
        'experience': bool(re.search(r'(experience|work|employment|position)', text_lower)),
        'education': bool(re.search(r'(education|degree|university|college|school)', text_lower)),
        'skills': bool(re.search(r'(skills|technologies|tools|proficient)', text_lower)),
    }
    
    # Basic scoring
    structure_score = sum(sections.values()) / len(sections)
    
    # Length scoring
    if 300 <= word_count <= 800:
        length_score = 1.0
    elif word_count < 300:
        length_score = 0.6
    else:
        length_score = 0.8
    
    return {
        'word_count': word_count,
        'line_count': len(lines),
        'sections_present': sections,
        'structure_score': structure_score,
        'length_score': length_score,
    }

def get_gemini_client():
    """Initialize Gemini client with API key."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    genai.configure(api_key=api_key)
    return genai.GenerativeModel('gemini-1.5-flash')

def analyze_with_gemini(resume_text: str, job_description: str, target_role: str, model_name: str = "gemini-1.5-flash") -> Dict:
    """Use Google Gemini to analyze resume and provide detailed feedback."""
    if not GEMINI_AVAILABLE:
        return {"error": "Google Generative AI package not installed. Run: pip install google-generativeai"}
    
    model = get_gemini_client()
    if not model:
        return {"error": "Gemini API key not found. Please set GEMINI_API_KEY environment variable."}
    
    # Create comprehensive prompt
    prompt = f"""
    You are an expert resume reviewer and career coach. Analyze the following resume for a {target_role} position.

    RESUME:
    {resume_text[:8000]}

    JOB DESCRIPTION/REQUIREMENTS:
    {job_description[:4000] if job_description else f"General {target_role} position requirements"}

    Please provide a comprehensive analysis in JSON format with the following structure:
    {{
        "overall_score": <score from 1-100>,
        "strengths": [<list of 3-5 specific strengths>],
        "weaknesses": [<list of 3-5 specific areas for improvement>],
        "missing_skills": [<list of 3-5 skills missing for this role>],
        "keyword_gaps": [<important keywords missing from resume>],
        "structure_feedback": [<feedback about resume structure and formatting>],
        "content_suggestions": [<specific suggestions to improve content>],
        "improved_bullets": [<3-5 improved bullet points examples>],
        "section_scores": {{
            "contact_info": <score 1-10>,
            "summary": <score 1-10>,
            "experience": <score 1-10>,
            "skills": <score 1-10>,
            "education": <score 1-10>,
            "overall_presentation": <score 1-10>
        }},
        "recommendations": [<top 3-5 actionable recommendations>]
    }}

    Focus on:
    1. Alignment with {target_role} requirements
    2. ATS-friendliness and keyword optimization
    3. Quantifiable achievements and impact
    4. Professional presentation and clarity
    5. Missing elements that could strengthen the application

    Be specific, constructive, and actionable in your feedback.
    """

    try:
        # Use the model name for different Gemini versions
        if model_name != "gemini-1.5-flash":
            model = genai.GenerativeModel(model_name)
        
        response = model.generate_content(prompt)
        content = response.text
        
        # Extract JSON from response
        start_idx = content.find('{')
        end_idx = content.rfind('}') + 1
        
        if start_idx != -1 and end_idx != -1:
            json_str = content[start_idx:end_idx]
            try:
                parsed = json.loads(json_str)
                return parsed
            except json.JSONDecodeError as e:
                return {"error": f"Could not parse JSON response: {str(e)}", "raw_response": content}
        else:
            return {"error": "Could not find JSON in response", "raw_response": content}
            
    except Exception as e:
        return {"error": f"Gemini API error: {str(e)}"}

def clean_and_format_resume(raw_resume: str) -> str:
    """Clean markdown formatting and properly format the resume."""
    # Remove markdown formatting
    formatted_resume = raw_resume
    
    # Remove markdown headers and bold formatting
    formatted_resume = re.sub(r'\*\*(.*?)\*\*', r'\1', formatted_resume)
    formatted_resume = re.sub(r'#{1,6}\s*', '', formatted_resume)
    
    # Clean up extra whitespace but preserve structure
    lines = formatted_resume.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        if line:  # Only keep non-empty lines
            cleaned_lines.append(line)
    
    # Join with proper spacing
    result = '\n'.join(cleaned_lines)
    
    # Ensure proper spacing between sections
    result = re.sub(r'\n{3,}', '\n\n', result)
    
    return result



def enhance_resume_with_gemini(resume_text: str, job_description: str, target_role: str, model_name: str = "gemini-1.5-flash") -> str:
    """Use Google Gemini to create an enhanced version of the resume."""
    if not GEMINI_AVAILABLE:
        return "Error: Google Generative AI package not installed."
    
    model = get_gemini_client()
    if not model:
        return "Error: Gemini API key not found."
    
    # Create enhancement prompt with specific formatting instructions
    prompt = f"""
    You are a world-class executive resume writer, recruiter, and career strategist. Your task is to take the resume below and transform it into the strongest, most compelling version possible for a {target_role} role.

ORIGINAL RESUME:
{resume_text[:8000]}

JOB DESCRIPTION/REQUIREMENTS:
{job_description[:4000] if job_description else f"General {target_role} position requirements"}

INSTRUCTIONS FOR MAXIMUM ENHANCEMENT:

FORMATTING (MANDATORY)

Output must be plain text only (no markdown, no special symbols like **, ##, or *).

Use standard resume formatting with clean spacing and indentation.

Use bullet points with dashes (-) or dots (•).

Break into clear sections: Contact Info, Professional Summary, Core Competencies, Work Experience, Education, Certifications/Projects (if applicable).

Ensure it looks professional and recruiter-ready.

PROFESSIONAL SUMMARY (TOP PRIORITY)

Craft a 3–5 line summary that instantly communicates value.

Mention years of experience, industries, and top skills.

Emphasize measurable impact, leadership, and expertise.

Insert role-specific keywords for ATS optimization.

CORE COMPETENCIES / KEY SKILLS

Create a separate section listing 10–15 key skills, grouped by category (Technical, Analytical, Leadership, Tools).

Pull keywords directly from {target_role} requirements.

Ensure ATS will detect all relevant role-specific terminology.

WORK EXPERIENCE (REWRITE AGGRESSIVELY)

Reorder bullet points to show strongest achievements first.

Use Action + Metric + Impact structure for each bullet.

Replace weak verbs with strong ones (Led, Spearheaded, Engineered, Optimized, Delivered).

Quantify achievements with numbers, percentages, dollar values, timelines, or scope wherever possible.

Highlight leadership, problem-solving, collaboration, and innovation.

Remove duties/responsibilities phrased passively; focus on outcomes and results.

If older roles are less relevant, condense them into 2–3 strong bullets.

EDUCATION

Keep factual but format consistently.

Include honors, distinctions, or relevant coursework if impactful.

CERTIFICATIONS / PROJECTS / ACHIEVEMENTS

If present, list certifications with full names and acronyms (e.g., “AWS Certified Solutions Architect – Associate”).

Add significant projects, noting scope and results (e.g., “Built machine learning model that reduced forecasting error by 30%”).

Include awards, scholarships, or recognitions if available.

OPTIMIZATION RULES

Resume must be ATS-optimized and keyword-rich without keyword stuffing.

Keep it concise, high-impact, and results-driven.

Eliminate filler phrases (responsible for, duties included, etc.).

Highlight career progression clearly.

Ensure it positions the candidate as an achiever, not just a doer.

STRUCTURAL ENHANCEMENTS

Reorder entire sections if it improves readability (e.g., move Skills above Experience for technical roles).

Shorten or expand sections as needed for balance.

Ensure consistent formatting across all entries (dates, locations, job titles).

FINAL OUTPUT REQUIREMENTS

Return ONLY the fully rewritten, enhanced resume text in plain text.

No explanations, no notes, no commentary.

The final output should look like a polished, recruiter-ready resume that could win interviews for {target_role} at top companies.
    """

    try:
        if model_name != "gemini-1.5-flash":
            model = genai.GenerativeModel(model_name)
        
        response = model.generate_content(prompt)
        raw_enhanced = response.text
        
        # Clean and format the response
        cleaned_resume = clean_and_format_resume(raw_enhanced)
        
        # Check if the AI actually enhanced the resume or just copied it
        original_words = set(resume_text.lower().split())
        enhanced_words = set(cleaned_resume.lower().split())
        
        # Calculate similarity - if too similar, the AI didn't enhance properly
        common_words = original_words.intersection(enhanced_words)
        similarity_ratio = len(common_words) / max(len(original_words), len(enhanced_words))
        
        # If AI didn't enhance properly (too similar to original), use fallback
        if similarity_ratio > 0.85:  # More than 85% similar means it just copied
            st.warning(" AI response was too similar to original. Applying manual enhancements...")
            cleaned_resume = create_fallback_enhancements(resume_text, target_role)
        
        # Additional cleanup to ensure no markdown remains
        cleaned_resume = re.sub(r'\*+', '', cleaned_resume)
        cleaned_resume = re.sub(r'#+\s*', '', cleaned_resume)
        cleaned_resume = re.sub(r'`+', '', cleaned_resume)
        
        # Ensure proper line spacing
        lines = cleaned_resume.split('\n')
        formatted_lines = []
        
        prev_line_empty = False
        for line in lines:
            line = line.strip()
            if line:
                # Add extra spacing before section headers (all caps or title case lines that are short)
                if (line.isupper() or (len(line.split()) <= 4 and line.istitle())) and formatted_lines and not prev_line_empty:
                    formatted_lines.append('')  # Add blank line before section headers
                formatted_lines.append(line)
                prev_line_empty = False
            else:
                if not prev_line_empty:  # Avoid multiple consecutive empty lines
                    formatted_lines.append('')
                    prev_line_empty = True
        
        return '\n'.join(formatted_lines)
            
    except Exception as e:
        # If AI fails completely, use fallback enhancements
        st.warning(f"AI enhancement failed: {str(e)}. Applying manual enhancements...")
        return create_fallback_enhancements(resume_text, target_role)

# ========================= STREAMLIT UI =========================
def apply_custom_css():
    st.markdown("""
    <style>
    /* Global background */
    .stApp {
        background: linear-gradient(135deg, #415A77 50%, #1b263b 100%);
        color: #ffffff;
        font-family: "Manrope", Roboto, sans-serif;
        font-size: 19px;
    }

    /* Fix for text color in all Streamlit components */
    .stTextInput label, .stTextArea label, .stSelectbox label, 
    .stFileUploader label, .stRadio label, .stCheckbox label,
    .stMetric label, .stTabs label, .stButton button,
    .stDownloadButton button, .stNumberInput label {
        color: #ffffff !important;
        font-weight: 600;
    }

    /* Input fields */
    .stTextInput input, .stTextArea textarea, .stSelectbox select {
        background-color: #8294a7 !important;
        color: #000000 !important;
        border-radius: 10px !important;
        border: 1px solid rgba(0,0,0,0.2) !important;
        font-size: 1rem !important;
        padding: 0.6rem 1rem !important;
    }

    /* Placeholder text color */
    input::placeholder, textarea::placeholder {
        color: black !important;
        opacity: 0.8 !important;
    }

    /* Selected text in dropdown */
    .stSelectbox div[data-baseweb="select"] > div {
        color: #000000 !important;
        background-color: #8294a7 !important;
    }

    /* File uploader */
    section[data-testid="stFileUploader"] {
        border: 2px dashed rgba(0,0,0,0.4) !important;
        background-color: #a0b4c8 !important;
        border-radius: 14px;
        padding: 2rem;
        color: #000000 !important;
    }

    section[data-testid="stFileUploader"]:hover {
        border-color: #a855f7 !important;
    }

    section[data-testid="stFileUploader"] p {
        color: #000000 !important;
        font-weight: 600;
    }

    section[data-testid="stFileUploader"] button {
        background: #3b82f6 !important;
        color: white !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        border: none !important;
    }

    /* Buttons */
    .stButton button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
        font-size: 1rem;
        background: linear-gradient(90deg, #415A77, #1b263b);
        color: white;
        padding: 0.9rem;
        border: none;
        transition: all 0.2s ease;
    }

    .stButton button:hover {
        opacity: 0.95;
        transform: translateY(-2px);
    }

    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #000000 !important;
        font-weight: 700;
    }

    [data-testid="stMetricLabel"] {
        color: #000000 !important;
        font-weight: 600;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
    }

    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.5);
        border-radius: 10px;
        color: #000000;
        padding: 0.6rem 1.2rem;
        font-size: 1rem;
        transition: all 0.3s ease;
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #415A77, #1b263b);
        color: #ffffff;
        font-weight: 600;
    }

    /* Custom classes */
                
.main-header h1 {
    font-family: 'Manrope', Roboto, sans-serif;
    font-weight: 700;
    font-size: 2.5rem;
    letter-spacing: -0.5px;
}

.main-header p {
    font-family: 'Manrope',Roboto, sans-serif;
    font-weight: 500;
    font-size: 1.7rem;
    letter-spacing: -0.1px;
}



    .main-header {
        background: rgba(255,255,255,0.05);
        backdrop-filter: blur(12px);
        padding: 2rem;
        border-radius: 14px;
        color: white;
        text-align: center;
        margin-bottom: 2.5rem;
        box-shadow: 0 6px 18px rgba(0,0,0,0.35);
        
    }

    .card {
        background: rgba(255,255,255,0.15);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 14px;
        padding: 2rem;
        margin-bottom: 2rem;
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }

    .card h3 {
        font-size: 1.5rem;
        font-weight: 600;
        margin-bottom: 1.2rem;
        color: #ffffff;
        border-left: 4px solid #a855f7;
        padding-left: 10px;
    }

    .upload-box {
        border: 2px dashed rgba(255,255,255,0.4);
        padding: 2.5rem;
        text-align: center;
        border-radius: 14px;
        color: #000000;
        font-size: 1.1rem;
        background-color: #a0b4c8;
        transition: all 0.3s ease;
    }

    .analysis-result {
        background: rgba(255,255,255,0.9);
        border-radius: 14px;
        padding: 1.5rem;
        margin: 1rem 0;
        color: #000000;
    }

    .analysis-result h4 {
        color: #1b263b;
        border-bottom: 2px solid #415A77;
        padding-bottom: 0.5rem;
    }
    </style>
    """, unsafe_allow_html=True)


def display_score(score, label):
    """Display a score with appropriate color coding."""
    if score >= 70:
        color = "#4CAF50"  # Green
    elif score >= 50:
        color = "#254E63"  # Orange  
    else:
        color = "#307785"  # Red
        
    st.markdown(f"""
    <div style="text-align: center; padding: 1rem; background-color: {color}; 
                color: white; border-radius: 10px; margin: 1rem 0;">
        <h3 style="margin: 0;">{label}: {score}/100</h3>
    </div>
    """, unsafe_allow_html=True)
def main():
    st.set_page_config(
        page_title="Smart Resume Reviewer",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    apply_custom_css()
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1> Smart Resume Reviewer</h1>
        <p>Get AI-powered feedback to optimize your resume for any job role</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar for settings
    with st.sidebar:
        st.header(" Settings")
        
        # API Key status
        api_key_status = " Connected" if os.getenv("GEMINI_API_KEY") else " Not Set"
        st.markdown(f"**Google Gemini API:** {api_key_status}")
        
        if not os.getenv("GEMINI_API_KEY"):
            st.warning(" Set GEMINI_API_KEY for AI analysis")
            st.info(" Get free API key at: https://aistudio.google.com/app/apikey")
            api_key_input = st.text_input("Enter Gemini API key:", type="password")
            if api_key_input:
                os.environ["GEMINI_API_KEY"] = api_key_input
                st.success("API key set! Refresh to use AI features.")
        
        st.markdown("---")
        
        # Model selection
        model_choice = st.selectbox(
            "AI Model:",
            ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-1.0-pro"],
            help="gemini-1.5-flash is fastest and free"
        )
        
        # Analysis options
        st.markdown("### Analysis Options")
        include_structure = st.checkbox("Structure Analysis", value=True)
        include_ai = st.checkbox("AI Analysis", value=True)
        generate_enhanced = st.checkbox("Generate Enhanced Resume", value=True)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("###  Upload Your Resume")
        
        # Target job role selection
        target_role = st.selectbox(
            " Target Job Role:",
            JOB_ROLES,
            help="Select your target job role for tailored feedback"
        )
        
        if target_role == "Custom Role":
            target_role = st.text_input("Enter custom job role:", placeholder="e.g., AI Research Engineer")
            if not target_role:
                target_role = "Software Engineer"  # Default fallback
        
        # Resume upload options
        upload_method = st.radio(
            " Upload Method:",
            ["Upload PDF/Text file", "Paste resume text"],
            horizontal=True
        )
        
        resume_text = ""
        
        if upload_method == "Upload PDF/Text file":
            uploaded_file = st.file_uploader(
                "Choose file:",
                type=["pdf", "txt"],
                help="Upload your resume in PDF or text format"
            )
            
            if uploaded_file:
                try:
                    if uploaded_file.type == "application/pdf":
                        if not PDF_AVAILABLE:
                            st.error(" PDF processing unavailable. Install PyMuPDF: pip install pymupdf")
                        else:
                            with st.spinner(" Extracting text from PDF..."):
                                pdf_bytes = uploaded_file.read()
                                resume_text = extract_pdf_text(pdf_bytes)
                                st.success(f" PDF processed: {len(resume_text)} characters extracted")
                    else:
                        resume_text = uploaded_file.read().decode("utf-8", errors="ignore")
                        st.success(f" Text file processed: {len(resume_text)} characters")
                        
                except Exception as e:
                    st.error(f" Error processing file: {str(e)}")
        
        else:  # Paste text
            resume_text = st.text_area(
                " Paste your resume text here:",
                height=300,
                placeholder="Copy and paste your resume content here...",
                help="Paste the text content of your resume"
            )
        
        # Job description (optional)
        st.markdown("###  Job Description (Optional)")
        job_description = st.text_area(
            "Paste job description for targeted analysis:",
            height=150,
            placeholder="Paste the job description to get more targeted feedback...",
            help="Adding a job description will provide more specific feedback"
        )
        
        # Analysis button
        can_analyze = bool(resume_text and resume_text.strip())
        analyze_button = st.button(
            " Analyze Resume",
            type="primary",
            disabled=not can_analyze,
            help="Upload resume to enable analysis"
        )
    
    with col2:
        st.markdown("###  Analysis Results")
        
        if not resume_text or not resume_text.strip():
            st.info(" Upload or paste your resume to get started")
            st.markdown("""
            **What you'll get:**
            -  Overall resume score
            -  Structure evaluation
            -  AI-powered detailed feedback
            -  Improvement suggestions
            -  Enhanced resume download
            -  Downloadable recommendations
            """)
        
        elif analyze_button:
            with st.spinner(" Analyzing your resume..."):
                
                # Basic metrics first
                if include_structure:
                    structure_analysis = analyze_resume_structure(resume_text)
                    
                    # Display basic metrics
                    col2a, col2b, col2c = st.columns(3)
                    
                    with col2a:
                        st.metric(" Word Count", structure_analysis['word_count'])
                    
                    with col2b:
                        sections_count = sum(structure_analysis['sections_present'].values())
                        st.metric(" Sections Found", f"{sections_count}/4")
                    
                    with col2c:
                        structure_score = int(structure_analysis['structure_score'] * 100)
                        st.metric(" Structure", f"{structure_score}%")
                
                # AI Analysis
                if include_ai and os.getenv("GEMINI_API_KEY"):
                    st.markdown("####  AI Analysis")
                    
                    with st.spinner(f"Getting detailed analysis using {model_choice}..."):
                        llm_analysis = analyze_with_gemini(resume_text, job_description, target_role, model_choice)
                    
                    if "error" in llm_analysis:
                        st.error(f" AI Analysis failed: {llm_analysis['error']}")
                        if "raw_response" in llm_analysis:
                            with st.expander("View Raw Response"):
                                st.write(llm_analysis["raw_response"])
                    else:
                        # Overall Score
                        overall_score = llm_analysis.get('overall_score', 0)
                        display_score(overall_score, "Overall Score")
                        
                        # Detailed feedback in tabs
                        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
                            " Strengths", 
                            " Areas to Improve", 
                            " Recommendations", 
                            " Improved Examples",
                            " Section Scores",
                            " Enhanced Resume"
                        ])
                        
                        with tab1:
                            strengths = llm_analysis.get('strengths', [])
                            if strengths:
                                for i, strength in enumerate(strengths, 1):
                                    st.success(f"**{i}.** {strength}")
                            else:
                                st.info("No specific strengths identified.")
                        
                        with tab2:
                            weaknesses = llm_analysis.get('weaknesses', [])
                            missing_skills = llm_analysis.get('missing_skills', [])
                            keyword_gaps = llm_analysis.get('keyword_gaps', [])
                            
                            if weaknesses:
                                st.markdown("**Areas for Improvement:**")
                                for i, weakness in enumerate(weaknesses, 1):
                                    st.warning(f"**{i}.** {weakness}")
                            
                            if missing_skills:
                                st.markdown("**Missing Skills:**")
                                for skill in missing_skills:
                                    st.info(f" Consider adding: **{skill}**")
                            
                            if keyword_gaps:
                                st.markdown("**Missing Keywords:**")
                                keywords_html = " ".join([
                                    f'<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; '
                                    f'border-radius: 12px; margin: 2px; display: inline-block; font-size: 0.8em;">'
                                    f'{keyword}</span>'
                                    for keyword in keyword_gaps[:10]
                                ])
                                st.markdown(keywords_html, unsafe_allow_html=True)
                        
                        with tab3:
                            recommendations = llm_analysis.get('recommendations', [])
                            if recommendations:
                                for i, rec in enumerate(recommendations, 1):
                                    st.markdown(f"**{i}.** {rec}")
                                
                                # Download recommendations
                                recommendations_text = "\n".join([f"{i}. {rec}" for i, rec in enumerate(recommendations, 1)])
                                st.download_button(
                                    " Download Recommendations",
                                    recommendations_text,
                                    file_name=f"resume_recommendations_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                                    mime="text/plain",
                                    help="Download the recommendations as a text file"
                                )
                            else:
                                st.info("No specific recommendations available.")
                        
                        with tab4:
                            improved_bullets = llm_analysis.get('improved_bullets', [])
                            if improved_bullets:
                                st.markdown("**Sample Improved Bullet Points:**")
                                for i, bullet in enumerate(improved_bullets, 1):
                                    st.code(f"• {bullet}", language=None)
                                
                                # Download button
                                improved_text = "\n".join([f"• {bullet}" for bullet in improved_bullets])
                                st.download_button(
                                    " Download Improved Bullets",
                                    improved_text,
                                    file_name=f"improved_resume_bullets_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                                    mime="text/plain",
                                    help="Download the improved bullet points as a text file"
                                )
                            else:
                                st.info("No improved examples available.")
                        
                        with tab5:
                            section_scores = llm_analysis.get('section_scores', {})
                            if section_scores:
                                for section, score in section_scores.items():
                                    if isinstance(score, (int, float)) and 1 <= score <= 10:
                                        progress = score / 10.0
                                        section_name = section.replace('_', ' ').title()
                                        st.markdown(f"**{section_name}**")
                                        st.progress(progress, text=f"{score}/10")
                                        st.markdown("")  # Add spacing
                            else:
                                st.info("Section scores not available.")
                        
                        with tab6:
                            if generate_enhanced:
                                with st.spinner(" Generating enhanced resume..."):
                                    enhanced_resume = enhance_resume_with_gemini(resume_text, job_description, target_role, model_choice)
                                
                                if enhanced_resume.startswith("Error:"):
                                    st.error(enhanced_resume)
                                else:
                                    st.markdown("**Enhanced Resume Preview:**")
                                    
                                    # Display formatted preview
                                    st.markdown(f'<div class="resume-preview">{enhanced_resume}</div>', unsafe_allow_html=True)
                                    
                                    # Download buttons
                                    col_download1, col_download2 = st.columns(2)
                                    
                                    with col_download1:
                                        st.download_button(
                                            " Download Enhanced Resume",
                                            enhanced_resume,
                                            file_name=f"enhanced_resume_{target_role.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                                            mime="text/plain",
                                            help="Download your AI-enhanced resume",
                                            use_container_width=True
                                        )
                                    
                                    with col_download2:
                                        # Create a simple formatted version for Word/Google Docs
                                        formatted_for_word = enhanced_resume.replace('\n\n', '\n\n')
                                        st.download_button(
                                            " Download for Word/Docs",
                                            formatted_for_word,
                                            file_name=f"enhanced_resume_formatted_{target_role.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                                            mime="text/plain",
                                            help="Optimized formatting for Word/Google Docs",
                                            use_container_width=True
                                        )
                                    
                                    st.success(" Enhanced resume generated successfully!")
                                    
                                    # Show improvement summary
                                    st.markdown("** Key Improvements Made:**")
                                    improvements = [
                                        f" Optimized for {target_role} role requirements",
                                        " Enhanced bullet points with quantifiable results",
                                        " Added relevant keywords for ATS systems",
                                        " Improved action verbs and impact statements",
                                        " Professional formatting and structure",
                                        " Tailored content for target position"
                                    ]
                                    
                                    for improvement in improvements:
                                        st.markdown(f"- {improvement}")
                                    
                                    st.info("""
                                     **Usage Tips:**
                                    - Copy the enhanced text and paste into Word/Google Docs
                                    - Apply your preferred fonts and formatting
                                    - The content is optimized for ATS systems
                                    - Review and personalize any auto-generated improvements
                                    """)
                            else:
                                st.info("Enable 'Generate Enhanced Resume' in the sidebar to see the enhanced version.")
                
                elif include_ai:
                    st.info(" Set up Gemini API key in the sidebar for detailed AI analysis")
                    st.markdown("""
                    **Benefits of Gemini API:**
                    -  Completely free tier
                    -  Fast responses
                    -  High-quality analysis
                    -  No quota limits for demos
                    """)
                
                # Privacy notice
                st.markdown("---")
                st.caption("""
                 **Privacy Notice:** Your resume is processed in memory and not stored. 
                For AI analysis, text is sent to Google Gemini's servers according to their privacy policy.
                """)

if __name__ == "__main__":
    main()