import streamlit as st
import os
from pypdf import PdfReader
import re
import base64

# --- Page Config ---
st.set_page_config(
    page_title="Project Description", 
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS (Inlined from utils.ui concept) ---
# --- Custom CSS (Unified Design System) ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;700;800&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
        background-color: #02020a; 
        color: #e0e7ff;
    }
    
    .stApp {
        background-color: #02020a;
        background-image: 
            radial-gradient(circle at 10% 20%, rgba(79, 70, 229, 0.08) 0%, transparent 20%),
            radial-gradient(circle at 90% 80%, rgba(236, 72, 153, 0.08) 0%, transparent 20%);
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #050510 !important;
        background-image: linear-gradient(180deg, #050510 0%, #0a0a20 100%) !important;
        border-right: 1px solid rgba(79, 70, 229, 0.1);
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #a8c0ff;
        font-weight: 500;
    }
    
    [data-testid="stSidebarNav"] {
        padding-top: 2rem;
    }
    
    [data-testid="stSidebarNav"] ul {
        padding-top: 1rem;
    }

    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes float {
        0% { transform: translateY(0px); }
        50% { transform: translateY(-20px); }
        100% { transform: translateY(0px); }
    }
    
    .animate-float {
        animation: float 6s ease-in-out infinite;
    }
    
    .animate-fade-in {
        animation: fadeIn 0.8s ease-out forwards;
    }

    /* Hero Section */
    .hero-container {
        background: rgba(255, 255, 255, 0.02); 
        padding: 40px;
        border-radius: 20px;
        text-align: left;
        margin-bottom: 40px;
        border: 1px solid rgba(255,255,255,0.05);
        backdrop-filter: blur(5px);
    }
    
    .hero-title {
        font-weight: 800;
        margin: 0;
        background: linear-gradient(90deg, #4f46e5, #ec4899); 
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem;
        margin-bottom: 20px;
        text-shadow: 0 10px 30px rgba(79, 70, 229, 0.3);
    }
    
    .hero-subtitle {
        font-size: 1.2rem;
        color: #e5e7eb;
        margin-top: 15px;
        font-weight: 400;
        line-height: 1.6;
    }
    
    /* Cards */
    .info-card, .metric-card {
        background-color: #111827;
        border-radius: 16px;
        padding: 24px;
        border: 1px solid #374151;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        height: 100%;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .info-card:hover, .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.3);
        border-color: #6366f1;
    }
    
    .card-header {
        display: flex;
        align-items: center;
        gap: 15px;
        margin-bottom: 20px;
        padding-bottom: 15px;
        border-bottom: 1px solid #374151;
    }
    
    .card-icon {
        font-size: 1.8rem;
    }
    
    .card-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f3f4f6;
        margin: 0;
    }
    
    .card-content {
        color: #d1d5db;
        font-size: 1rem;
        line-height: 1.6;
    }
    
    .member-item {
        display: flex;
        justify-content: space-between;
        margin-bottom: 10px;
        padding: 10px;
        background: rgba(55, 65, 81, 0.3);
        border-radius: 8px;
    }
    .member-name { color: #f3f4f6; font-weight: 600; }
    .member-id { color: #9ca3af; font-size: 0.9rem; }
    
    /* Content Styling */
    h2 { 
        color: #818cf8 !important; 
        font-size: 2.2rem; 
        margin-top: 3rem; 
        border-bottom: 2px solid rgba(129, 140, 248, 0.4);
        padding-bottom: 10px;
        margin-bottom: 20px;
        letter-spacing: 0.5px;
    }
    h3 { 
        color: #fca5a5 !important; 
        font-size: 1.4rem; 
        margin-top: 2rem; 
        margin-bottom: 10px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    strong { 
        color: #ffff; 
        font-weight: 700; 
        background: linear-gradient(90deg, rgba(79, 70, 229, 0.2), transparent);
        padding: 2px 6px;
        border-radius: 4px;
        border-left: 3px solid #6366f1;
    }
    </style>
""", unsafe_allow_html=True)

# --- Logic ---

def clean_text(text):
    lines = text.split('\n')
    cleaned_lines = []
    
    skip_patterns = [
        r"Page \d+ of \d+",
        r"Egyptian Russian University",
        r"Faculty of Management",
        r"Project Title", 
        r"Medical Condition Prediction",
        r"Created by",
        r"Name ID",
        r"Supervised by"
    ]
    
    for line in lines:
        line = line.strip()
        if not line: continue
        
        # --- PRE-LOOP CLEANING ---
        should_skip = False
        for pattern in skip_patterns:
            if re.search(pattern, line, re.IGNORECASE):
                should_skip = True
                break
        
        # 1. Aggressive T-fix: "t <garbage>" -> "to"
        line = re.sub(r"\bt\s+[^\w\s]+\s+", "to ", line)
        
        # 2. Convert weird bullets to standard checks
        is_bullet = False
        if line.startswith("o ") or line.startswith("•") or line.startswith("- ") or line.startswith("♦") or line.startswith(""):
             is_bullet = True
             # Remove the marker
             line = re.sub(r"^[o•\-♦]+\s*", "", line)
        
        # 3. Strip non-ascii garbage (whitelist)
        # Keep alphanumeric, punctuation, spaces
        line = re.sub(r'[^\x00-\x7F]+', '', line)
        line = re.sub(r'\s+', ' ', line).strip()

        if not should_skip and line:
            formatted_line = line
            
            # --- Headers ---
            # Main sections (1. X, 2. X) -> H2
            if re.match(r"^\d+\.\s*[A-Za-z]", line):
                formatted_line = f"\n\n---\n## {line}"
                is_bullet = False 
            
            # Sub sections (2.1 X, 3.2 X) -> H3
            elif re.match(r"^\d+\.\d+\s*[A-Za-z]", line):
                formatted_line = f"\n### {line}"
                is_bullet = False
            
            # --- Markdown Table Detection (Model Evaluation) ---
            elif "Model Accuracy Recall" in line:
                formatted_line = "\n| Model | Accuracy | Recall |\n| :--- | :---: | :---: |"
                is_bullet = False
                
            elif re.search(r"^(.*?)\s+(0\.\d+)\s+(0\.\d+)$", line):
                # Detects "Model Name 0.89 0.90"
                m = re.search(r"^(.*?)\s+(0\.\d+)\s+(0\.\d+)$", line)
                model_name = m.group(1).strip()
                # Clean up if it caught the header by mistake (unlikely with float regex)
                if "Model" not in model_name:
                    formatted_line = f"| **{model_name}** | {m.group(2)} | {m.group(3)} |"
                    is_bullet = False

            # --- Detect Unnumbered Headers ---
            # Expanded keywords based on user feedback (Evaluation, Prioritized, Reason, etc)
            elif len(line) < 50 and line[0].isupper() and ":" not in line and not line.endswith("."):
                 keywords = [
                     "Encoding", "Features", "Missing", "Outlier", "Scaling", "Models", 
                     "Evaluation", "Prioritized", "Reason", "Best Model"
                 ]
                 if any(w in line for w in keywords):
                     formatted_line = f"\n### {line}"
                     is_bullet = False
                 else:
                     # Bold short important looking lines that aren't quite headers
                     if len(line) < 30:
                         formatted_line = f"**{line}**"
            
            # --- Key: Value Formatting ---
            elif ":" in line and len(line) > 4:
                parts = line.split(":", 1)
                key = parts[0].strip()
                val = parts[1].strip()
                if len(key) < 45:
                    formatted_line = f"**{key}**: {val}"
                else:
                    formatted_line = f"**{line}**"
                    
            # Re-apply bullet if needed
            if is_bullet:
                formatted_line = f"- {formatted_line}"
                
            cleaned_lines.append(formatted_line)
    
    # --- Smart Join for Tables ---
    # Markdown tables break if there are empty lines between rows.
    # We must join table rows with \n and everything else with \n\n
    
    final_text = ""
    for i, line in enumerate(cleaned_lines):
        if i == 0:
            final_text = line
            continue
            
        prev = cleaned_lines[i-1].strip()
        curr = line.strip()
        
        # If both current and previous lines look like table parts, use single newline
        if (prev.startswith("|") or prev.endswith("|")) and (curr.startswith("|")):
            final_text += "\n" + line
        else:
            final_text += "\n\n" + line
            
    return final_text

# Metadata (Hardcoded for Medical Project)
meta = {
    "title": "Medical Condition Prediction Using Machine Learning",
    "dataset": "Healthcare Risk Factors",
    "academic_year": "2024/2025",
    "course": "Machine Learning",
    "code": "ARI413",
    "team": [
        {"name": "Eriny Daood", "id": "224144"},
        {"name": "Mariam Tamer", "id": "224284"},
        {"name": "Mohamed Ahmed", "id": "224140"},
        {"name": "Ezzeldin Shady", "id": "224152"},
        {"name": "Menna Amr", "id": "224254"}
    ],
    "supervisors": ["Dr. Shady Abelmoniem", "TA. Abdelrahman Mahmoud"]
}

# --- PAGE LAYOUT ---

# Hero


# --- HERO SECTION ---
# Two-column layout for Hero
hero_col1, hero_col2 = st.columns([3, 2], gap="medium")

with hero_col1:
    st.markdown(f"""
        <div class="animate-fade-in hero-container" style="margin-bottom: 20px;">
            <h1 class="hero-title" style="margin-bottom: 10px;">{meta['title']}</h1>
            <p class="hero-subtitle" style="margin-top: 10px;">
                Egyptian Russian University <br> 
                <span style="color: #a8c0ff; font-size: 1rem;">Faculty of Management, Economics and Business Technology</span>
            </p>
        </div>
    """, unsafe_allow_html=True)
    
with hero_col2:
    image_path = "hero_image.jpg"
    if os.path.exists(image_path):
         with open(image_path, "rb") as f:
            img_data = base64.b64encode(f.read()).decode()
         st.markdown(f"""
            <div class="animate-float" style="display: flex; justify-content: center; align-items: center;">
                <img src="data:image/jpeg;base64,{img_data}" style="width: 100%; border-radius: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.5);">
            </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# --- INFO CARDS (Side-by-Side as requested "gamb ba3d") ---
# Reduced top margin to fix "gap kbeera foo2"
col1, col2, col3 = st.columns(3, gap="medium")

with col1:
    st.markdown(f"""
        <div class="animate-fade-in info-card" style="margin-bottom: 0;">
            <div class="card-header" style="margin-bottom: 10px; padding-bottom: 10px;">
                <span class="card-icon">🎓</span>
                <h3 class="card-title" style="margin:0 !important; font-size: 1.3rem !important;">Academic Info</h3>
            </div>
            <div class="card-content" style="font-size: 0.95rem;">
                <div style="margin-bottom:5px;"><strong>Year:</strong> {meta['academic_year']}</div>
                <div style="margin-bottom:5px;"><strong>Course:</strong> {meta['course']}</div>
                <div style="margin-bottom:5px;"><strong>Code:</strong> {meta['code']}</div>
                <div><strong>Dataset:</strong> {meta['dataset']}</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    members_html = ""
    for m in meta['team']:
        members_html += f'<div class="member-item" style="padding: 6px; margin-bottom: 6px;"><span class="member-name" style="font-size:0.9rem;">{m["name"]}</span> <span class="member-id" style="font-size:0.8rem; float:right;">{m["id"]}</span></div>'

    st.markdown(f"""
        <div class="animate-fade-in info-card" style="margin-bottom: 0;">
            <div class="card-header" style="margin-bottom: 10px; padding-bottom: 10px;">
                <span class="card-icon">👥</span>
                <h3 class="card-title" style="margin:0 !important; font-size: 1.3rem !important;">Team Members</h3>
            </div>
            <div class="card-content">
                {members_html}
            </div>
        </div>
    """, unsafe_allow_html=True)

with col3:
    sup_html = ""
    for sup in meta['supervisors']:
         sup_html += f'<div class="member-item" style="padding: 6px; margin-bottom: 6px;"><span class="member-name" style="font-size:0.9rem;">{sup}</span></div>'

    st.markdown(f"""
        <div class="animate-fade-in info-card" style="margin-bottom: 0;">
            <div class="card-header" style="margin-bottom: 10px; padding-bottom: 10px;">
                <span class="card-icon">👨‍🏫</span>
                <h3 class="card-title" style="margin:0 !important; font-size: 1.3rem !important;">Supervision</h3>
            </div>
            <div class="card-content">
                {sup_html}
            </div>
        </div>
    """, unsafe_allow_html=True)

# Main Content
st.markdown('<div class="animate-fade-in">', unsafe_allow_html=True)
st.markdown("## 📄 Project Details")

pdf_file = "Documentation.pdf"
if os.path.exists(pdf_file):
    reader = PdfReader(pdf_file)
    full_text = ""
    # Skip First Page
    for i in range(1, len(reader.pages)):
        page_text = reader.pages[i].extract_text()
        full_text += clean_text(page_text) + "\n\n"
    
    st.markdown(full_text)

# --- TEAM PHOTO ---
if os.path.exists("team_image.jpg"):
    st.markdown("---")
    st.markdown("### 📸 Our Team with TA Abdelrahman")
    with open("team_image.jpg", "rb") as f:
        img_data = base64.b64encode(f.read()).decode()
    
    st.markdown(f"""
        <div class="animate-fade-in" style="display: flex; justify-content: center; margin-top: 40px; margin-bottom: 40px;">
            <div style="
                background: rgba(30, 41, 59, 0.4);
                padding: 15px;
                border-radius: 24px;
                border: 1px solid rgba(99, 102, 241, 0.2);
                backdrop-filter: blur(10px);
                box-shadow: 0 20px 50px rgba(0,0,0,0.3);
                width: 600px;
                max-width: 90%;
                transition: transform 0.3s ease, border-color 0.3s ease;
            " onmouseover="this.style.transform='scale(1.02)'; this.style.borderColor='#818cf8'" onmouseout="this.style.transform='scale(1.0)'; this.style.borderColor='rgba(99, 102, 241, 0.2)'">
                <img src="data:image/jpg;base64,{img_data}" style="
                    width: 100%; 
                    border-radius: 16px; 
                    box-shadow: 0 5px 15px rgba(0,0,0,0.2);
                    display: block;
                ">
                <div style="text-align: center; margin-top: 15px; color: #cbd5e1; font-weight: 500;">
                    Team Members & TA Abdelrahman
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
else:
    st.error("Documentation PDF not found.")

st.markdown('</div>', unsafe_allow_html=True)
