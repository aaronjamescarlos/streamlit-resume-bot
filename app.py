import streamlit as st
import fitz  # PyMuPDF
import docx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import base64
import sqlite3
import re
import requests
from io import BytesIO
from datetime import datetime


def validate_github_token(token):
    if not token:
        return None, "No token provided."
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
    try:
        resp = requests.get("https://api.github.com/user", headers=headers, timeout=10)
        if resp.status_code == 200:
            user = resp.json()
            rl = requests.get("https://api.github.com/rate_limit", headers=headers, timeout=10).json()
            remaining = rl["rate"]["remaining"]
            reset_time = datetime.utcfromtimestamp(rl["rate"]["reset"]).strftime("%Y-%m-%d %H:%M UTC")
            return {"username": user.get("login", "unknown"), "remaining": remaining, "reset_time": reset_time}, None
        elif resp.status_code == 401:
            return None, "Token is invalid or expired. Generate a new one at github.com/settings/tokens."
        elif resp.status_code == 403:
            return None, "Token lacks required permissions or is rate-limited."
        else:
            return None, f"Unexpected GitHub API response: HTTP {resp.status_code}"
    except requests.exceptions.RequestException as e:
        return None, f"Connection error: {e}"


def fetch_github_raw_file(token, raw_url):
    headers = {}
    if token:
        headers["Authorization"] = f"token {token}"
    try:
        resp = requests.get(raw_url, headers=headers, timeout=15)
        if resp.status_code == 200:
            return resp.content, None
        elif resp.status_code == 401:
            return None, "Token expired or invalid — please refresh your GitHub token."
        elif resp.status_code == 404:
            return None, "File not found. Check the URL and your token permissions."
        else:
            return None, f"Failed to fetch file: HTTP {resp.status_code}"
    except requests.exceptions.RequestException as e:
        return None, f"Connection error: {e}"


def fetch_github_folder_files(token, owner, repo, path, extensions):
    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"token {token}"
    api_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path.strip('/')}"
    try:
        resp = requests.get(api_url, headers=headers, timeout=15)
        if resp.status_code == 200:
            items = resp.json()
            matched = [(item["name"], item["download_url"]) for item in items
                       if item["type"] == "file" and any(item["name"].lower().endswith(ext) for ext in extensions)]
            return matched, None
        elif resp.status_code == 401:
            return None, "Token expired or invalid — please refresh your GitHub token."
        elif resp.status_code == 404:
            return None, "Repository path not found. Check owner, repo name, and folder path."
        else:
            return None, f"GitHub API error: HTTP {resp.status_code}"
    except requests.exceptions.RequestException as e:
        return None, f"Connection error: {e}"


def read_pdf(file_bytes):
    text = ""
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text


def read_docx(file_bytes):
    doc = docx.Document(BytesIO(file_bytes))
    return "\n".join([para.text for para in doc.paragraphs])


def extract_text_from_upload(file):
    if file.name.endswith(".pdf"):
        return read_pdf(file.read())
    elif file.name.endswith(".docx"):
        return read_docx(file.read())
    return ""


def extract_text_from_bytes(name, content):
    if name.lower().endswith(".pdf"):
        return read_pdf(content)
    elif name.lower().endswith(".docx"):
        return read_docx(content)
    return ""


def is_allowed_word(word):
    return word.isalpha() or word.lower() in {"year", "years", "yr", "yrs"}


st.sidebar.header("GitHub Integration (Optional)")
st.sidebar.caption("Connect a GitHub Personal Access Token (PAT) to load job descriptions and resumes directly from a repository.")

gh_token = st.sidebar.text_input("GitHub Token", type="password",
    help="Create one at github.com/settings/tokens. Fine-grained PATs expire; classic PATs can be set to never expire.")

if "gh_token_status" not in st.session_state:
    st.session_state.gh_token_status = None

if st.sidebar.button("Validate Token"):
    if gh_token:
        with st.sidebar:
            with st.spinner("Validating…"):
                info, err = validate_github_token(gh_token)
        st.session_state.gh_token_status = ("ok", info) if info else ("error", err)
    else:
        st.session_state.gh_token_status = ("error", "Enter a token first.")

status = st.session_state.gh_token_status
if status:
    if status[0] == "ok":
        info = status[1]
        st.sidebar.success(f"Authenticated as **{info['username']}**  \nAPI calls remaining: **{info['remaining']}**  \nResets at: {info['reset_time']}")
        if info["remaining"] == 0:
            st.sidebar.warning(f"You have **0 API calls remaining**. Resets at {info['reset_time']}. No action needed — GitHub rate limits reset hourly.")
    else:
        st.sidebar.error(status[1])
        st.sidebar.info("**How to refresh your token:**\n1. Go to github.com/settings/tokens\n2. Click **Regenerate** on your existing token, or create a new one\n3. Copy the new token and paste it above\n\nTip: Use a **classic PAT** with no expiry so you never have to refresh it.")

st.sidebar.divider()
st.sidebar.subheader("Load from GitHub Repository")
gh_owner = st.sidebar.text_input("Owner / Organisation", placeholder="e.g. my-org")
gh_repo = st.sidebar.text_input("Repository", placeholder="e.g. resumes")
gh_jd_raw_url = st.sidebar.text_input("Job Description raw URL", placeholder="https://raw.githubusercontent.com/…/job.txt")
gh_resume_folder = st.sidebar.text_input("Resumes folder path", placeholder="e.g. resumes/2024")
load_from_github = st.sidebar.button("Load from GitHub", disabled=not gh_token)

st.title("Applicant Screening Bot")
st.write("Upload a job description and resumes to see relevance scores and matched keywords.")

job_text = None
resumes = []
resume_names = []

if load_from_github:
    if gh_jd_raw_url:
        content, err = fetch_github_raw_file(gh_token, gh_jd_raw_url)
        if err:
            st.error(f"Job description: {err}")
        else:
            job_text = content.decode("utf-8", errors="ignore")
            st.success("Job description loaded from GitHub.")
    else:
        st.info("No job description URL provided — use the file uploader below.")

    if gh_owner and gh_repo and gh_resume_folder:
        files, err = fetch_github_folder_files(gh_token, gh_owner, gh_repo, gh_resume_folder, [".pdf", ".docx"])
        if err:
            st.error(f"Resumes: {err}")
        elif not files:
            st.warning("No PDF or DOCX files found in that folder.")
        else:
            for name, url in files:
                file_bytes, err = fetch_github_raw_file(gh_token, url)
                if err:
                    st.warning(f"Could not download {name}: {err}")
                else:
                    text = extract_text_from_bytes(name, file_bytes)
                    if text.strip():
                        resumes.append(text)
                        resume_names.append(name)
            if resumes:
                st.success(f"Loaded {len(resumes)} resume(s) from GitHub.")

st.subheader("Or upload files directly")
job_file = st.file_uploader("Upload Job Description (.txt)", type=["txt"])
resume_files = st.file_uploader("Upload Multiple Resumes (.pdf, .docx)", type=["pdf", "docx"], accept_multiple_files=True)

if job_file and not job_text:
    job_text = job_file.read().decode("utf-8", errors="ignore")

if resume_files:
    for file in resume_files:
        resumes.append(extract_text_from_upload(file))
        resume_names.append(file.name)

if job_text and resumes:
    documents = [job_text] + resumes
    vectorizer = TfidfVectorizer(stop_words="english",
        token_pattern=r"\b(?:[a-zA-Z]{2,}|[1-9][0-9]*\s*(?:years?|yrs?|yr))\b", lowercase=True)
    tfidf_matrix = vectorizer.fit_transform(documents)
    scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]
    job_tokens = set(vectorizer.get_feature_names_out())
    resume_tokens_list = [set(vectorizer.get_feature_names_out()[tfidf_matrix[i].nonzero()[1]]) for i in range(1, len(documents))]

    rows = []
    for name, score, tokens in zip(resume_names, scores, resume_tokens_list):
        matched = sorted([word for word in job_tokens.intersection(tokens) if is_allowed_word(word)])
        rows.append({"Resume": name, "Match Score": round(score * 100, 2), "Matched Words": ", ".join(matched)})

    df_results = pd.DataFrame(rows).sort_values(by="Match Score", ascending=False).reset_index(drop=True)

    st.subheader("Filter Options")
    min_score = st.slider("Minimum Match %", 0, 100, 50)
    top_percent = st.slider("Top % of Candidates to Show", 1, 100, 100)
    search_term = st.text_input("Search by Resume Name")

    filtered = df_results[df_results["Match Score"] >= min_score]
    if top_percent < 100:
        filtered = filtered.head(int(len(filtered) * top_percent / 100))
    if search_term:
        filtered = filtered[filtered["Resume"].str.contains(search_term, case=False)]

    st.subheader("Resume Match Rankings")
    st.dataframe(filtered)

    csv_data = filtered.to_csv(index=False)
    b64 = base64.b64encode(csv_data.encode()).decode()
    st.markdown(f'<a href="data:file/csv;base64,{b64}" download="filtered_resume_scores.csv">Download Filtered Results</a>', unsafe_allow_html=True)

    conn = sqlite3.connect("screening_results.db")
    cursor = conn.cursor()
    cursor.execute("""CREATE TABLE IF NOT EXISTS results (
        id INTEGER PRIMARY KEY AUTOINCREMENT, resume_name TEXT, score REAL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    for _, row in df_results.iterrows():
        cursor.execute("INSERT INTO results (resume_name, score) VALUES (?, ?)", (row["Resume"], row["Match Score"]))
    conn.commit()
    conn.close()
elif job_text and not resumes:
    st.info("Job description loaded. Now upload or load resumes to run analysis.")
elif not job_text:
    st.info("Upload a job description or load one from GitHub to get started.")
