import streamlit as st
import joblib
import re

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Job Fraud Detection",
    page_icon="🔍",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    pipeline = joblib.load(
        "models/job_fraud_detection_pipeline.pkl"
    )
    return pipeline

pipeline = load_model()

model = pipeline["model"]
vectorizer = pipeline["vectorizer"]

# ==========================================
# TEXT CLEANING FUNCTION
# ==========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", "", text)

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text

# ==========================================
# APPLICATION TITLE
# ==========================================

st.title("🔍 AI-Based Job Fraud Detection System")

st.write(
    "An intelligent Machine Learning application "
    "that identifies potentially fraudulent job postings."
)

st.divider()

# ==========================================
# JOB DETAILS FORM
# ==========================================

st.subheader("📝 Enter Job Posting Details")

col1, col2 = st.columns(2)

with col1:

    title = st.text_input(
        "Job Title",
        placeholder="Example: Data Analyst"
    )

    location = st.text_input(
        "Job Location",
        placeholder="Example: Pune, India"
    )

    department = st.text_input(
        "Department",
        placeholder="Example: Data Analytics"
    )

    company_profile = st.text_area(
        "Company Profile",
        placeholder="Enter company information..."
    )

    employment_type = st.selectbox(
        "Employment Type",
        [
            "Unknown",
            "Full-time",
            "Part-time",
            "Contract",
            "Temporary",
            "Other"
        ]
    )

    required_experience = st.selectbox(
        "Required Experience",
        [
            "Unknown",
            "Internship",
            "Entry level",
            "Associate",
            "Mid-Senior level",
            "Director",
            "Executive"
        ]
    )

with col2:

    description = st.text_area(
        "Job Description",
        placeholder="Enter complete job description..."
    )

    requirements = st.text_area(
        "Job Requirements",
        placeholder="Enter required skills and qualifications..."
    )

    benefits = st.text_area(
        "Benefits",
        placeholder="Enter employee benefits..."
    )

    required_education = st.text_input(
        "Required Education",
        placeholder="Example: Bachelor's Degree"
    )

    industry = st.text_input(
        "Industry",
        placeholder="Example: Information Technology"
    )

    function = st.text_input(
        "Job Function",
        placeholder="Example: Information Technology"
    )

st.divider()

# ==========================================
# PREDICTION BUTTON
# ==========================================

if st.button(
    "🔍 Predict Job Status",
    use_container_width=True
):

    if not title.strip() or not description.strip():

        st.warning(
            "Please enter at least the Job Title "
            "and Job Description."
        )

    else:

        # Combine fields in the same order
        # used during model training.

        job_text = " ".join([
            title,
            location,
            department,
            company_profile,
            description,
            requirements,
            benefits,
            employment_type,
            required_experience,
            required_education,
            industry,
            function
        ])

        # Clean text

        cleaned_text = clean_text(job_text)

        # TF-IDF transformation

        transformed_text = vectorizer.transform(
            [cleaned_text]
        )

        # Prediction

        prediction = model.predict(
            transformed_text
        )[0]

        probability = model.predict_proba(
            transformed_text
        )[0][1]

        fraud_probability = probability * 100
        genuine_probability = (1 - probability) * 100

        st.divider()

        st.subheader("📊 Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Fraud Probability",
                f"{fraud_probability:.2f}%"
            )

        with col2:

            st.metric(
                "Genuine Probability",
                f"{genuine_probability:.2f}%"
            )

        if prediction == 1:

            st.error(
                "⚠️ Potentially Fraudulent Job Posting!"
            )

            st.write(
                "The model classified this job posting "
                "as potentially fraudulent."
            )

        else:

            st.success(
                "✅ Job Posting Predicted as Genuine!"
            )

            st.write(
                "The model classified this job posting "
                "as genuine."
            )

        st.caption(
            "This is an ML prediction, not proof of fraud. "
            "Always verify the employer, company website, "
            "and job offer independently."
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style='text-align:center;'>
        <p>AI-Based Job Fraud Detection System</p>
        <p>Developed using Python, Machine Learning, TF-IDF and Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)