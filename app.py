# app.py — AI-Powered Task Management System
import streamlit as st
import joblib
import pandas as pd
import random

# ----------------------------
# PAGE CONFIGURATION
# ----------------------------
st.set_page_config(page_title="AI-Powered Task Management System", layout="wide")

# ----------------------------
# LOAD MODELS AND ENCODERS
# ----------------------------
@st.cache_resource
def load_resources():
    model = joblib.load("best_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    le_priority = joblib.load("label_encoder.pkl")
    return model, tfidf, le_priority

model, tfidf, le_priority = load_resources()

# ----------------------------
# DUMMY TEAM DATA
# ----------------------------
team_members = ["Alice", "Bob", "Charlie", "David", "Emma", "John", "Sara"]

# ----------------------------
# PAGE HEADER
# ----------------------------
st.title("🤖 AI-Powered Task Management System")
st.markdown("""
Welcome to the **AI-Powered Task Management System** — an intelligent tool that analyzes task descriptions, 
predicts their priority level, and recommends an appropriate assignee based on simulated team workload.
""")

st.markdown("---")

# ----------------------------
# USER INPUTS
# ----------------------------
col1, col2 = st.columns(2)
with col1:
    task_desc = st.text_area("📝 Enter Task Description", height=150, placeholder="E.g., System crashes when exporting reports")
with col2:
    deadline_days = st.number_input("📅 Deadline (in days)", min_value=1, max_value=30, value=5, step=1)

# ----------------------------
# PREDICTION AND ASSIGNMENT
# ----------------------------
if st.button("🚀 Predict & Recommend"):
    if not task_desc.strip():
        st.warning("Please enter a task description!")
    else:
        # Predict task priority
        vec = tfidf.transform([task_desc])
        pred_label = model.predict(vec)[0]
        pred_priority = le_priority.inverse_transform([pred_label])[0]

        # Simulated workload
        workload = {name: random.randint(5, 30) for name in team_members}
        least_busy = min(workload, key=workload.get)

        # Urgency note based on deadline
        if deadline_days <= 2:
            urgency = "⚠️ Urgent Deadline – needs immediate attention!"
        elif deadline_days <= 5:
            urgency = "⏳ Moderate Deadline"
        else:
            urgency = "✅ Manageable Deadline"

        # Display results
        st.subheader("📊 Prediction Results")
        st.success(f"**Predicted Priority:** {pred_priority}")
        st.info(f"**Recommended Assignee:** {least_busy}")
        st.write(urgency)

        # Show simulated workload table
        st.markdown("### 🧩 Current Team Workload (Simulated)")
        workload_df = pd.DataFrame(list(workload.items()), columns=["Team Member", "Assigned Tasks"]).sort_values("Assigned Tasks")
        st.dataframe(workload_df, use_container_width=True)

st.markdown("---")
st.caption("AI-Powered Task Management System — Intelligent Prioritization & Workload Balancing")
