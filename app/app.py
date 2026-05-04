"""
Student Dropout Prediction – Streamlit App
HCS221 Assignment
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Dropout Predictor",
    page_icon="🎓",
    layout="wide"
)

# ── Load artefacts ───────────────────────────────────────────────────────────
@st.cache_resource
def load_artefacts():
    model        = joblib.load("dropout_model.pkl")
    scaler       = joblib.load("scaler.pkl")
    feature_cols = joblib.load("feature_cols.pkl")
    return model, scaler, feature_cols

model, scaler, feature_cols = load_artefacts()

# ── Header ───────────────────────────────────────────────────────────────────
st.title("🎓 Student Dropout Prediction System")
st.divider()

# ── Sidebar – navigation ─────────────────────────────────────────────────────
page = st.sidebar.radio(
    "Navigation",
    ["🔮 Predict Single Student", "📊 Batch Prediction (CSV)", "📈 Model Info"]
)

# ════════════════════════════════════════════════════════════════════════════
# PAGE 1 – Single Prediction
# ════════════════════════════════════════════════════════════════════════════
if page == "🔮 Predict Single Student":
    st.header("🔮 Single Student Risk Assessment")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Personal Information")
        age            = st.slider("Age", 18, 24, 21)
        gender         = st.selectbox("Gender", ["Male", "Female"])
        location       = st.selectbox("Location", ["Urban", "Rural"])
        part_time_job  = st.selectbox("Part-Time Job", ["No", "Yes"])

    with col2:
        st.subheader("Socio-Economic Factors")
        family_income          = st.number_input("Family Income (USD/month)", 50, 800, 250)
        fees_paid              = st.selectbox("Fees Paid", ["Full", "Partial", "None"])
        internet_access        = st.selectbox("Internet Access", ["Good", "Moderate", "Poor"])
        electricity_reliability = st.selectbox("Electricity Reliability", ["High", "Medium", "Low"])
        transport_time         = st.slider("Transport Time to Campus (hours)", 0.0, 4.0, 0.5, 0.1)

    with col3:
        st.subheader("Academic Factors")
        study_hours     = st.slider("Daily Study Hours", 0.0, 10.0, 3.0, 0.5)
        attendance_rate = st.slider("Attendance Rate (%)", 0.0, 100.0, 75.0, 1.0)
        lms_logins      = st.number_input("LMS Logins (per month)", 0, 100, 15)
        previous_grade  = st.selectbox("Previous Grade", ["3", "2.2", "2.1", "1", "F"])
        stress_level    = st.slider("Stress Level (1–10)", 1.0, 10.0, 5.0, 0.1)

    st.divider()

    if st.button("🔍 Predict Dropout Risk", type="primary", use_container_width=True):

        # ── Encode inputs ────────────────────────────────────────────────────
        internet_map = {'Poor': 0, 'Moderate': 1, 'Good': 2}
        elec_map     = {'Low': 0, 'Medium': 1, 'High': 2}
        fees_map     = {'None': 0, 'Partial': 1, 'Full': 2}
        grade_map    = {'F': 0.0, '1': 1.0, '2.1': 2.1, '2.2': 2.2, '3': 3.0}

        income_q25 = 182.5   # approximate 25th percentile from training data

        engagement_score    = study_hours * (attendance_rate / 100)
        financial_risk_score = (
            int(family_income < income_q25) +
            int(fees_paid == 'None')
        )

        input_data = pd.DataFrame([{
            'age':                        age,
            'gender_enc':                 int(gender == 'Female'),
            'location_enc':               int(location == 'Rural'),
            'family_income':              family_income,
            'internet_access_enc':        internet_map[internet_access],
            'electricity_reliability_enc': elec_map[electricity_reliability],
            'transport_time':             transport_time,
            'study_hours':                study_hours,
            'attendance_rate':            attendance_rate,
            'lms_logins':                 lms_logins,
            'previous_grade_num':         grade_map[previous_grade],
            'fees_paid_enc':              fees_map[fees_paid],
            'part_time_job_enc':          int(part_time_job == 'Yes'),
            'stress_level':               stress_level,
            'engagement_score':           engagement_score,
            'financial_risk_score':       financial_risk_score,
        }])[feature_cols]

        proba      = model.predict_proba(input_data)[0][1]
        prediction = int(proba >= 0.5)

        # ── Display result ───────────────────────────────────────────────────
        res_col, gauge_col = st.columns([1, 1])

        with res_col:
            if prediction == 1:
                st.error(f"## ⚠️ HIGH DROPOUT RISK\nDropout Probability: **{proba:.1%}**")
                st.markdown("This student shows significant risk factors for dropping out.")
            else:
                st.success(f"## ✅ LOW DROPOUT RISK\nDropout Probability: **{proba:.1%}**")
                st.markdown("This student is likely to continue their studies.")

            # Risk factors
            st.subheader("Risk Factor Summary")
            risk_items = []
            if fees_paid == 'None':
                risk_items.append("❌ Fees not paid")
            if attendance_rate < 60:
                risk_items.append("❌ Low attendance rate")
            if previous_grade == 'F':
                risk_items.append("❌ Failed previous grade")
            if location == 'Rural':
                risk_items.append("⚠️ Rural location")
            if internet_access == 'Poor':
                risk_items.append("⚠️ Poor internet access")
            if family_income < income_q25:
                risk_items.append("⚠️ Low family income")
            if stress_level > 7:
                risk_items.append("⚠️ High stress level")
            if part_time_job == 'Yes':
                risk_items.append("⚠️ Working part-time")

            if risk_items:
                for item in risk_items:
                    st.write(item)
            else:
                st.write("✅ No major risk factors identified.")

        with gauge_col:
            # Probability gauge
            fig, ax = plt.subplots(figsize=(5, 4), subplot_kw={'projection': 'polar'})
            theta = np.linspace(0, np.pi, 200)
            r = np.ones(200)

            # Background arc
            ax.fill_between(theta[:100], 0.7, 1.0, color='green', alpha=0.3)
            ax.fill_between(theta[67:133], 0.7, 1.0, color='orange', alpha=0.3)
            ax.fill_between(theta[100:], 0.7, 1.0, color='red', alpha=0.3)

            # Needle
            needle_theta = np.pi * (1 - proba)
            ax.annotate('', xy=(needle_theta, 0.85), xytext=(needle_theta, 0.0),
                        arrowprops=dict(arrowstyle='->', color='black', lw=2))
            ax.set_ylim(0, 1)
            ax.set_theta_zero_location('W')
            ax.set_theta_direction(-1)
            ax.set_thetamin(0)
            ax.set_thetamax(180)
            ax.set_rticks([])
            ax.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
            ax.set_xticklabels(['100%', '75%', '50%', '25%', '0%'])
            ax.set_title(f'Dropout Probability\n{proba:.1%}', fontsize=12, fontweight='bold', pad=15)

            low_p  = mpatches.Patch(color='green',  alpha=0.5, label='Low Risk')
            med_p  = mpatches.Patch(color='orange', alpha=0.5, label='Medium Risk')
            high_p = mpatches.Patch(color='red',    alpha=0.5, label='High Risk')
            ax.legend(handles=[low_p, med_p, high_p],
                      loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)

            st.pyplot(fig)
            plt.close()

# ════════════════════════════════════════════════════════════════════════════
# PAGE 2 – Batch Prediction
# ════════════════════════════════════════════════════════════════════════════
elif page == "📊 Batch Prediction (CSV)":
    st.header("📊 Batch Prediction from CSV")
    st.markdown(
        "Upload a CSV file with student data. The file should contain the same columns "
        "as the training dataset (excluding `dropout`)."
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df_batch = pd.read_csv(uploaded)
        st.write(f"Loaded **{len(df_batch):,}** records.")
        st.dataframe(df_batch.head())

        if st.button("Run Batch Prediction", type="primary"):
            try:
                internet_map = {'Poor': 0, 'Moderate': 1, 'Good': 2}
                elec_map     = {'Low': 0, 'Medium': 1, 'High': 2}
                fees_map     = {'None': 0, 'Partial': 1, 'Full': 2}
                grade_map    = {'F': 0.0, '1': 1.0, '2.1': 2.1, '2.2': 2.2, '3': 3.0}

                df_batch['fees_paid']        = df_batch['fees_paid'].fillna('None')
                df_batch['previous_grade_num'] = df_batch['previous_grade'].map(grade_map)
                for col in ['family_income', 'study_hours', 'attendance_rate']:
                    df_batch[col] = df_batch[col].fillna(df_batch[col].median())

                df_batch['internet_access_enc']         = df_batch['internet_access'].map(internet_map)
                df_batch['electricity_reliability_enc'] = df_batch['electricity_reliability'].map(elec_map)
                df_batch['fees_paid_enc']               = df_batch['fees_paid'].map(fees_map)
                df_batch['gender_enc']                  = (df_batch['gender'] == 'Female').astype(int)
                df_batch['location_enc']                = (df_batch['location'] == 'Rural').astype(int)
                df_batch['part_time_job_enc']           = (df_batch['part_time_job'] == 'Yes').astype(int)
                df_batch['engagement_score']            = df_batch['study_hours'] * (df_batch['attendance_rate'] / 100)
                income_q25                              = df_batch['family_income'].quantile(0.25)
                df_batch['financial_risk_score']        = (
                    (df_batch['family_income'] < income_q25).astype(int) +
                    (df_batch['fees_paid'] == 'None').astype(int)
                )

                X_batch = df_batch[feature_cols]
                probas  = model.predict_proba(X_batch)[:, 1]
                preds   = (probas >= 0.5).astype(int)

                df_batch['dropout_probability'] = probas.round(4)
                df_batch['dropout_prediction']  = preds
                df_batch['risk_label']          = pd.cut(
                    probas, bins=[0, 0.4, 0.65, 1.0],
                    labels=['Low Risk', 'Medium Risk', 'High Risk']
                )

                st.success("Prediction complete!")

                # Summary
                n_high = (df_batch['risk_label'] == 'High Risk').sum()
                n_med  = (df_batch['risk_label'] == 'Medium Risk').sum()
                n_low  = (df_batch['risk_label'] == 'Low Risk').sum()

                c1, c2, c3 = st.columns(3)
                c1.metric("🔴 High Risk",   f"{n_high:,}", f"{n_high/len(df_batch)*100:.1f}%")
                c2.metric("🟠 Medium Risk", f"{n_med:,}",  f"{n_med/len(df_batch)*100:.1f}%")
                c3.metric("🟢 Low Risk",    f"{n_low:,}",  f"{n_low/len(df_batch)*100:.1f}%")

                st.dataframe(
                    df_batch[['dropout_probability', 'dropout_prediction', 'risk_label']].head(20)
                )

                csv_out = df_batch.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "⬇️ Download Predictions CSV",
                    data=csv_out,
                    file_name="dropout_predictions.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.error(f"Error during prediction: {e}")

# ════════════════════════════════════════════════════════════════════════════
# PAGE 3 – Model Info
# ════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Info":
    st.header("📈 Model Information & Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Model Details")
        st.markdown("""
        | Property | Value |
        |----------|-------|
        | **Algorithm** | Gradient Boosting Classifier |
        | **n_estimators** | 100 |
        | **learning_rate** | 0.1 |
        | **max_depth** | 5 |
        | **Features used** | 16 |
        | **Training set** | 80% of 523,574 records |
        | **Test set** | 20% of 523,574 records |
        """)

        st.subheader("Performance Metrics (Test Set)")
        metrics = {
            'Accuracy':  '—',
            'Precision': '—',
            'Recall':    '—',
            'F1-Score':  '—',
            'ROC-AUC':   '—',
        }
        st.info("Run the Jupyter Notebook to populate exact metrics. "
                "Expected: ROC-AUC ≈ 0.75–0.85 for Gradient Boosting.")

    with col2:
        st.subheader("Features Used")
        features_display = [
            ("age", "Student age"),
            ("gender_enc", "Gender (0=Male, 1=Female)"),
            ("location_enc", "Location (0=Urban, 1=Rural)"),
            ("family_income", "Monthly family income (USD)"),
            ("internet_access_enc", "Internet quality (0–2)"),
            ("electricity_reliability_enc", "Power reliability (0–2)"),
            ("transport_time", "Travel time to campus (hrs)"),
            ("study_hours", "Daily study hours"),
            ("attendance_rate", "Class attendance (%)"),
            ("lms_logins", "LMS logins per month"),
            ("previous_grade_num", "Previous academic grade"),
            ("fees_paid_enc", "Fees status (0=None, 1=Partial, 2=Full)"),
            ("part_time_job_enc", "Part-time employment"),
            ("stress_level", "Stress level (1–10)"),
            ("engagement_score", "⭐ Engineered: study_hrs × attendance/100"),
            ("financial_risk_score", "⭐ Engineered: composite financial risk"),
        ]
        df_feats = pd.DataFrame(features_display, columns=['Feature', 'Description'])
        st.dataframe(df_feats, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("How to Run Locally")
    st.code("""
# Install dependencies
pip install streamlit scikit-learn pandas numpy matplotlib joblib

# Make sure these files are in the same folder:
#   app.py, dropout_model.pkl, scaler.pkl, feature_cols.pkl

# Run the app
streamlit run app.py
    """, language="bash")

# ── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "HCS221 Assignment | Great Zimbabwe University | "
    "School of Natural Science | Dept. of Mathematics & Computer Science"
)
