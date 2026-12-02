import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Student Data Preprocessing", layout="wide")
st.title("Data Preprocessing for Missing Data and Outliers")
st.write("Practical 2 | Educational Data Mining and Learning Analytics")
st.caption("Upload a student-performance CSV or use the included sample dataset.")

uploaded = st.file_uploader("Upload CSV file", type=["csv"])
if uploaded is not None:
    data = pd.read_csv(uploaded)
else:
    data = pd.read_csv("data/student_performance_raw.csv")
    st.info("Showing the included sample student-performance dataset.")

st.subheader("1. Raw Dataset")
st.dataframe(data.head(10), use_container_width=True)
numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
if not numeric_cols:
    st.error("The dataset must contain at least one numeric column.")
    st.stop()

missing_before = int(data[numeric_cols].isna().sum().sum())
st.metric("Missing numeric values before treatment", missing_before)

st.subheader("2. Handle Missing Values")
imputation = st.selectbox("Choose missing-value technique", ["Mean Imputation", "Linear Interpolation"])
clean = data.copy()
if imputation == "Mean Imputation":
    for col in numeric_cols:
        clean[col] = clean[col].fillna(clean[col].mean())
else:
    for col in numeric_cols:
        clean[col] = clean[col].interpolate(method="linear", limit_direction="both")
        clean[col] = clean[col].fillna(clean[col].mean())

missing_after = int(clean[numeric_cols].isna().sum().sum())
c1, c2 = st.columns(2)
c1.metric("Missing values before", missing_before)
c2.metric("Missing values after", missing_after)
st.dataframe(clean.head(10), use_container_width=True)

st.subheader("3. Detect and Handle Outliers")
method = st.selectbox("Choose outlier detection method", ["Modified Z-Score", "Z-Score"])
if method == "Z-Score":
    threshold = st.slider("Absolute Z-score threshold", 2.0, 4.0, 3.0, 0.1)
else:
    threshold = st.slider("Absolute Modified Z-score threshold", 2.5, 5.0, 3.5, 0.1)

outlier_counts = {}
lower_bounds, upper_bounds = {}, {}
for col in numeric_cols:
    s = clean[col].astype(float)
    if method == "Z-Score":
        center, spread = s.mean(), s.std(ddof=0)
        if spread == 0 or pd.isna(spread):
            mask = pd.Series(False, index=s.index)
            lo, hi = s.min(), s.max()
        else:
            mask = ((s-center)/spread).abs() > threshold
            lo, hi = center-threshold*spread, center+threshold*spread
    else:
        center = s.median()
        mad = (s-center).abs().median()
        if mad == 0 or pd.isna(mad):
            mask = pd.Series(False, index=s.index)
            lo, hi = s.min(), s.max()
        else:
            modified_z = 0.6745*(s-center)/mad
            mask = modified_z.abs() > threshold
            robust_sd = 1.4826*mad
            lo, hi = center-threshold*robust_sd, center+threshold*robust_sd
    outlier_counts[col] = int(mask.sum())
    lower_bounds[col], upper_bounds[col] = lo, hi

st.write("Outliers detected in each numeric feature:")
st.dataframe(pd.DataFrame({"Feature": list(outlier_counts.keys()),
                           "Detected Outliers": list(outlier_counts.values())}),
             use_container_width=True)

handling = st.radio("How should detected outliers be handled?",
                    ["Capping (recommended for this demonstration)", "Keep values unchanged"])
processed = clean.copy()
if handling.startswith("Capping"):
    for col in numeric_cols:
        processed[col] = processed[col].clip(lower=lower_bounds[col], upper=upper_bounds[col])

st.subheader("4. Compare Dataset Characteristics")
comparison = pd.DataFrame({
    "Measure": ["Rows", "Numeric columns", "Missing numeric values", "Mean attendance",
                "Standard deviation of attendance", "Minimum attendance", "Maximum attendance"],
    "Before": [len(data), len(numeric_cols), missing_before,
               data["Attendance"].mean() if "Attendance" in data else np.nan,
               data["Attendance"].std() if "Attendance" in data else np.nan,
               data["Attendance"].min() if "Attendance" in data else np.nan,
               data["Attendance"].max() if "Attendance" in data else np.nan],
    "After": [len(processed), len(numeric_cols), int(processed[numeric_cols].isna().sum().sum()),
              processed["Attendance"].mean() if "Attendance" in processed else np.nan,
              processed["Attendance"].std() if "Attendance" in processed else np.nan,
              processed["Attendance"].min() if "Attendance" in processed else np.nan,
              processed["Attendance"].max() if "Attendance" in processed else np.nan]
})
st.dataframe(comparison, use_container_width=True)

if "Attendance" in numeric_cols:
    fig, ax = plt.subplots()
    ax.boxplot([clean["Attendance"], processed["Attendance"]], labels=["Before handling", "After handling"])
    ax.set_title("Attendance: Before vs After Outlier Treatment")
    ax.set_ylabel("Attendance")
    st.pyplot(fig)

st.subheader("5. Download Cleaned Dataset")
st.download_button("Download cleaned CSV", processed.to_csv(index=False).encode("utf-8"),
                   file_name="student_performance_cleaned.csv", mime="text/csv")
st.success("Preprocessing completed. Review the comparison before using the cleaned data for further analysis.")
st.caption("Note: Interpolation is most appropriate when rows have a meaningful order or time sequence. For independent student records, mean/median imputation is usually easier to justify.")
