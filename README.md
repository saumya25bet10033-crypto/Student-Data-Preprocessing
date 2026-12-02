# Practical 2: Data Preprocessing for Missing Data and Outliers

**Course:** Educational Data Mining and Learning Analytics  
**Student:** Saumya Kumari  
**Registration No.:** 25BET10033  
**University:** VIT Bhopal University

## Aim
To preprocess a student-performance dataset by handling missing values using mean imputation or interpolation, detecting outliers using Z-score or Modified Z-score analysis, and examining how preprocessing changes dataset characteristics.

## Project contents
- `app.py` — Streamlit application for uploading a CSV, imputing missing values, detecting outliers, capping extreme values, comparing statistics, and downloading the cleaned dataset.
- `data/student_performance_raw.csv` — reproducible sample student-performance dataset containing missing values and deliberately inserted extreme values for demonstration.
- `outputs/` — example cleaned datasets and charts generated for the practical.
- `requirements.txt` — Python dependencies.

## Run on your computer
1. Install Python 3.10 or newer.
2. Open this folder in VS Code.
3. Open the VS Code terminal.
4. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
5. The application opens in your browser. Use the included sample dataset or upload another student CSV.

## Techniques used
- Mean imputation: replaces a missing numeric value with that feature's mean.
- Linear interpolation: estimates missing values from neighbouring observations; it assumes a meaningful row/time order.
- Z-score: identifies values whose standardised distance from the mean exceeds a selected threshold (default 3).
- Modified Z-score: uses the median and median absolute deviation (MAD), making it less affected by extreme values (default threshold 3.5).
- Capping: limits flagged values to the selected detection bounds rather than deleting entire student records.

## Important note
The included data is synthetic and is intended only for demonstrating preprocessing. Do not treat it as real student assessment data. For a real dataset, inspect column meaning, missingness patterns, valid ranges, and the reason for extreme observations before choosing a treatment.
