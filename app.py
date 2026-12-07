import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import io
from datetime import datetime

from scipy.stats import kruskal

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

# -----------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="House Rent Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("House Rent Prediction")
st.write(
    "Data Science Project: Analyzing housing characteristics "
    "and predicting monthly rental prices in India."
)

st.sidebar.title("Project Settings")

student_name = st.sidebar.text_input(
    "Student Name",
    "Keith N Lonon"
)

student_id = st.sidebar.text_input(
    "Student ID",
    ""
)

github_link = st.sidebar.text_input(
    "GitHub Repository Link",
    "https://github.com/YOUR-USERNAME/house-rent-prediction"
)

# -----------------------------------------
# 2. LOAD DATASET
# -----------------------------------------

st.header("1. Dataset")

uploaded_file = st.file_uploader(
    "Upload House_Rent_Dataset.csv",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

else:
    file_path = os.path.join(
        "data",
        "House_Rent_Dataset.csv"
    )

    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
    else:
        st.warning(
            "Please upload House_Rent_Dataset.csv "
            "or place it inside the data folder."
        )
        st.stop()

# Clean column names
df.columns = df.columns.str.strip()

# Check required columns
required_columns = [
    "BHK",
    "Rent",
    "Size",
    "Bathroom",
    "City",
    "Furnishing Status"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        f"Missing required columns: {missing_columns}"
    )
    st.stop()

# -----------------------------------------
# 3. DATA CLEANING
# -----------------------------------------

st.header("2. Data Cleaning")

original_rows = len(df)

# Remove duplicate records
duplicates = df.duplicated().sum()
df = df.drop_duplicates()

# Convert numeric columns
numeric_columns = [
    "BHK",
    "Rent",
    "Size",
    "Bathroom"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Remove rows without target rent
df = df.dropna(subset=["Rent"])

# Remove invalid rental prices and property sizes
df = df[
    (df["Rent"] > 0) &
    (df["Size"] > 0)
]

# Remove records without city or furnishing information
df = df.dropna(
    subset=["City", "Furnishing Status"]
)

# Optional outlier removal
remove_outliers = st.checkbox(
    "Remove extreme rent outliers using IQR",
    value=False
)

outliers_removed = 0

if remove_outliers:
    q1 = df["Rent"].quantile(0.25)
    q3 = df["Rent"].quantile(0.75)

    iqr = q3 - q1

    lower = max(0, q1 - 1.5 * iqr)
    upper = q3 + 1.5 * iqr

    before = len(df)

    df = df[
        df["Rent"].between(lower, upper)
    ]

    outliers_removed = before - len(df)

if len(df) < 30:
    st.error("Not enough valid records for analysis.")
    st.stop()

st.success("Data cleaning completed!")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Original Records",
    f"{original_rows:,}"
)

col2.metric(
    "Cleaned Records",
    f"{len(df):,}"
)

col3.metric(
    "Duplicates Removed",
    f"{duplicates:,}"
)

st.write(
    "Extreme rent outliers removed:",
    outliers_removed
)

st.subheader("Dataset Preview")

st.dataframe(
    df.head(20),
    use_container_width=True
)

st.subheader("Missing Values")

st.dataframe(
    df.isnull().sum().rename("Missing Values")
)

# -----------------------------------------
# 4. EXPLORATORY DATA ANALYSIS
# -----------------------------------------

st.header("3. Exploratory Data Analysis")

st.subheader("Rental Price Distribution")

fig, ax = plt.subplots(figsize=(9, 5))

sns.histplot(
    df["Rent"],
    bins=40,
    kde=True,
    ax=ax
)

ax.set_title("Distribution of House Rental Prices")
ax.set_xlabel("Monthly Rent (Indian Rupees)")
ax.set_ylabel("Number of Properties")

st.pyplot(fig)
plt.close(fig)

# -----------------------------------------

st.subheader("Rental Prices by City")

city_rent = (
    df.groupby("City")["Rent"]
    .median()
    .sort_values(ascending=False)
)

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    x=city_rent.index,
    y=city_rent.values,
    ax=ax
)

ax.set_title("Median Rent by City")
ax.set_xlabel("City")
ax.set_ylabel("Median Monthly Rent")

plt.xticks(rotation=30)

st.pyplot(fig)
plt.close(fig)

# -----------------------------------------

st.subheader("Property Size vs Rental Price")

fig, ax = plt.subplots(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="Size",
    y="Rent",
    alpha=0.5,
    ax=ax
)

ax.set_title("Property Size vs Monthly Rent")
ax.set_xlabel("Property Size (Square Feet)")
ax.set_ylabel("Monthly Rent")

st.pyplot(fig)
plt.close(fig)

# -----------------------------------------

st.subheader("Furnishing Status vs Rental Price")

fig, ax = plt.subplots(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Furnishing Status",
    y="Rent",
    showfliers=False,
    ax=ax
)

ax.set_title("Rental Prices by Furnishing Status")
ax.set_xlabel("Furnishing Status")
ax.set_ylabel("Monthly Rent")

plt.xticks(rotation=20)

st.pyplot(fig)
plt.close(fig)

# -----------------------------------------
# 5. STATISTICAL ANALYSIS
# -----------------------------------------

st.header("4. Statistical Analysis")

st.write(
    "Research Hypothesis: Furnishing status has no "
    "significant effect on rental prices."
)

groups = [
    group["Rent"].values
    for _, group in df.groupby("Furnishing Status")
    if len(group) > 1
]

if len(groups) >= 2:

    statistic, p_value = kruskal(*groups)

    st.write(
        f"Kruskal-Wallis Statistic: {statistic:.4f}"
    )

    st.write(
        f"P-value: {p_value:.6f}"
    )

    if p_value < 0.05:

        st.warning(
            "Reject the null hypothesis. There is "
            "evidence of a statistically significant "
            "difference in rent distributions among "
            "furnishing groups."
        )

        statistical_result = (
            "The test found a statistically significant "
            "difference in rent distributions among "
            "furnishing groups."
        )

    else:

        st.success(
            "Fail to reject the null hypothesis. "
            "There is insufficient evidence of a "
            "significant difference in rent distributions."
        )

        statistical_result = (
            "The test did not find sufficient evidence "
            "of a statistically significant difference "
            "in rent distributions among furnishing groups."
        )

else:
    statistic = None
    p_value = None

    statistical_result = (
        "There were not enough furnishing groups "
        "for statistical testing."
    )

    st.warning(statistical_result)

st.caption(
    "Significance level: 0.05. Statistical association "
    "does not prove causation."
)

# -----------------------------------------
# 6. MACHINE LEARNING
# -----------------------------------------

st.header("5. Machine Learning")

st.write(
    "Three regression models are trained to predict "
    "monthly house rental prices."
)

# Target variable
X = df.drop(columns=["Rent"])

y = df["Rent"]

# Select model features
numeric_features = [
    "BHK",
    "Size",
    "Bathroom"
]

categorical_features = [
    col for col in [
        "Area Type",
        "City",
        "Furnishing Status",
        "Tenant Preferred"
    ]
    if col in X.columns
]

features = numeric_features + categorical_features

X = X[features]

# Split dataset
test_percentage = st.sidebar.slider(
    "Test set percentage",
    10,
    35,
    20
)

random_seed = st.sidebar.number_input(
    "Random seed",
    min_value=1,
    max_value=9999,
    value=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_percentage / 100,
    random_state=int(random_seed)
)

# Numeric preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

# Define models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,
        min_samples_leaf=5,
        random_state=int(random_seed)
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        random_state=int(random_seed),
        n_jobs=-1
    )
}

results = []
trained_models = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    })

    trained_models[name] = pipeline

# Model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE"
).reset_index(drop=True)

st.subheader("Model Performance Comparison")

st.dataframe(
    results_df.style.format({
        "MAE": "{:,.2f}",
        "MSE": "{:,.2f}",
        "RMSE": "{:,.2f}",
        "R2": "{:.4f}"
    }),
    use_container_width=True
)

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

st.success(
    f"Best model based on RMSE: {best_model_name}"
)

st.write(
    "Lower MAE, MSE, and RMSE indicate smaller "
    "prediction errors. Higher R2 generally indicates "
    "a better model fit."
)

# -----------------------------------------
# 7. RENT PREDICTION
# -----------------------------------------

st.header("6. Predict House Rent")

st.write(
    "Enter housing characteristics to estimate "
    "the monthly rental price."
)

with st.form("rent_prediction"):

    bhk = st.number_input(
        "Number of Bedrooms (BHK)",
        min_value=1,
        max_value=20,
        value=2
    )

    size = st.number_input(
        "Property Size (Square Feet)",
        min_value=100,
        max_value=20000,
        value=1000
    )

    bathroom = st.number_input(
        "Number of Bathrooms",
        min_value=1,
        max_value=20,
        value=2
    )

    prediction_input = {
        "BHK": bhk,
        "Size": size,
        "Bathroom": bathroom
    }

    for col in categorical_features:

        options = sorted(
            df[col].dropna().astype(str).unique()
        )

        if len(options) > 0:

            prediction_input[col] = st.selectbox(
                col,
                options
            )

    predict_button = st.form_submit_button(
        "Predict Monthly Rent"
    )

if predict_button:

    input_df = pd.DataFrame(
        [prediction_input],
        columns=features
    )

    predicted_rent = best_model.predict(
        input_df
    )[0]

    st.success(
        f"Estimated Monthly Rent: ₹{predicted_rent:,.2f}"
    )

# -----------------------------------------
# 8. PDF REPORT GENERATION
# -----------------------------------------

st.header("7. Final Project Report")

st.write(
    "Generate a PDF report containing your project "
    "description, statistical findings, and model results."
)

def create_pdf():

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch
    )

    styles = getSampleStyleSheet()

    story = []

    story.append(
        Paragraph(
            "House Rent Prediction",
            styles["Title"]
        )
    )

    story.append(
        Paragraph(
            "Final Data Science Project Report",
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            f"Student Name: {student_name}",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            f"Student ID: {student_id or 'Not provided'}",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            f"Date: {datetime.now().strftime('%B %d, %Y')}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 15))

    sections = [
        (
            "1. Research Question",
            "How do property size, bedrooms, bathrooms, "
            "furnishing status, and city location affect "
            "rental prices, and can machine learning "
            "models accurately predict monthly rent?"
        ),
        (
            "2. Dataset",
            f"The House Rent Prediction Dataset contains "
            f"{len(df):,} cleaned rental records and "
            f"{len(df.columns)} columns in the analyzed data. "
            "The target variable is monthly Rent in Indian rupees."
        ),
        (
            "3. Data Cleaning",
            f"Removed {duplicates:,} duplicate records. "
            f"Removed {outliers_removed:,} additional rent "
            "outliers using the optional IQR procedure. "
            "Missing and invalid values were handled "
            "before model training."
        ),
        (
            "4. Exploratory Data Analysis",
            "Histograms, bar charts, scatter plots, and "
            "boxplots were used to explore rent distributions, "
            "city differences, property size, and furnishing status."
        ),
        (
            "5. Statistical Analysis",
            statistical_result
        ),
        (
            "6. Machine Learning",
            "Linear Regression, Decision Tree Regressor, "
            "and Random Forest Regressor were compared using "
            "a held-out test dataset."
        ),
        (
            "7. Conclusion",
            f"The best model based on RMSE was {best_model_name}. "
            "Model performance should be interpreted using "
            "all evaluation metrics and the limitations of "
            "the available dataset."
        ),
        (
            "8. Limitations",
            "Potential limitations include extreme rental "
            "prices, unequal city representation, categorical "
            "variables, and the relatively small size of the dataset."
        ),
        (
            "9. GitHub Repository",
            github_link
        )
    ]

    for heading, content in sections:

        story.append(
            Paragraph(heading, styles["Heading2"])
        )

        story.append(
            Paragraph(
                content.replace("&", "&amp;"),
                styles["BodyText"]
            )
        )

        story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "Machine Learning Results",
            styles["Heading2"]
        )
    )

    table_data = [
        ["Model", "MAE", "MSE", "RMSE", "R2"]
    ]

    for _, row in results_df.iterrows():

        table_data.append([
            row["Model"],
            f'{row["MAE"]:,.2f}',
            f'{row["MSE"]:,.2f}',
            f'{row["RMSE"]:,.2f}',
            f'{row["R2"]:.4f}'
        ])

    table = Table(
        table_data,
        repeatRows=1
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 6)
        ])
    )

    story.append(table)

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


pdf_data = create_pdf()

st.download_button(
    label="Download Final Project Report (PDF)",
    data=pdf_data,
    file_name="House_Rent_Prediction_Report.pdf",
    mime="application/pdf"
)

st.success(
    "Your House Rent Prediction application is ready!"
)




