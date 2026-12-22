
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="EduPredict AI",
    page_icon="app_icon.png",
    layout="wide"
)

st.title("🎓 EduPredict AI")
st.subheader("Student Academic Performance Analysis")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Page",
    ["Home", "Upload Data", "Dashboard", "Prediction", "Reports"]
)

if page == "Home":
    st.title("Welcome to EduPredict AI")
    st.write(
        "Analyse student academic performance "
        "using statistics and interactive visualisations."
    )

elif page == "Upload Data":
    st.header("Upload Student Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.session_state["data"] = df
        st.success("Dataset uploaded successfully!")
        st.dataframe(df)

elif page == "Dashboard":
    st.header("Statistical Dashboard")

    if "data" not in st.session_state:
        st.warning("Please upload your CSV file first.")
    else:
        df = st.session_state["data"]

        st.subheader("Dataset Overview")

        col1, col2 = st.columns(2)
        col1.metric("Total Students", len(df))
        col2.metric("Total Columns", len(df.columns))

        st.subheader("Statistical Summary")
        st.dataframe(df.describe())

        numeric_df = df.select_dtypes(include="number")

        if not numeric_df.empty:
            st.subheader("Correlation Analysis")
            st.plotly_chart(
                px.imshow(
                    numeric_df.corr(),
                    text_auto=True,
                    title="Correlation Heatmap"
                ),
                use_container_width=True
            )

            st.subheader("Data Distribution")

            selected_column = st.selectbox(
                "Select a numeric column",
                numeric_df.columns
            )

            st.plotly_chart(
                px.histogram(
                    df,
                    x=selected_column,
                    title=f"Distribution of {selected_column}"
                ),
                use_container_width=True
            )

            st.subheader("Student Performance Comparison")

            if len(numeric_df.columns) >= 2:
                x_column = st.selectbox(
                    "Select X-axis",
                    numeric_df.columns,
                    key="x_axis"
                )

                y_options = [
                    c for c in numeric_df.columns
                    if c != x_column
                ]

                y_column = st.selectbox(
                    "Select Y-axis",
                    y_options,
                    key="y_axis"
                )

                st.plotly_chart(
                    px.scatter(
                        df,
                        x=x_column,
                        y=y_column,
                        title=f"{x_column} vs {y_column}"
                    ),
                    use_container_width=True
                )


elif page == "Prediction":
    st.header("🤖 Student Performance Prediction")

    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, r2_score

    if "data" not in st.session_state:
        st.warning("Please upload your dataset first.")

    else:
        df = st.session_state["data"]

        features = [
            "Attendance",
            "Study_Hours",
            "Previous_Marks",
            "Assignment_Score",
            "Internal_Marks"
        ]

        target = "Final_Marks"

        required = features + [target]

        if not all(col in df.columns for col in required):
            st.error("Required columns are missing.")

        else:
            model_data = df[required].apply(
                pd.to_numeric, errors="coerce"
            ).dropna()

            if len(model_data) < 10:
                st.warning(
                    "At least 10 complete student records are needed."
                )

            else:
                X = model_data[features]
                y = model_data[target]

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )

                model = LinearRegression()
                model.fit(X_train, y_train)

                predictions = model.predict(X_test)

                st.subheader("Model Performance")
                st.metric(
                    "Mean Absolute Error",
                    f"{mean_absolute_error(y_test, predictions):.2f}"
                )
                st.metric(
                    "R² Score",
                    f"{r2_score(y_test, predictions):.3f}"
                )

                st.subheader("Predict Student Marks")

                attendance = st.number_input(
                    "Attendance", 0.0, 100.0, 85.0
                )
                study_hours = st.number_input(
                    "Study Hours", 0.0, 24.0, 3.0
                )
                previous_marks = st.number_input(
                    "Previous Marks", 0.0, 100.0, 70.0
                )
                assignment_score = st.number_input(
                    "Assignment Score", 0.0, 100.0, 75.0
                )
                internal_marks = st.number_input(
                    "Internal Marks", 0.0, 100.0, 70.0
                )

                if st.button("Predict Final Marks"):
                    new_student = pd.DataFrame([{
                        "Attendance": attendance,
                        "Study_Hours": study_hours,
                        "Previous_Marks": previous_marks,
                        "Assignment_Score": assignment_score,
                        "Internal_Marks": internal_marks
                    }])

                    result = model.predict(new_student)[0]

                    st.success(
                        f"Estimated Final Marks: {result:.2f}"
                    )

elif page == "Reports":
    st.header("📄 Academic Performance Reports")

    if "data" not in st.session_state:
        st.warning("Please upload your dataset first.")

    else:
        df = st.session_state["data"]

        st.subheader("Dataset Summary")

        st.write(f"Total Students: {len(df)}")
        st.write(f"Total Columns: {len(df.columns)}")

        st.subheader("Statistical Report")

        numeric_df = df.select_dtypes(include="number")
        summary = numeric_df.describe()

        st.dataframe(summary)

        # Download statistical summary
        csv_report = summary.to_csv().encode("utf-8")

        st.download_button(
            label="Download Statistical Report",
            data=csv_report,
            file_name="EduPredict_Statistical_Report.csv",
            mime="text/csv"
        )

        # Download complete dataset
        full_csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Complete Dataset",
            data=full_csv,
            file_name="EduPredict_Student_Data.csv",
            mime="text/csv"
        )

        st.success("Your reports are ready for download!")
