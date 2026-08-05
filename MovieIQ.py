# ==========================================================
# MovieIQ
# Predictive Analytics on Film Success
# Developed by Suraj Vasimalla
# ==========================================================

import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="MovieIQ Dashboard",
    page_icon="🎬",
    layout="wide"
)

# ==========================================================
# Title
# ==========================================================

st.title("🎬 MovieIQ Dashboard")
st.markdown("### Predictive Analytics on Film Success")
st.markdown("---")

# ==========================================================
# Load Dataset
# ==========================================================

@st.cache_data
def load_data():
    return pd.read_csv("dataset/movies_cleaned.csv")

df = load_data()

# ==========================================================
# Load Trained Model
# ==========================================================

model = joblib.load("model/random_forest_model.pkl")

# ==========================================================
# Sidebar Filters
# ==========================================================

st.sidebar.title("🎛 Filters")

# Extract unique genres
all_genres = set()

for genre_string in df["genres"]:
    for genre in genre_string.split("|"):
        all_genres.add(genre.strip())

genre_list = ["All"] + sorted(all_genres)

selected_genre = st.sidebar.selectbox(
    "Select Genre",
    genre_list
)

minimum_vote = st.sidebar.slider(
    "Minimum Vote Average",
    float(df["vote_average"].min()),
    float(df["vote_average"].max()),
    5.0,
    0.1
)

# ==========================================================
# Apply Filters
# ==========================================================

filtered_df = df.copy()

if selected_genre != "All":
    filtered_df = filtered_df[
        filtered_df["genres"].str.contains(
            selected_genre,
            case=False,
            na=False
        )
    ]

filtered_df = filtered_df[
    filtered_df["vote_average"] >= minimum_vote
]
# ==========================================================
# Dashboard Metrics
# ==========================================================

st.subheader("📊 Dashboard Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Movies",
    len(filtered_df)
)

col2.metric(
    "Average Rating",
    round(filtered_df["vote_average"].mean(),2)
)

col3.metric(
    "Average Budget",
    f"${filtered_df['budget'].mean():,.0f}"
)

success_rate = filtered_df["success"].mean()*100

col4.metric(
    "Success Rate",
    f"{success_rate:.1f}%"
)

st.markdown("---")

# ==========================================================
# Filtered Dataset
# ==========================================================

st.subheader("📋 Filtered Movie Dataset")

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)

st.markdown("---")

# ==========================================================
# Interactive Visualizations
# ==========================================================

st.header("📈 Exploratory Data Analysis")

# -------------------------------
# Budget vs Revenue
# -------------------------------

fig1 = px.scatter(
    filtered_df,
    x="budget",
    y="revenue",
    color="success",
    hover_name="title",
    title="Budget vs Revenue",
    labels={
        "budget":"Budget",
        "revenue":"Revenue"
    }
)

st.plotly_chart(fig1, use_container_width=True)

# -------------------------------
# Popularity Distribution
# -------------------------------

fig2 = px.histogram(
    filtered_df,
    x="popularity",
    nbins=30,
    title="Popularity Distribution"
)

st.plotly_chart(fig2, use_container_width=True)

# -------------------------------
# Vote Average Distribution
# -------------------------------

fig3 = px.box(
    filtered_df,
    x="success",
    y="vote_average",
    color="success",
    title="Vote Average vs Success"
)

st.plotly_chart(fig3, use_container_width=True)

# -------------------------------
# Runtime Distribution
# -------------------------------

fig4 = px.box(
    filtered_df,
    x="success",
    y="runtime",
    color="success",
    title="Runtime vs Success"
)

st.plotly_chart(fig4, use_container_width=True)

# -------------------------------
# Genre Distribution
# -------------------------------

genre_count = (
    filtered_df["genres"]
    .value_counts()
    .reset_index()
)

genre_count.columns = ["Genre","Movies"]

fig5 = px.bar(
    genre_count,
    x="Genre",
    y="Movies",
    title="Genre Distribution"
)

st.plotly_chart(fig5, use_container_width=True)

st.markdown("---")
# ==========================================================
# Statistical Test Results
# ==========================================================

st.header("📊 Statistical Test Results")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Independent T-Test")

    st.metric(
        "T Statistic",
        "2.0647"
    )

    st.metric(
        "P Value",
        "0.0391"
    )

    st.success(
        "Reject the Null Hypothesis\n\nPopularity differs significantly between successful and unsuccessful movies."
    )

with col2:

    st.subheader("Chi-Square Test")

    st.metric(
        "Chi-Square",
        "1.7731"
    )

    st.metric(
        "P Value",
        "0.9946"
    )

    st.info(
        "Fail to Reject the Null Hypothesis\n\nGenre and Success are independent."
    )

st.markdown("---")

# ==========================================================
# Movie Success Prediction
# ==========================================================

st.header("🎯 Movie Success Prediction")

col1, col2 = st.columns(2)

with col1:

    budget = st.number_input(
        "Budget",
        min_value=0.0,
        value=1000000.0,
        step=100000.0
    )

    popularity = st.number_input(
        "Popularity",
        min_value=0.0,
        value=20.0
    )

with col2:

    runtime = st.number_input(
        "Runtime",
        min_value=0.0,
        value=120.0
    )

    vote_average = st.number_input(
        "Vote Average",
        min_value=0.0,
        max_value=10.0,
        value=7.0
    )

if st.button("Predict Movie Success"):

    features = [[
        budget,
        popularity,
        runtime,
        vote_average
    ]]

    prediction = model.predict(features)[0]

    probability = model.predict_proba(features)[0]

    if prediction == 1:

        st.success(
            f"🎉 Prediction : Successful Movie\n\nConfidence : {probability[1]*100:.2f}%"
        )

    else:

        st.error(
            f"❌ Prediction : Unsuccessful Movie\n\nConfidence : {probability[0]*100:.2f}%"
        )

st.markdown("---")
# ==========================================================
# Top Rated Movies
# ==========================================================

st.header("⭐ Top 10 Highest Rated Movies")

top_movies = filtered_df.sort_values(
    by="vote_average",
    ascending=False
).head(10)

st.dataframe(
    top_movies[
        [
            "title",
            "genres",
            "vote_average",
            "budget",
            "revenue"
        ]
    ],
    use_container_width=True,
    hide_index=True
)

st.markdown("---")
# ==========================================================
# Search Movie
# ==========================================================

st.header("🔍 Search Movie")

movie_name = st.text_input(
    "Enter Movie Title"
)

if movie_name:

    result = filtered_df[
        filtered_df["title"].str.contains(
            movie_name,
            case=False,
            na=False
        )
    ]

    if len(result) > 0:

        st.dataframe(
            result,
            use_container_width=True
        )

    else:

        st.warning("No Movie Found")
# ==========================================================
# Download Dataset
# ==========================================================

st.markdown("---")

st.download_button(
    label="📥 Download Filtered Dataset",
    data=filtered_df.to_csv(index=False),
    file_name="filtered_movies.csv",
    mime="text/csv"
)
# ==========================================================
# Footer
# ==========================================================

st.markdown("---")

st.markdown(
    """
    ### 🎬 MovieIQ

    **Machine Learning Project**

    **Developed by:** Suraj Vasimalla

    MBA Final Year

    Technologies Used:
    - Python
    - Streamlit
    - Pandas
    - Plotly
    - Scikit-Learn
    """
)