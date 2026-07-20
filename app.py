import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
from io import BytesIO
from wordcloud import WordCloud, STOPWORDS
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
)
import warnings
warnings.filterwarnings('ignore')

plt.switch_backend('Agg')

st.set_page_config(
    page_title="Depression Level Predictor",
    page_icon=":brain:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS for mobile responsiveness ───
st.markdown("""
<style>
    /* Mobile responsive adjustments */
    @media (max-width: 768px) {
        .stApp {
            padding: 0.5rem;
        }
        .stPlotlyChart {
            width: 100% !important;
        }
        .stDataFrame {
            font-size: 0.7rem;
        }
        h1 { font-size: 1.5rem !important; }
        h2 { font-size: 1.2rem !important; }
        h3 { font-size: 1rem !important; }
        .main-header {
            padding: 1rem 0.5rem !important;
        }
        .metric-card {
            padding: 0.5rem !important;
            margin: 0.25rem 0 !important;
        }
        .stButton button {
            width: 100%;
        }
    }
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d6a9f 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        margin: 0;
        font-weight: 700;
        font-size: 2rem;
    }
    .main-header p {
        margin: 0.25rem 0 0 0;
        opacity: 0.9;
        font-size: 0.95rem;
    }
    .metric-card {
        background: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        border-left: 4px solid #2d6a9f;
        height: 100%;
    }
    .metric-card .value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #1e3a5f;
    }
    .metric-card .label {
        font-size: 0.8rem;
        color: #555;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px 6px 0 0;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# ─── Load Dataset ───
@st.cache_data
def load_data():
    df = pd.read_csv("depression_dataset_reddit_cleaned.csv")
    return df

@st.cache_data
def get_sample_texts(df):
    depressed = df[df["is_depression"] == 1]["clean_text"].sample(min(5, df[df["is_depression"] == 1].shape[0]), random_state=42).tolist()
    nondepressed = df[df["is_depression"] == 0]["clean_text"].sample(min(5, df[df["is_depression"] == 0].shape[0]), random_state=42).tolist()
    return depressed, nondepressed

@st.cache_data
def create_wordcloud(data, title):
    stopwords_set = set(STOPWORDS)
    stopwords_set.update(["get", "im", "ive", "dont", "didnt", "it s", "cant", "youre", "thats"])
    text = " ".join(data.astype(str))
    wc = WordCloud(
        width=800, height=400,
        background_color="white",
        stopwords=stopwords_set,
        max_words=100,
        colormap="RdYlBu_r"
    ).generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold")
    return fig

df = load_data()

# ─── Preprocess text ───
@st.cache_data
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ─── Sidebar Navigation ───
st.sidebar.markdown(
    "<h2 style='text-align: center; color: #2d6a9f;'>NAVIGATION</h2>",
    unsafe_allow_html=True
)
menu = st.sidebar.radio(
    "Go to",
    ["Home / Overview", "Data Exploration", "Preprocessing & Features", "Model Training", "Predict Depression"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "<p style='text-align: center; color: #888; font-size: 0.8rem;'>Predicting Depression Levels<br>in Students using NLP</p>",
    unsafe_allow_html=True
)

# ────────────────────────────────────────────
# PAGE 1: HOME / OVERVIEW
# ────────────────────────────────────────────
if menu == "Home / Overview":
    st.markdown('<div class="main-header"><h1>DEPRESSION LEVEL PREDICTOR</h1><p>NLP-based Machine Learning Model for Predicting Depression from Textual Data</p></div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="value">{df.shape[0]:,}</div><div class="label">Total Posts</div></div>', unsafe_allow_html=True)
    with col2:
        depressed_count = df["is_depression"].sum()
        st.markdown(f'<div class="metric-card"><div class="value">{depressed_count:,}</div><div class="label">Depressed</div></div>', unsafe_allow_html=True)
    with col3:
        nondepressed_count = df.shape[0] - depressed_count
        st.markdown(f'<div class="metric-card"><div class="value">{nondepressed_count:,}</div><div class="label">Non-Depressed</div></div>', unsafe_allow_html=True)
    with col4:
        ratio = depressed_count / (nondepressed_count + 1)
        st.markdown(f'<div class="metric-card"><div class="value">{ratio:.2f}</div><div class="label">Depressed Ratio</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("ABOUT THE PROJECT")
        st.markdown("""
        This project develops and evaluates **NLP-based machine learning models** to predict depression
        from textual data. Using the **Depression Reddit Cleaned dataset**, the system applies:

        - **Text Preprocessing**: Tokenization, stop-word removal, lemmatization
        - **Feature Extraction**: TF-IDF, Bag-of-Words
        - **Classification Models**: Logistic Regression, SVM, Random Forest
        - **Evaluation**: Accuracy, Precision, Recall, F1-Score

        The goal is to create a scalable, data-driven system for early identification of
        depression indicators in textual content.
        """)

        st.subheader("OBJECTIVES")
        objectives = [
            "Collect and understand the Depression Reddit Cleaned dataset",
            "Preprocess and clean textual data to remove noise",
            "Extract features using TF-IDF and Bag-of-Words",
            "Train ML models (Logistic Regression, SVM, Random Forest)",
            "Evaluate performance using accuracy, precision, recall, and F1-score"
        ]
        for obj in objectives:
            st.markdown(f"- {obj}")

    with c2:
        st.subheader("CLASS DISTRIBUTION")
        fig = px.pie(
            names=["Non-Depressed", "Depressed"],
            values=[nondepressed_count, depressed_count],
            color_discrete_sequence=["#6baed6", "#d43f3a"],
            hole=0.4
        )
        fig.update_traces(textinfo="label+percent", textfont_size=13)
        fig.update_layout(showlegend=False, height=280, margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("DATASET SAMPLE")
    col_display = ["clean_text", "is_depression"]
    sample = df[col_display].head(100)
    st.dataframe(sample, use_container_width=True, height=300)

# ────────────────────────────────────────────
# PAGE 2: DATA EXPLORATION
# ────────────────────────────────────────────
elif menu == "Data Exploration":
    st.markdown('<div class="main-header"><h1>DATA EXPLORATION</h1><p>Explore the Depression Reddit Cleaned Dataset</p></div>', unsafe_allow_html=True)

    st.subheader("DATASET INFORMATION")
    col1, col2 = st.columns(2)
    with col1:
        buffer = BytesIO()
        df_info = pd.DataFrame({
            "Column": df.columns.tolist(),
            "Type": df.dtypes.tolist(),
            "Non-Null Count": df.count().tolist(),
            "Null Count": df.isnull().sum().tolist()
        })
        st.dataframe(df_info, use_container_width=True, hide_index=True)
    with col2:
        desc = pd.DataFrame({
            "Metric": ["Total Rows", "Total Columns", "Memory Usage"],
            "Value": [
                f"{df.shape[0]:,}",
                df.shape[1],
                f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB"
            ]
        })
        st.dataframe(desc, use_container_width=True, hide_index=True)

    st.subheader("TEXT LENGTH DISTRIBUTION")
    df["text_length"] = df["clean_text"].str.split().str.len()
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Distribution by Class", "Overall Distribution"))
    for i, (label, color) in enumerate([("Non-Depressed", "#6baed6"), ("Depressed", "#d43f3a")], 1):
        data = df[df["is_depression"] == i - 1]["text_length"]
        fig.add_trace(go.Histogram(x=data, name=label, marker_color=color, opacity=0.7, nbinsx=50), row=1, col=1)
    fig.add_trace(go.Histogram(x=df["text_length"], name="All Posts", marker_color="#2d6a9f", opacity=0.7, nbinsx=50), row=1, col=2)
    fig.update_layout(height=380, showlegend=False, margin=dict(t=30, b=0, l=0, r=0))
    fig.update_xaxes(title_text="Word Count")
    fig.update_yaxes(title_text="Frequency")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("WORD CLOUDS")
    wc1, wc2 = st.columns(2)
    with wc1:
        fig1 = create_wordcloud(df[df["is_depression"] == 0]["clean_text"], "Non-Depressed Posts - Common Words")
        st.pyplot(fig1, use_container_width=True)
    with wc2:
        fig2 = create_wordcloud(df[df["is_depression"] == 1]["clean_text"], "Depressed Posts - Common Words")
        st.pyplot(fig2, use_container_width=True)

    st.subheader("SAMPLE POSTS BY CLASS")
    dep_samples, nondep_samples = get_sample_texts(df)
    tab1, tab2 = st.tabs(["Depressed Posts", "Non-Depressed Posts"])
    with tab1:
        for i, txt in enumerate(dep_samples, 1):
            st.info(f"**Sample {i}:** {txt[:500]}{'...' if len(txt) > 500 else ''}")
    with tab2:
        for i, txt in enumerate(nondep_samples, 1):
            st.success(f"**Sample {i}:** {txt[:500]}{'...' if len(txt) > 500 else ''}")

# ────────────────────────────────────────────
# PAGE 3: PREPROCESSING & FEATURES
# ────────────────────────────────────────────
elif menu == "Preprocessing & Features":
    st.markdown('<div class="main-header"><h1>PREPROCESSING & FEATURE EXTRACTION</h1><p>Text preprocessing pipeline and feature engineering</p></div>', unsafe_allow_html=True)

    st.subheader("PREPROCESSING PIPELINE")
    st.markdown("""
    The following steps are applied to clean and normalize the textual data:

    1. **Lowercasing** - Convert all text to lowercase for uniformity
    2. **URL Removal** - Strip out hyperlinks and web addresses
    3. **Special Character Removal** - Remove punctuation, numbers, and symbols
    4. **Whitespace Normalization** - Collapse multiple spaces into one
    5. **Tokenization** - Split text into individual words
    6. **Stop Word Removal** - Filter out common English stop words
    7. **Lemmatization** - Reduce words to their base dictionary form
    """)

    st.subheader("FEATURE EXTRACTION TECHNIQUES")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**BAG-OF-WORDS (BOW)**")
        st.markdown("""
        Represents text as a vector of word frequencies. Each position in the vector
        corresponds to a unique word in the corpus, and the value indicates how many
        times that word appears in the document.

        *Simple, interpretable, captures word frequency patterns.*
        """)
    with col2:
        st.markdown("**TF-IDF (TERM FREQUENCY-INVERSE DOCUMENT FREQUENCY)**")
        st.markdown("""
        Weighs words by their importance across the entire dataset. Rare words that
        appear in few documents get higher weight, while common words are downweighted.

        *Reduces noise from frequently occurring but uninformative words.*
        """)

    with st.expander("PREVIEW: RAW VS PREPROCESSED TEXT"):
        sample_texts = df["clean_text"].sample(3, random_state=42).tolist()
        for i, raw in enumerate(sample_texts, 1):
            processed = preprocess_text(raw)
            st.markdown(f"**Original {i}:** {raw[:300]}{'...' if len(raw) > 300 else ''}")
            st.markdown(f"**Processed {i}:** {processed[:300]}{'...' if len(processed) > 300 else ''}")
            st.markdown("---")

    st.subheader("TF-IDF FEATURE PREVIEW")
    with st.spinner("Generating TF-IDF features..."):
        sample_df = df.sample(min(500, df.shape[0]), random_state=42)
        vectorizer = TfidfVectorizer(max_features=20, stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(sample_df["clean_text"])
        feature_names = vectorizer.get_feature_names_out()
        top_indices = np.argsort(tfidf_matrix.sum(axis=0).A1)[::-1][:15]
        top_features = [(feature_names[i], tfidf_matrix[:, i].sum()) for i in top_indices]
        feat_df = pd.DataFrame(top_features, columns=["Feature", "TF-IDF Score"])
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    st.subheader("TOP TF-IDF FEATURES BY CLASS")
    with st.spinner("Calculating class-specific TF-IDF..."):
        tfidf_full = TfidfVectorizer(max_features=500, stop_words="english")
        tfidf_full.fit(df["clean_text"])
        vocab = tfidf_full.get_feature_names_out()

        depressed_texts = df[df["is_depression"] == 1]["clean_text"]
        nondepressed_texts = df[df["is_depression"] == 0]["clean_text"]

        depressed_vec = tfidf_full.transform(depressed_texts)
        nondepressed_vec = tfidf_full.transform(nondepressed_texts)

        depressed_means = np.array(depressed_vec.mean(axis=0)).flatten()
        nondepressed_means = np.array(nondepressed_vec.mean(axis=0)).flatten()

        diff = depressed_means - nondepressed_means
        top_depressed_idx = np.argsort(diff)[-10:]
        top_nondepressed_idx = np.argsort(diff)[:10]

        fig = make_subplots(rows=1, cols=2, subplot_titles=("Top Depressed Markers", "Top Non-Depressed Markers"), shared_yaxes=False)
        fig.add_trace(go.Bar(
            x=[vocab[i] for i in top_depressed_idx],
            y=[diff[i] for i in top_depressed_idx],
            marker_color="#d43f3a",
            name="Depressed"
        ), row=1, col=1)
        fig.add_trace(go.Bar(
            x=[vocab[i] for i in top_nondepressed_idx],
            y=[-diff[i] for i in top_nondepressed_idx],
            marker_color="#6baed6",
            name="Non-Depressed"
        ), row=1, col=2)
        fig.update_layout(height=380, showlegend=False, margin=dict(t=30, b=0, l=0, r=0))
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

# ────────────────────────────────────────────
# PAGE 4: MODEL TRAINING
# ────────────────────────────────────────────
elif menu == "Model Training":
    st.markdown('<div class="main-header"><h1>MODEL TRAINING & EVALUATION</h1><p>Train ML classifiers and evaluate performance</p></div>', unsafe_allow_html=True)

    st.sidebar.markdown("---")
    st.sidebar.subheader("MODEL SETTINGS")

    feature_method = st.sidebar.selectbox(
        "Feature Extraction Method",
        ["TF-IDF (Recommended)", "Bag-of-Words"],
        help="TF-IDF weighs words by importance; BoW uses raw counts"
    )
    use_bow = feature_method == "Bag-of-Words"

    max_features = st.sidebar.slider("Max Features", 500, 5000, 2000, step=500)

    test_size = st.sidebar.slider("Test Set Size (%)", 10, 40, 20) / 100

    models_to_train = st.sidebar.multiselect(
        "Models to Train",
        ["Logistic Regression", "SVM", "Random Forest"],
        default=["Logistic Regression", "SVM", "Random Forest"]
    )

    st.sidebar.markdown("---")

    train_clicked = st.sidebar.button("TRAIN MODELS", type="primary", use_container_width=True)

    if not train_clicked:
        st.info("Configure model settings in the sidebar and click **TRAIN MODELS** to begin training.")
        st.subheader("MODEL INFORMATION")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            **LOGISTIC REGRESSION**
            - Baseline classifier, simple and interpretable
            - Penalty: L2, Solver: liblinear
            - Good for high-dimensional sparse data
            """)
        with col2:
            st.markdown("""
            **SUPPORT VECTOR MACHINE (SVM)**
            - Finds optimal separating hyperplane
            - Kernel: RBF, C: 1.0, gamma: scale
            - Effective for text classification
            """)
        with col3:
            st.markdown("""
            **RANDOM FOREST**
            - Ensemble of decision trees
            - n_estimators: 100, max_depth: 10
            - Robust to overfitting, captures non-linear patterns
            """)

    if train_clicked:
        if not models_to_train:
            st.error("Please select at least one model to train.")
            st.stop()

        progress_bar = st.progress(0)
        status_text = st.empty()

        # Split data
        status_text.text("Splitting train/test data...")
        X = df["clean_text"]
        y = df["is_depression"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        progress_bar.progress(10)

        # Feature extraction
        status_text.text(f"Extracting features using {feature_method}...")
        if use_bow:
            vectorizer = CountVectorizer(max_features=max_features, stop_words="english")
        else:
            vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")

        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)
        vocab_size = X_train_vec.shape[1]
        progress_bar.progress(25)

        results = []
        confusion_matrices = {}
        models = {}
        n_models = len(models_to_train)

        for idx, model_name in enumerate(models_to_train):
            status_text.text(f"Training {model_name}...")
            if model_name == "Logistic Regression":
                model = LogisticRegression(C=1.0, penalty="l2", solver="liblinear", max_iter=1000, random_state=42)
            elif model_name == "SVM":
                model = SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=42)
            elif model_name == "Random Forest":
                model = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=5, random_state=42, n_jobs=-1)

            model.fit(X_train_vec, y_train)
            y_pred = model.predict(X_test_vec)

            # Cross-validation
            cv_scores = cross_val_score(model, X_train_vec, y_train, cv=5, scoring="f1")

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, model.predict_proba(X_test_vec)[:, 1])

            results.append({
                "Model": model_name,
                "Accuracy": f"{acc:.4f}",
                "Precision": f"{prec:.4f}",
                "Recall": f"{rec:.4f}",
                "F1-Score": f"{f1:.4f}",
                "ROC-AUC": f"{roc_auc:.4f}",
                "CV F1 (mean)": f"{cv_scores.mean():.4f}"
            })
            confusion_matrices[model_name] = confusion_matrix(y_test, y_pred)
            models[model_name] = model

            progress_bar.progress(25 + int(65 * (idx + 1) / n_models))

        progress_bar.progress(100)
        status_text.text("Training Complete!")
        st.success("ALL MODELS TRAINED SUCCESSFULLY!")

        # Results Table
        st.subheader("MODEL PERFORMANCE COMPARISON")
        results_df = pd.DataFrame(results)
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        # Visualization
        st.subheader("PERFORMANCE METRICS COMPARISON")
        metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        plot_df = results_df.melt(id_vars=["Model"], value_vars=metrics_to_plot,
                                  var_name="Metric", value_name="Score")
        plot_df["Score"] = plot_df["Score"].astype(float)
        fig = px.bar(
            plot_df, x="Metric", y="Score", color="Model",
            barmode="group", text_auto=".3f",
            color_discrete_sequence=["#2d6a9f", "#d43f3a", "#2ca02c"],
            height=450
        )
        fig.update_layout(yaxis_range=[0, 1.05], margin=dict(t=20, b=0, l=0, r=0))
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

        # Confusion Matrices
        st.subheader("CONFUSION MATRICES")
        cm_cols = st.columns(len(confusion_matrices))
        for i, (name, cm) in enumerate(confusion_matrices.items()):
            with cm_cols[i]:
                fig, ax = plt.subplots(figsize=(4, 3))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                            xticklabels=["Non-Depressed", "Depressed"],
                            yticklabels=["Non-Depressed", "Depressed"])
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                ax.set_title(f"{name}", fontsize=11)
                st.pyplot(fig, use_container_width=True)

        # ROC Curves
        st.subheader("ROC CURVES")
        fig_roc = go.Figure()
        for model_name in models_to_train:
            model = models[model_name]
            y_proba = model.predict_proba(X_test_vec)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{model_name} (AUC = {roc_auc:.3f})", line=dict(width=2)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="gray", width=1)))
        fig_roc.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            legend=dict(x=0.6, y=0.1),
            height=400,
            margin=dict(t=20, b=0, l=0, r=0)
        )
        st.plotly_chart(fig_roc, use_container_width=True)

        # Classification Reports
        st.subheader("DETAILED CLASSIFICATION REPORTS")
        report_tabs = st.tabs(models_to_train)
        for i, model_name in enumerate(models_to_train):
            with report_tabs[i]:
                y_pred = models[model_name].predict(X_test_vec)
                report = classification_report(y_test, y_pred, target_names=["Non-Depressed", "Depressed"], output_dict=True)
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df.style.format("{:.4f}", subset=pd.IndexSlice[:, ["precision", "recall", "f1-score"]]), use_container_width=True)

        # Best Model Summary
        best_model_row = results_df.loc[results_df["F1-Score"].astype(float).idxmax()]
        best_model_name = best_model_row["Model"]
        best_f1 = best_model_row["F1-Score"]
        st.subheader(f"BEST MODEL: {best_model_name.upper()} (F1-SCORE: {best_f1})")

    else:
        st.subheader("QUICK DATA OVERVIEW")
        fig = px.histogram(
            df, x=df["clean_text"].str.len(), color="is_depression",
            color_discrete_sequence=["#6baed6", "#d43f3a"],
            labels={"x": "Text Length (characters)", "is_depression": "Class"},
            title="Text Length Distribution by Class"
        )
        fig.update_layout(height=350, margin=dict(t=30, b=0, l=0, r=0))
        fig.update_xaxes(range=[0, 2000])
        st.plotly_chart(fig, use_container_width=True)

# ────────────────────────────────────────────
# PAGE 5: PREDICT DEPRESSION
# ────────────────────────────────────────────
elif menu == "Predict Depression":
    st.markdown('<div class="main-header"><h1>PREDICT DEPRESSION</h1><p>Enter text to analyze for depression indicators</p></div>', unsafe_allow_html=True)

    @st.cache_resource
    def train_best_model():
        X = df["clean_text"]
        y = df["is_depression"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        vectorizer = TfidfVectorizer(max_features=2000, stop_words="english")
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)
        model = LogisticRegression(C=1.0, penalty="l2", solver="liblinear", max_iter=1000, random_state=42)
        model.fit(X_train_vec, y_train)
        return vectorizer, model, X_test, y_test, X_test_vec

    with st.spinner("Loading pre-trained model..."):
        vectorizer, model, X_test, y_test, X_test_vec = train_best_model()

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### ENTER YOUR TEXT BELOW")
        input_text = st.text_area(
            "Text to analyze",
            placeholder="Type or paste a Reddit post or written text here...",
            height=180,
            label_visibility="collapsed"
        )

        sample_options = {
            "Select a sample...": "",
            "I feel like giving up. Nothing matters anymore and I can't find joy in anything I used to love.": "Depressed",
            "Had a great day at the park with friends! The weather was perfect and we had so much fun playing frisbee.": "Non-Depressed",
            "I can't sleep at night, my mind keeps racing with negative thoughts. I feel so alone even when I'm surrounded by people.": "Depressed",
            "Just finished my final exams! Feeling relieved and proud of all the hard work I put in this semester.": "Non-Depressed",
            "Every morning I wake up and wish I hadn't. The emptiness is overwhelming and I don't see the point anymore.": "Depressed"
        }
        sample_choice = st.selectbox("Or choose a sample:", list(sample_options.keys()))

        if sample_choice and sample_choice != "Select a sample...":
            input_text = sample_choice

        analyze_btn = st.button("ANALYZE", type="primary", use_container_width=True)

    with col2:
        st.markdown("### HOW IT WORKS")
        st.markdown("""
        1. Enter text in the box
        2. Click **Analyze**
        3. The model processes the text through:
           - TF-IDF feature extraction
           - Logistic Regression classifier
        4. Results show:
           - Prediction (Depressed / Non-Depressed)
           - Confidence probability
        """)
        st.info("**DISCLAIMER:** This tool is for research purposes only and should NOT be used as a clinical diagnostic tool.")

    if analyze_btn and input_text:
        processed = preprocess_text(input_text)
        input_vec = vectorizer.transform([processed])
        prediction = model.predict(input_vec)[0]
        proba = model.predict_proba(input_vec)[0]
        confidence = max(proba)

        st.markdown("---")
        st.subheader("ANALYSIS RESULTS")

        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            if prediction == 1:
                st.markdown(
                    '<div class="metric-card" style="border-left-color: #d43f3a;">'
                    '<div class="value" style="color: #d43f3a;">Depressed</div>'
                    '<div class="label">Prediction</div></div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="metric-card" style="border-left-color: #2ca02c;">'
                    '<div class="value" style="color: #2ca02c;">Non-Depressed</div>'
                    '<div class="label">Prediction</div></div>',
                    unsafe_allow_html=True
                )

        with res_col2:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="value">{confidence:.1%}</div>'
                f'<div class="label">Confidence</div></div>',
                unsafe_allow_html=True
            )

        with res_col3:
            label = "Depressed" if prediction == 1 else "Non-Depressed"
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="value">{label}</div>'
                f'<div class="label">Most Likely Class</div></div>',
                unsafe_allow_html=True
            )

        st.markdown("#### CONFIDENCE DISTRIBUTION")
        proba_df = pd.DataFrame({
            "Class": ["Non-Depressed", "Depressed"],
            "Probability": proba
        })
        fig = px.bar(
            proba_df, x="Class", y="Probability", text_auto=".1%",
            color="Class",
            color_discrete_sequence=["#6baed6", "#d43f3a"],
            height=300
        )
        fig.update_layout(yaxis_range=[0, 1], showlegend=False, margin=dict(t=10, b=0, l=0, r=0))
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### WHAT DOES THIS MEAN?")
        if prediction == 1:
            st.warning(
                "The model detected language patterns commonly associated with depression. "
                "This analysis is based on linguistic markers and should not be considered a medical diagnosis. "
                "If you or someone you know is struggling, please reach out to a mental health professional."
            )
        else:
            st.success(
                "The model did not detect significant language patterns associated with depression "
                "in the provided text. Remember that mental health is complex and this analysis "
                "is for research purposes only."
            )

        st.markdown("---")
        st.markdown("#### SUPPORT RESOURCES")
        support_col1, support_col2 = st.columns(2)
        with support_col1:
            st.markdown("""
            - **National Suicide Prevention Lifeline:** 988
            - **Crisis Text Line:** Text HOME to 741741
            - **SAMHSA Helpline:** 1-800-662-4357
            """)
        with support_col2:
            st.markdown("""
            - **NAMI Helpline:** 1-800-950-6264
            - **International Association for Suicide Prevention:**
              [https://www.iasp.info/resources/Crisis_Centres/](https://www.iasp.info/resources/Crisis_Centres/)
            """)

    elif analyze_btn and not input_text:
        st.error("Please enter some text to analyze.")
