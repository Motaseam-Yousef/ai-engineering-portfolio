import streamlit as st
from utils.predict import predict, predict_batch

st.set_page_config(
    page_title="Sentiment Analyser",
    page_icon="🔍",
    layout="centered",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Sora', sans-serif;
    }

    .stApp {
        background: #f9fafb;
        color: #111827;
    }

    .hero {
        text-align: center;
        padding: 2.5rem 0 1rem;
    }

    .hero h1 {
        font-size: 2.6rem;
        font-weight: 700;
        letter-spacing: -1px;
        background: linear-gradient(135deg, #7c3aed, #2563eb, #10b981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }

    .hero p {
        color: #6b7280;
        font-size: 0.95rem;
        font-weight: 300;
    }

    .model-tag {
        display: inline-block;
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 999px;
        padding: 0.25rem 0.9rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #4f46e5;
        margin-bottom: 1.5rem;
    }

    textarea, .stTextArea textarea {
        background: #ffffff !important;
        border: 1px solid #e5e7eb !important;
        border-radius: 12px !important;
        color: #111827 !important;
        font-family: 'Sora', sans-serif !important;
        font-size: 0.95rem !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-family: 'Sora', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding: 0.55rem 1.8rem !important;
    }

    .stButton > button:hover {
        opacity: 0.85 !important;
    }

    .result-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 1.6rem 2rem;
        margin-top: 1.2rem;
    }

    .result-label {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }

    .result-label.positive {
        color: #059669;
    }

    .result-label.negative {
        color: #dc2626;
    }

    .result-confidence {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        color: #6b7280;
        margin-bottom: 1.2rem;
    }

    .stProgress > div > div {
        border-radius: 999px !important;
    }

    .batch-row {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 0.9rem 1.2rem;
        margin-bottom: 0.7rem;
    }

    .batch-text {
        font-size: 0.88rem;
        color: #6b7280;
        margin-bottom: 0.4rem;
        font-style: italic;
    }

    .batch-label {
        font-weight: 600;
        font-size: 0.95rem;
    }

    .badge-pos {
        color: #059669;
    }

    .badge-neg {
        color: #dc2626;
    }

    hr {
        border-color: #e5e7eb !important;
    }

    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e5e7eb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🔍 Sentiment Analyser</h1>
        <p>Powered by fine-tuned RoBERTa — trained on Amazon Reviews</p>
        <div class="model-tag">AnkitAI/reviews-roberta-base-sentiment-analysis</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### ⚙️ About the Model")
    st.markdown(
        """
        - **Base:** `cardiffnlp/twitter-roberta-base-sentiment-latest`
        - **Dataset:** Amazon Reviews
        - **Accuracy:** 97.19%
        - **F1 Score:** 97.19%
        - **Classes:** Positive · Negative
        - **License:** MIT
        """
    )

    st.markdown("---")

    st.markdown("### 📊 Training Stats")
    st.markdown(
        """
        | Metric | Value |
        |---|---|
        | Train Loss | 0.0858 |
        | Eval Loss | 0.1049 |
        | Precision | 97.9% |
        | Recall | 97.18% |
        """
    )

tab1, tab2 = st.tabs(["Single Review", "Batch Analysis"])

with tab1:
    st.markdown("#### Enter a review")

    user_input = st.text_area(
        label="",
        placeholder="e.g. The camera quality is stunning, best phone I've ever bought!",
        height=130,
        key="single_input",
        label_visibility="collapsed",
    )

    col1, col2 = st.columns([1, 4])

    with col1:
        run_btn = st.button("Analyse →", key="single_btn")

    if run_btn:
        text = user_input.strip()

        if not text:
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Analysing..."):
                result = predict(text)

            label_class = "positive" if result.label == "Positive" else "negative"

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label {label_class}">
                        {result.emoji} {result.label}
                    </div>
                    <div class="result-confidence">
                        Confidence: {result.confidence:.1%}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Probability breakdown**")

            col_pos, col_neg = st.columns(2)

            with col_pos:
                st.markdown(f"👍 Positive — `{result.positive_prob:.1%}`")
                st.progress(result.positive_prob)

            with col_neg:
                st.markdown(f"👎 Negative — `{result.negative_prob:.1%}`")
                st.progress(result.negative_prob)

with tab2:
    st.markdown("#### Enter multiple reviews (one per line)")

    batch_input = st.text_area(
        label="",
        placeholder="Great product!\\nWaste of money.\\nIt's fine, does the job.",
        height=200,
        label_visibility="collapsed",
        key="batch_input",
    )

    if st.button("Analyse All →", key="batch_btn"):
        lines = [
            line.strip()
            for line in batch_input.strip().splitlines()
            if line.strip()
        ]

        if not lines:
            st.warning("Please enter at least one review.")
        else:
            with st.spinner(f"Analysing {len(lines)} reviews..."):
                results = predict_batch(lines)

            pos_count = sum(1 for r in results if r.label == "Positive")
            neg_count = len(results) - pos_count

            m1, m2, m3 = st.columns(3)

            m1.metric("Total", len(results))
            m2.metric("👍 Positive", pos_count)
            m3.metric("👎 Negative", neg_count)

            st.markdown("---")

            for text, result in zip(lines, results):
                badge_class = "badge-pos" if result.label == "Positive" else "badge-neg"

                st.markdown(
                    f"""
                    <div class="batch-row">
                        <div class="batch-text">"{text}"</div>
                        <span class="batch-label {badge_class}">
                            {result.emoji} {result.label}
                        </span>
                        &nbsp;&nbsp;
                        <span style="font-size:0.8rem; color:#6b7280; font-family:'JetBrains Mono', monospace;">
                            {result.confidence:.1%} confidence
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )