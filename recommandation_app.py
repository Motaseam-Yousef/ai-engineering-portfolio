import streamlit as st
from models.preference_model import get_movies_by_preferences
from models.similarity_model import get_similar_movies

st.set_page_config(
    page_title="Movie Recommendation System",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:opsz,wght@9..40,300;9..40,400;9..40,500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif !important; }

/* Background: deep charcoal, text: warm parchment (no harsh white) */
.stApp { background-color: #0F0E0D; color: #D4CABC; }
#MainMenu, header, footer, .stDeployButton { display: none !important; }
.block-container { padding: 2.5rem 3rem 3rem; max-width: 860px; }

/* Hero */
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem; font-weight: 400;
    color: #C8BFB0; line-height: 1.15; margin-bottom: 0.25rem;
}
.hero-title em { color: #C9A84C; font-style: italic; }
.hero-sub { font-size: 0.85rem; color: #6E6A64; font-weight: 300; margin-bottom: 1.75rem; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { background: transparent; border-bottom: 1px solid #2A2825; gap: 0; }
.stTabs [data-baseweb="tab"] {
    background: transparent; border: none; color: #6E6A64;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.82rem; font-weight: 400; letter-spacing: 0.03em; padding: 0.55rem 1.1rem;
}
.stTabs [aria-selected="true"] {
    background: transparent !important; color: #C9A84C !important;
    border-bottom: 2px solid #C9A84C !important;
}
.stTabs [data-baseweb="tab-highlight"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding: 1.25rem 0 0; }

/* All labels */
label, .stSlider label, .stNumberInput label, .stTextInput label {
    font-size: 0.68rem !important; font-weight: 500 !important;
    text-transform: uppercase !important; letter-spacing: 0.1em !important;
    color: #6E6A64 !important;
}

/* st.pills */
[data-testid="stPills"] { gap: 5px !important; flex-wrap: wrap !important; row-gap: 6px !important; }
[data-testid="stPills"] > label { display: none !important; }
[data-testid="stPillsButton"] {
    background: #1C1A18 !important;
    border: 1px solid #2E2B27 !important;
    border-radius: 20px !important;
    color: #6E6A64 !important;
    font-size: 0.68rem !important;
    font-family: 'DM Sans', sans-serif !important;
    padding: 3px 10px !important;
    white-space: nowrap !important;
    min-height: unset !important;
    line-height: 1.5 !important;
    letter-spacing: 0.02em !important;
    transition: all 0.15s !important;
}
[data-testid="stPillsButton"]:hover {
    border-color: #C9A84C !important; color: #C9A84C !important; background: #1E1B13 !important;
}
[data-testid="stPillsButton"][aria-selected="true"] {
    background: #1E1B13 !important; border-color: #C9A84C !important; color: #C9A84C !important;
}

/* Text input */
.stTextInput input {
    background-color: #1C1A18 !important; border: 1px solid #2E2B27 !important;
    border-radius: 6px !important; color: #C8BFB0 !important;
    font-size: 0.88rem !important; font-family: 'DM Sans', sans-serif !important;
}
.stTextInput input:focus { border-color: #C9A84C !important; box-shadow: none !important; }
.stTextInput input::placeholder { color: #3E3C39 !important; }

/* Slider */
.stSlider [data-baseweb="thumb"] { background: #C9A84C !important; border: none !important; width: 16px !important; height: 16px !important; }
.stSlider [data-baseweb="track-background"] { background: #2A2825 !important; height: 3px !important; }
.stSlider [data-baseweb="track-fill"] { background: #C9A84C !important; height: 3px !important; }
.stSlider [data-testid="stThumbValue"] { color: #C9A84C !important; font-size: 0.95rem !important; font-weight: 500 !important; }
.stSlider [data-testid="stTickBar"] { display: none; }

/* Number input */
.stNumberInput input {
    background-color: #1C1A18 !important; border: 1px solid #2E2B27 !important;
    border-radius: 6px !important; color: #C8BFB0 !important;
    font-size: 0.88rem !important; font-family: 'DM Sans', sans-serif !important;
}
.stNumberInput input:focus { border-color: #C9A84C !important; box-shadow: none !important; }
.stNumberInput button { background: #1C1A18 !important; border: 1px solid #2E2B27 !important; color: #6E6A64 !important; }
.stNumberInput button:hover { border-color: #C9A84C !important; color: #C9A84C !important; }

/* Kill ALL white button backgrounds globally */
button, .stButton > button,
[data-testid="baseButton-secondary"],
[data-testid="baseButton-primary"],
[data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-primary"] {
    background-color: #1C1A18 !important;
    border: 1px solid #2E2B27 !important;
    color: #6E6A64 !important;
    font-family: 'DM Sans', sans-serif !important;
}
button:hover, .stButton > button:hover,
[data-testid="baseButton-secondary"]:hover,
[data-testid="baseButton-primary"]:hover,
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
    background-color: #1E1B13 !important;
    border-color: #C9A84C !important;
    color: #C9A84C !important;
}
button:active, .stButton > button:active,
[data-testid="baseButton-secondary"]:active,
[data-testid="baseButton-primary"]:active,
[data-testid="stBaseButton-secondary"]:active,
[data-testid="stBaseButton-primary"]:active {
    background-color: #252010 !important;
    border-color: #C9A84C !important;
    color: #C9A84C !important;
}
button:focus, .stButton > button:focus,
[data-testid="baseButton-secondary"]:focus,
[data-testid="baseButton-primary"]:focus {
    box-shadow: none !important;
    outline: none !important;
}

/* Search button override — gold fill */
.search-btn > div > button,
.search-btn [data-testid="baseButton-secondary"],
.search-btn [data-testid="baseButton-primary"],
.search-btn [data-testid="stBaseButton-secondary"],
.search-btn [data-testid="stBaseButton-primary"] {
    background-color: #C9A84C !important;
    border: none !important;
    border-radius: 6px !important;
    color: #0F0E0D !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    padding: 0.6rem 1.5rem !important;
    width: 100% !important;
}
.search-btn > div > button:hover,
.search-btn [data-testid="baseButton-secondary"]:hover,
.search-btn [data-testid="stBaseButton-secondary"]:hover {
    background-color: #B8973E !important;
    border: none !important;
    color: #0F0E0D !important;
}

/* Dataframe */
.stDataFrame { border: 1px solid #2A2825 !important; border-radius: 8px !important; overflow: hidden; }
.stDataFrame [data-testid="stDataFrameResizable"] { background: #161513 !important; }
.stDataFrame th {
    background: #1C1A18 !important; color: #6E6A64 !important;
    font-size: 0.68rem !important; font-weight: 500 !important;
    text-transform: uppercase !important; letter-spacing: 0.08em !important;
    border-bottom: 1px solid #2A2825 !important;
}
.stDataFrame td { color: #C8BFB0 !important; font-size: 0.84rem !important; border-color: #2A2825 !important; }

/* Alerts */
.stAlert {
    background: #1C1A18 !important; border: 1px solid #2A2825 !important;
    border-radius: 6px !important; color: #6E6A64 !important; font-size: 0.84rem !important;
}

/* Spinner text */
.stSpinner p { color: #6E6A64 !important; }

.section-rule { border: none; border-top: 1px solid #2A2825; margin: 1rem 0; }

.result-badge {
    display: inline-block; background: #1E1B13; border: 1px solid #3A3420;
    color: #C9A84C; border-radius: 20px; font-size: 0.72rem; font-weight: 500;
    padding: 3px 12px; margin-bottom: 0.75rem;
}
</style>
""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-title">Find your next<br><em>great film</em></div>
<div class="hero-sub">Discover movies by genre preferences, or find titles similar to ones you love</div>
""", unsafe_allow_html=True)

GENRES = [
    "(no genres listed)",
    "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
    "Horror", "IMAX", "Musical", "Mystery", "Romance",
    "Sci-Fi", "Thriller", "War", "Western",
]

tab1, tab2 = st.tabs(["By preferences", "By movie title"])

# ── Tab 1 ─────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

    st.markdown(
        '<p style="font-size:10px;font-weight:500;text-transform:uppercase;'
        'letter-spacing:.1em;color:#6E6A64;margin:0 0 8px">Quick-select genres</p>',
        unsafe_allow_html=True
    )

    selected_genres = st.pills(
        label="genres",
        options=GENRES,
        selection_mode="multi",
        default=None,
        key="genre_pills",
    )

    genre_pills_str = ", ".join(selected_genres) if selected_genres else ""

    user_genres_text = st.text_input(
        "Or type genres manually",
        value=genre_pills_str,
        placeholder="romance, comedy, thriller…"
    )

    genres_final = user_genres_text.strip() or genre_pills_str

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns([3, 1.5, 1.5])
    with col_a:
        min_rating = st.slider("Minimum rating", min_value=0.0, max_value=5.0, value=2.5, step=0.1, format="%.1f")
    with col_b:
        overlap = st.number_input("Genre overlap", min_value=1, max_value=10, value=2, step=1)
    with col_c:
        top_n = st.number_input("Results", min_value=1, max_value=100, value=10, step=1)

    st.markdown('<div class="search-btn">', unsafe_allow_html=True)
    search_pref = st.button("Search movies", key="search_pref", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if search_pref:
        if not genres_final:
            st.warning("Please select or type at least one genre.")
        else:
            with st.spinner("Searching…"):
                result = get_movies_by_preferences(
                    user_genres_text=genres_final,
                    min_rating=min_rating,
                    overlap=overlap,
                    top_n=top_n
                )
            if result.empty:
                st.warning("No movies found. Try broadening your criteria.")
            else:
                st.markdown(f'<div class="result-badge">{len(result)} movies found</div>', unsafe_allow_html=True)
                st.dataframe(result, use_container_width=True, hide_index=True)

# ── Tab 2 ─────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

    title = st.text_input("Movie title", placeholder="Toy Story (1995)")

    col_d, col_e = st.columns([1.5, 1.5])
    with col_d:
        overlap_title = st.number_input("Genre overlap", min_value=1, max_value=10, value=2, step=1, key="title_overlap")
    with col_e:
        top_n_title = st.number_input("Results", min_value=1, max_value=100, value=10, step=1, key="title_top_n")

    st.markdown('<div class="search-btn">', unsafe_allow_html=True)
    search_title = st.button("Find similar movies", key="search_title", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if search_title:
        if not title.strip():
            st.warning("Please enter a movie title.")
        else:
            with st.spinner("Finding similar titles…"):
                result = get_similar_movies(title=title, overlap=overlap_title, top_n=top_n_title)
            if isinstance(result, str):
                st.warning(result)
            elif result.empty:
                st.warning("No similar movies found.")
            else:
                st.markdown(f'<div class="result-badge">{len(result)} similar movies found</div>', unsafe_allow_html=True)
                st.dataframe(result, use_container_width=True, hide_index=True)