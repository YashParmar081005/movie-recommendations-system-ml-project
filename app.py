import streamlit as st
import pandas as pd
import ast
import pickle
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.porter import PorterStemmer

# Page configuration (collapse sidebar by default)
st.set_page_config(
    page_title="Movie Recommender System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Full CSS: animations kept, sidebar hidden ---
st.markdown("""
    <style>
    /* Main gradient animation (kept) */
    .main {
        background: linear-gradient(-45deg, #ee7752, #e73c7e, #23a6d5, #23d5ab);
        background-size: 400% 400%;
        animation: gradient 15s ease infinite;
    }
    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Fade animations */
    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }

    /* Slide card animation */
    @keyframes slideUp {
        from { opacity: 0; transform: translateY(30px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Pulse animation */
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.02); }
    }

    /* Hide the entire sidebar visually */
    [data-testid="stSidebar"] {
        display: none !important;
    }

    /* Hide default Streamlit menu & footer */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* Custom title styling */
    .custom-title {
        text-align: center;
        color: white;
        font-size: 4rem;
        font-weight: 900;
        text-shadow: 0 0 20px rgba(0,0,0,0.5);
        margin-bottom: 0.5rem;
        animation: fadeInDown 1s ease-in;
    }

    .custom-subtitle {
        text-align: center;
        color: rgba(255,255,255,0.9);
        font-size: 1.5rem;
        margin-bottom: 2rem;
        animation: fadeIn 1.5s ease-in;
    }

    /* Movie card styling (kept) */
    .movie-card {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 30px;
        margin: 15px 0;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        border: 1px solid rgba(255, 255, 255, 0.18);
        transition: all 0.3s ease;
        animation: slideUp 0.6s ease-out;
        position: relative;
        overflow: hidden;
        color: white;
    }

    .movie-card::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(
            45deg,
            transparent,
            rgba(255, 255, 255, 0.1),
            transparent
        );
        transform: rotate(45deg);
        transition: all 0.5s;
    }

    .movie-card:hover::before {
        left: 100%;
    }

    .movie-card:hover {
        transform: translateY(-10px);
        box-shadow: 0 15px 40px 0 rgba(31, 38, 135, 0.5);
    }

    .movie-number {
        font-size: 4rem;
        font-weight: 900;
        color: rgba(255, 255, 255, 0.3);
        position: absolute;
        top: 10px;
        right: 20px;
        z-index: 0;
    }

    .movie-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: white;
        margin-top: 20px;
        position: relative;
        z-index: 1;
        text-shadow: 0 2px 10px rgba(0,0,0,0.3);
    }

    .movie-icon {
        font-size: 3rem;
        margin-bottom: 10px;
    }

    /* Selected movie display */
    .selected-movie-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        padding: 40px;
        text-align: center;
        box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        margin: 30px 0;
        animation: pulse 2s infinite;
    }

    .selected-movie-text {
        color: white;
        font-size: 2.5rem;
        font-weight: 800;
        text-shadow: 0 2px 10px rgba(0,0,0,0.3);
    }

    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 50px;
        padding: 15px 40px;
        font-size: 1.2rem;
        font-weight: 700;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }

    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }

    /* Info box and stat cards */
    .info-box {
        background: rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 20px;
        margin: 20px 0;
        border: 1px solid rgba(255,255,255,0.3);
        color: white;
    }

    .stat-card {
        background: rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.3);
        color: white;
    }

    .stat-number {
        font-size: 2.5rem;
        font-weight: 900;
        color: white;
    }

    .stat-label {
        font-size: 1rem;
        color: rgba(255,255,255,0.8);
        margin-top: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------
# Load and preprocess data
# -------------------------
@st.cache_resource(show_spinner=False)
def load_and_process_data():
    # If pickles exist, load them
    if os.path.exists('movies_dict.pkl') and os.path.exists('similarity.pkl'):
        movies_dict = pickle.load(open('movies_dict.pkl', 'rb'))
        similarity = pickle.load(open('similarity.pkl', 'rb'))
        movies_df = pd.DataFrame(movies_dict)
        return movies_df, similarity

    # Otherwise, build from CSVs
    movies = pd.read_csv('tmdb_5000_movies.csv')
    credits = pd.read_csv('tmdb_5000_credits.csv')

    # Merge datasets on title
    movies = movies.merge(credits, on='title')
    movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    movies.dropna(inplace=True)

    # Helper converters
    def convert(obj):
        L = []
        for i in ast.literal_eval(obj):
            L.append(i.get('name'))
        return L

    def convert3(obj):
        L = []
        counter = 0
        for i in ast.literal_eval(obj):
            if counter != 3:
                L.append(i.get('name'))
                counter += 1
            else:
                break
        return L

    def fetch_director(obj):
        L = []
        for i in ast.literal_eval(obj):
            if i.get('job') == 'Director':
                L.append(i.get('name'))
                break
        return L

    movies['genres'] = movies['genres'].apply(convert)
    movies['keywords'] = movies['keywords'].apply(convert)
    movies['cast'] = movies['cast'].apply(convert3)
    movies['crew'] = movies['crew'].apply(fetch_director)
    movies['overview'] = movies['overview'].apply(lambda x: x.split())

    # Remove spaces in token names (so 'Tom Hanks' -> 'TomHanks' for tokenization)
    movies['genres'] = movies['genres'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['keywords'] = movies['keywords'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['cast'] = movies['cast'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['crew'] = movies['crew'].apply(lambda x: [i.replace(" ", "") for i in x])

    # Create tags for content-based filtering
    movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

    new_df = movies[['movie_id', 'title', 'tags']].copy()
    new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))
    new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())

    # Stemming
    ps = PorterStemmer()
    def stem(text):
        y = []
        for i in text.split():
            y.append(ps.stem(i))
        return " ".join(y)

    new_df['tags'] = new_df['tags'].apply(stem)

    # Create similarity matrix
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(new_df['tags']).toarray()
    similarity = cosine_similarity(vectors)

    # Save for faster subsequent loads
    pickle.dump(new_df.to_dict(), open('movies_dict.pkl', 'wb'))
    pickle.dump(similarity, open('similarity.pkl', 'wb'))

    return new_df, similarity

# -------------------------
# Recommendation function
# -------------------------
def recommend(movie, df, similarity):
    try:
        movie_index = df[df['title'] == movie].index[0]
        distances = similarity[movie_index]
        movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

        recommended_movies = []
        recommended_scores = []
        for i in movies_list:
            recommended_movies.append(df.iloc[i[0]].title)
            recommended_scores.append(round(i[1] * 100, 1))
        return recommended_movies, recommended_scores
    except IndexError:
        return [], []
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return [], []

# Movie icons for fun
movie_icons = ['🎬', '🎥', '🎞️', '📽️', '🎭']

# -------------------------
# Main app
# -------------------------
def main():
    # Header with custom styling
    st.markdown('<h1 class="custom-title">🎬 Movie Recommender</h1>', unsafe_allow_html=True)
    st.markdown('<p class="custom-subtitle">✨ Discover Your Next Favorite Film with AI ✨</p>', unsafe_allow_html=True)

    # Load data
    with st.spinner('🎬 Loading movie database...'):
        movies_df, similarity_matrix = load_and_process_data()

    # Main content area (sidebar is hidden via CSS above)
    st.markdown("<br>", unsafe_allow_html=True)

    # Movie selection: ensure only movie title strings are provided
    col1, col2 = st.columns([4, 1])
    with col1:
        movie_list = sorted(movies_df['title'].astype(str).unique().tolist())
        selected_movie = st.selectbox(
            "🔍 Search or Select Movie:",
            options=movie_list,
            index=0,
            help="Start typing to search through movie names"
        )

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        # use_container_width is supported in many Streamlit versions; if your version complains, remove it.
        recommend_button = st.button("✨ Get Recommendations", use_container_width=True)

    # When user requests recommendations
    if selected_movie and recommend_button:
        st.markdown(f"""
            <div class="selected-movie-box">
                <div>🎯 You Selected</div>
                <div class="selected-movie-text">{selected_movie}</div>
            </div>
        """, unsafe_allow_html=True)

        recommended_movies, scores = recommend(selected_movie, movies_df, similarity_matrix)

        if recommended_movies:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<h2 style='text-align: center; color: white; text-shadow: 0 2px 10px rgba(0,0,0,0.3);'>🌟 Top 5 Recommendations For You</h2>", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            # Display recommendations as animated cards
            for idx, (movie, score) in enumerate(zip(recommended_movies, scores)):
                st.markdown(f"""
                    <div class="movie-card" style="animation-delay: {idx * 0.1}s;">
                        <div class="movie-number">#{idx + 1}</div>
                        <div class="movie-icon">{movie_icons[idx]}</div>
                        <div class="movie-title">{movie}</div>
                        <div style="color: rgba(255,255,255,0.8); margin-top: 10px; font-size: 1rem;">
                            Match Score: <strong style="color: #FFD700;">{score}%</strong>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.error("❌ Sorry, couldn't find recommendations for this movie.")

    else:
        # Intro / Welcome block (animated)
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("""
            <div class="info-box">
                <h2 style="color: white; text-align: center;">👋 Welcome to the Movie Recommender!</h2>
                <p style="color: rgba(255,255,255,0.9); text-align: center; font-size: 1.2rem; margin-top: 20px;">
                    Select a movie from the dropdown above and click "Get Recommendations" to discover similar films you'll love!
                </p>
            </div>
        """, unsafe_allow_html=True)

        # Fun facts area (animated cards)
        st.markdown("<br>", unsafe_allow_html=True)
        fcol1, fcol2, fcol3 = st.columns(3)
        with fcol1:
            st.markdown("""
                <div class="stat-card">
                    <div class="movie-icon">🎯</div>
                    <div style="color: white; margin-top: 10px;">
                        <strong>Accurate</strong><br>
                        Content-based filtering
                    </div>
                </div>
            """, unsafe_allow_html=True)
        with fcol2:
            st.markdown("""
                <div class="stat-card">
                    <div class="movie-icon">⚡</div>
                    <div style="color: white; margin-top: 10px;">
                        <strong>Fast</strong><br>
                        Instant recommendations
                    </div>
                </div>
            """, unsafe_allow_html=True)
        with fcol3:
            st.markdown(f"""
                <div class="stat-card">
                    <div class="movie-icon">🎬</div>
                    <div style="color: white; margin-top: 10px;">
                        <strong>Diverse</strong><br>
                        {len(movies_df)}+ movies database
                    </div>
                </div>
            """, unsafe_allow_html=True)

    # Footer
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
        <div style="text-align: center; color: rgba(255,255,255,0.7); padding: 20px;">
            <p>Powered by Machine Learning 🤖 | Content-Based Filtering 📊 | Made with ❤️ using Streamlit</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
