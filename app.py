import streamlit as st
import pages.convolution_tools as conv_tools
import pages.matrix_tools as matrix_tools
import pages.team as team

# --- Session State for Language & Theme ---
if "lang" not in st.session_state:
    st.session_state.lang = "ID"

if "theme" not in st.session_state:
    st.session_state.theme = "Light"


# --- Theme Styling ---
def apply_theme():
    if st.session_state.theme == "Light":
        style = """
        <style>
        body { background-color: #fff7fb; }
        section.main > div.block-container { padding-top: 1rem; }
        h1, h2, h3 { color: #b02a5a; font-weight: 800; }
        .stButton>button { background-color: #ff4dab; color: white; border-radius: 10px; }
        [data-testid="stSidebar"] { background-color: #ffeaf3; }
        .stAlert { background-color: #fff0f6; border-left: 5px solid #ff4dab; }
        </style>
        """
    else:  # Dark theme
        style = """
        <style>
        body { background-color: #1e1e1e; color: #ffffff; }
        h1, h2, h3 { color: #ff92c2; }
        [data-testid="stSidebar"] { background-color: #2c2c2c; color:white; }
        .stButton>button { background-color: #ff4dab; color: white; border-radius: 10px; }
        .stAlert { background-color: #333; border-left: 5px solid #ff4dab; color:white; }
        </style>
        """
    st.markdown(style, unsafe_allow_html=True)


apply_theme()

# --- TOP BAR Settings ---
with st.sidebar:
    st.subheader("⚙️ Settings")

    st.session_state.lang = st.selectbox("Language:", ["ID", "EN"])
    st.session_state.theme = st.selectbox("Theme:", ["Light", "Dark"])

# --- Translations ---
TEXT = {
    "ID": {
        "title": "💗 Image Processing & Matrix Tools — Final Project",
        "welcome": "Selamat datang! Gunakan sidebar untuk berpindah halaman.",
        "desc": """
        Aplikasi ini:
        - berjalan tanpa OpenCV (kompatibel Streamlit Cloud)  
        - punya fitur background removal  
        - mendukung custom kernel, cartoon, histogram, pixel inspector, dll.
        """,
        "menu": ["🏠 Home", "🖼️ Convolution / Image Tools", "📐 Matrix Tools", "👥 Team Members"],
        "error_conv": "Terjadi error di Convolution Tools: ",
        "error_matrix": "Terjadi error di Matrix Tools: ",
    },
    "EN": {
        "title": "💗 Image Processing & Matrix Tools — Final Project",
        "welcome": "Welcome! Use the sidebar to navigate the pages.",
        "desc": """
        This app:
        - runs without OpenCV (Streamlit Cloud compatible)  
        - includes background removal  
        - supports custom kernels, cartoon effects, histogram, pixel inspector, etc.
        """,
        "menu": ["🏠 Home", "🖼️ Convolution / Image Tools", "📐 Matrix Tools", "👥 Team Members"],
        "error_conv": "Error in Convolution Tools: ",
        "error_matrix": "Error in Matrix Tools: ",
    }
}

T = TEXT[st.session_state.lang]

# --- Sidebar Navigation ---
choice = st.sidebar.selectbox("Go to:", T["menu"])

# --- Pages ---
if choice == "🏠 Home":
    st.markdown(f"<h1>{T['title']}</h1>", unsafe_allow_html=True)
    st.write(T["welcome"])
    st.write(T["desc"])
    st.info("Tip: Upload image in Convolution Tools page to try all features ✨")

elif choice == "🖼️ Convolution / Image Tools":
    try:
        conv_tools.run()
    except Exception as e:
        st.error(T["error_conv"] + str(e))

elif choice == "📐 Matrix Tools":
    try:
        matrix_tools.run()
    except Exception as e:
        st.error(T["error_matrix"] + str(e))

elif choice == "👥 Team Members":
    try:
        team.run()
    except Exception as e:
        st.error("Error in Team Page: " + str(e))

# --- Footer ---
st.markdown("---")
st.markdown(
    "<small style='color:#6b6b6b'>Made with 💗 — Good luck with your final project!</small>",
    unsafe_allow_html=True
)
