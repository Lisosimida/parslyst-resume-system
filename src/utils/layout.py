import streamlit as st
import base64

def set_background_color(hex_color="#0d3f4c"):
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {hex_color};
            }}
        </style>
        """,
        unsafe_allow_html=True
    )

def load_logo(path="src/assets/transParslyst.png", width=150):
    # Check if file exists to prevent error if path is wrong
    try:
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode()
        st.markdown(
            f"""
            <div style="text-align: left; margin-top:-5rem; margin-bottom: -3rem;">
                <img src="data:image/png;base64,{data}" width="{width}">
            </div>
            """,
            unsafe_allow_html=True
        )
    except FileNotFoundError:
        st.warning(f"Logo not found at {path}")

def set_sidebar_style():
    st.markdown("""
        <style>
        [data-testid="stSidebar"] {
            background-color: #0b3642;
            color: white;
        }
        [data-testid="stSidebar"] * {
            color: white !important;
        }
        /* Selected menu item (active) */
        [data-testid="stSidebar"] .css-1v0mbdj:hover,
        [data-testid="stSidebar"] .css-1v0mbdj:focus,
        [data-testid="stSidebar"] .css-1v0mbdj:active {
            background-color: #145364;
            color: white;
        }
        </style>
    """, unsafe_allow_html=True)

    
def set_custom_style():
    """
    Applies custom CSS for headers, text colors, and hiding elements.
    """
    st.markdown("""
        <style>
        /* --- MAIN TEXT COLORS --- */
        
        /* Headers (h1 to h6) -> White */
        h1, h2, h3, h4, h5, h6 {
            color: #FFFFFF !important;
        }

        /* General Text, Paragraphs, Lists -> Light Gray */
        p, li, div, span {
            color: #E0E0E0 !important;
        }

        /* Streamlit specific: File Uploader Label */
        [data-testid="stFileUploader"] label {
            color: #FFFFFF !important;
            font-size: 1.1rem;
        }
        
        /* Streamlit specific: File Uploader Drag & Drop Text */
        [data-testid="stFileUploader"] .st-emotion-cache-1gulkj5 {
            color: #E0E0E0 !important;
        }
        
        /* Success/Info/Warning Text inside boxes */
        .stAlert div {
            color: inherit !important; /* Let alert boxes keep their own text color logic or force white */
        }

        /* --- LAYOUT HACKS --- */
        
        /* Hide the "app" label in the sidebar only */
        [data-testid="stSidebarNav"] > ul > li:first-child {
            display: none;
        }
                
        /* Header (Deploy button bar) background */
        [data-testid="stHeader"] {
            background-color: #092c36;
        }

        /* Remove top padding */
        .block-container {
            padding-top: 2rem;
        }
        </style>
    """, unsafe_allow_html=True)