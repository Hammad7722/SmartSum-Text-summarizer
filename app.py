"""
Text Summarizer Web Application
Built with Streamlit - Provides a professional UI for text summarization
using TF-IDF and TextRank algorithms.
"""

import streamlit as st
import time
from pathlib import Path
from typing import Tuple
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import custom modules
from utils.preprocess import TextPreprocessor
from utils.feature_extraction import FeatureExtractor
from utils.summarizer import TFIDFSummarizer, TextRankSummarizer, HybridSummarizer
from utils.evaluation import SummaryEvaluator, EvaluationReporter, RougeMetrics

# Configure Streamlit
st.set_page_config(
    page_title="SmartSum",
    page_icon="🧠📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
    <style>
    :root {
        --primary-color: #7c3aed;
        --primary-dark: #6d28d9;
        --secondary-color: #f59e0b;
        --success-color: #059669;
        --warning-color: #d97706;
        --error-color: #dc2626;
        --background: #ffffff;
        --surface: #ffffff;
        --surface-elevated: #f8f9fa;
        --text-primary: #000000;
        --text-secondary: #333333;
        --border: #cccccc;
        --shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }

    /* Global styles */
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    /* Main container */
    .main {
        background: linear-gradient(135deg, var(--background) 0%, #f8f9fa 100%);
        min-height: 100vh;
    }

    /* Headers */
    h1 {
        color: #000000;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0.5rem;
        text-align: center;
    }

    h2 {
        color: var(--text-primary);
        font-weight: 700;
        font-size: 1.5rem;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid var(--primary-color);
        display: inline-block;
    }

    h3 {
        color: var(--text-primary);
        font-weight: 600;
        font-size: 1.25rem;
        margin: 1.5rem 0 0.75rem 0;
    }

    /* Cards and containers */
    .card {
        background: var(--surface);
        border-radius: 16px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: var(--shadow);
        border: 1px solid var(--border);
        transition: all 0.3s ease;
    }

    .card:hover {
        transform: translateY(-2px);
        box-shadow: var(--shadow-lg);
    }

    .metric-card {
        background: linear-gradient(135deg, var(--surface) 0%, var(--surface-elevated) 100%);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        box-shadow: var(--shadow);
        border-left: 4px solid var(--primary-color);
        transition: all 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-1px);
        box-shadow: var(--shadow-lg);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, var(--primary-color), var(--primary-dark));
        color: white;
        font-weight: 600;
        border-radius: 12px;
        border: none;
        padding: 0.75rem 1.5rem;
        transition: all 0.3s ease;
        box-shadow: var(--shadow);
        font-size: 1rem;
        min-height: 48px;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, var(--primary-dark), #5b21b6);
        transform: translateY(-2px);
        box-shadow: var(--shadow-lg);
    }

    .stButton > button:active {
        transform: translateY(0);
    }

    /* Download buttons */
    .stDownloadButton > button {
        background: linear-gradient(135deg, var(--success-color), #059669);
        border-radius: 12px;
        font-weight: 600;
        padding: 0.75rem 1.5rem;
        transition: all 0.3s ease;
        box-shadow: var(--shadow);
    }

    .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #047857, #065f46);
        transform: translateY(-2px);
        box-shadow: var(--shadow-lg);
    }

    /* Text areas */
    .stTextArea textarea {
        border-radius: 12px;
        border: 2px solid var(--border);
        padding: 1rem;
        font-size: 1rem;
        line-height: 1.6;
        transition: all 0.3s ease;
        background: var(--surface);
    }

    .stTextArea textarea:focus {
        border-color: var(--primary-color);
        box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.1);
    }

    /* Select boxes and inputs */
    .stSelectbox select, .stNumberInput input, .stSlider input {
        border-radius: 8px;
        border: 2px solid var(--border);
        padding: 0.5rem;
        transition: all 0.3s ease;
    }

    .stSelectbox select:focus, .stNumberInput input:focus, .stSlider input:focus {
        border-color: var(--primary-color);
        box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.1);
    }

    /* Radio buttons */
    .stRadio label {
        font-weight: 500;
        color: var(--text-primary);
        margin-bottom: 0.5rem;
    }

    /* Sidebar */
    .sidebar .sidebar-content {
        background: var(--surface);
        padding: 2rem 1rem;
        border-radius: 0 16px 16px 0;
        box-shadow: var(--shadow);
    }

    /* File uploader */
    .stFileUploader {
        border-radius: 12px;
        border: 2px dashed var(--border);
        padding: 2rem;
        text-align: center;
        transition: all 0.3s ease;
        background: var(--surface-elevated);
    }

    .stFileUploader:hover {
        border-color: var(--primary-color);
        background: var(--surface);
    }

    /* Metrics */
    .metric-container {
        display: flex;
        align-items: center;
        gap: 1rem;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: var(--primary-color);
    }

    .metric-label {
        font-size: 0.875rem;
        color: var(--text-secondary);
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Progress bars */
    .stProgress > div > div {
        background: linear-gradient(90deg, var(--primary-color), var(--secondary-color));
        border-radius: 10px;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background: var(--surface-elevated);
        border-radius: 8px;
        padding: 1rem;
        font-weight: 600;
        color: var(--text-primary);
        border: 1px solid var(--border);
        transition: all 0.3s ease;
    }

    .streamlit-expanderHeader:hover {
        background: var(--surface);
        box-shadow: var(--shadow);
    }

    /* Success/Error messages */
    .stSuccess, .stError, .stInfo, .stWarning {
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
        border: none;
        box-shadow: var(--shadow);
    }

    .stSuccess {
        background: linear-gradient(135deg, #dcfce7, #bbf7d0);
        border-left: 4px solid var(--success-color);
    }

    .stError {
        background: linear-gradient(135deg, #fef2f2, #fecaca);
        border-left: 4px solid var(--error-color);
    }

    .stInfo {
        background: linear-gradient(135deg, #eff6ff, #dbeafe);
        border-left: 4px solid var(--primary-color);
    }

    .stWarning {
        background: linear-gradient(135deg, #fffbeb, #fef3c7);
        border-left: 4px solid var(--warning-color);
    }

    /* Columns */
    .element-container {
        margin-bottom: 1rem;
    }

    /* Custom animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .fade-in {
        animation: fadeIn 0.5s ease-out;
    }

    /* Responsive design */
    @media (max-width: 768px) {
        .main {
            padding: 1rem;
        }

        h1 {
            font-size: 2rem;
        }

        .card {
            padding: 1rem;
        }

        .metric-card {
            padding: 1rem;
        }
    }

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: var(--background);
    }

    ::-webkit-scrollbar-thumb {
        background: var(--primary-color);
        border-radius: 4px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: var(--primary-dark);
    }
    </style>
""", unsafe_allow_html=True)


def load_sample_articles() -> dict:
    """Load sample articles for demonstration."""
    sample_articles = {
        "Sample 1: AI Technology": """
            Artificial Intelligence (AI) is revolutionizing the way we work and live. 
            Machine learning, a subset of AI, has become increasingly important in recent years. 
            Deep learning algorithms have shown remarkable success in image recognition and natural language processing. 
            Companies like Google, Microsoft, and Amazon are investing heavily in AI research and development. 
            The healthcare industry is using AI to diagnose diseases more accurately. 
            Financial institutions are leveraging AI for fraud detection and risk assessment. 
            However, concerns about job displacement and ethical implications remain. 
            Governments around the world are developing AI regulations to ensure responsible development. 
            The future of AI will depend on striking a balance between innovation and ethics.
        """,
        "Sample 2: Climate Change": """
            Climate change is one of the most pressing challenges of our time. 
            Rising global temperatures are causing unprecedented weather patterns. 
            Melting ice caps are leading to rising sea levels that threaten coastal communities. 
            Renewable energy sources like solar and wind power are becoming more cost-effective. 
            Carbon dioxide emissions from fossil fuels are a major contributor to climate change. 
            Deforestation reduces the planet's capacity to absorb greenhouse gases. 
            International agreements like the Paris Climate Accord aim to limit global warming. 
            Individuals, businesses, and governments all have a role to play in combating climate change. 
            Transitioning to a sustainable economy is essential for our future.
        """,
        "Sample 3: Space Exploration": """
            Space exploration has captivated humanity for centuries. 
            The launch of the first satellite by the Soviet Union marked the beginning of the space age. 
            NASA's Apollo program successfully put humans on the moon in 1969. 
            The International Space Station represents a remarkable feat of international cooperation. 
            SpaceX has revolutionized space travel with reusable rockets. 
            Mars exploration missions are bringing us closer to understanding our solar system. 
            Private companies are now competing to make space tourism a reality. 
            The discovery of exoplanets has expanded our understanding of the universe. 
            Future space missions will focus on establishing permanent settlements beyond Earth.
        """
    }
    return sample_articles



@st.cache_resource
def initialize_summarizers():
    """Initialize summarizers (cached)."""
    return {
        'tfidf': TFIDFSummarizer(),
        'textrank': TextRankSummarizer(),
        'hybrid': HybridSummarizer()
    }


def display_header():
    """Display application header."""
    # Hero section with gradient background
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        padding: 3rem 2rem;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    ">
        <h1 style="margin: 0; font-size: 3.5rem; font-weight: 800;">🧠 SmartSum</h1>
        <p style="font-size: 1.2rem; margin: 1rem 0 0 0; opacity: 0.9;">
            Intelligent Text Summarization Powered by Advanced NLP
        </p>
        <div style="display: flex; justify-content: center; gap: 2rem; margin-top: 2rem; flex-wrap: wrap;">
            <div style="background: rgba(255,255,255,0.2); padding: 0.5rem 1rem; border-radius: 20px; backdrop-filter: blur(10px);">
                <strong>TF-IDF</strong>
            </div>
            <div style="background: rgba(255,255,255,0.2); padding: 0.5rem 1rem; border-radius: 20px; backdrop-filter: blur(10px);">
                <strong>TextRank</strong>
            </div>
            <div style="background: rgba(255,255,255,0.2); padding: 0.5rem 1rem; border-radius: 20px; backdrop-filter: blur(10px);">
                <strong>Hybrid</strong>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Version info in a subtle card
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 1.5rem; font-weight: 700; color: var(--primary-color);">v1.0</div>
            <div style="color: var(--text-secondary); font-size: 0.875rem;">Version</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 1.5rem; font-weight: 700; color: var(--primary-color);">Python NLP</div>
            <div style="color: var(--text-secondary); font-size: 0.875rem;">Technology</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 1.5rem; font-weight: 700; color: var(--primary-color);">3 Models</div>
            <div style="color: var(--text-secondary); font-size: 0.875rem;">Algorithms</div>
        </div>
        """, unsafe_allow_html=True)


def get_input_text() -> str:
    """Get input text from user."""
    st.markdown("""
    <div class="card">
        <h3 style="color: var(--text-primary); margin-top: 0;">📥 Input Text</h3>
        <p style="color: var(--text-secondary); margin-bottom: 1rem;">
            Choose how you'd like to provide the text for summarization
        </p>
    </div>
    """, unsafe_allow_html=True)

    input_method = st.radio(
        "Choose input method:",
        ["📝 Paste Text", "📤 Upload File", "🔗 Load Sample"],
        horizontal=True,
        help="Select your preferred way to input text"
    )

    text = ""

    if input_method == "📝 Paste Text":
        st.markdown("#### 📝 Enter Your Text")
        text = st.text_area(
            "Paste your article or document here:",
            height=250,
            placeholder="Paste your text here... The more content you provide, the better the summary will be!",
            help="Copy and paste any text you want to summarize"
        )

    elif input_method == "📤 Upload File":
        st.markdown("#### 📤 Upload Text File")
        uploaded_file = st.file_uploader(
            "Choose a .txt file:",
            type=['txt'],
            help="Upload a plain text file for summarization"
        )
        if uploaded_file:
            text = uploaded_file.read().decode('utf-8')
            st.success(f"✅ Successfully loaded: **{uploaded_file.name}** ({len(text)} characters)")

    elif input_method == "🔗 Load Sample":
        st.markdown("#### 🔗 Sample Articles")
        samples = load_sample_articles()
        selected_sample = st.selectbox(
            "Select a sample article:",
            list(samples.keys()),
            help="Choose from pre-loaded sample articles to test the summarizer"
        )
        text = samples[selected_sample]
        st.info(f"📖 Loaded sample: **{selected_sample}**")

    # Show text preview if available
    if text.strip():
        with st.expander("👀 Text Preview", expanded=False):
            st.text_area(
                "Preview",
                text[:500] + "..." if len(text) > 500 else text,
                height=150,
                disabled=True,
                label_visibility="collapsed"
            )

    return text


def display_text_analysis(text: str):
    """Display text statistics."""
    if not text:
        return

    preprocessor = TextPreprocessor()
    processed = preprocessor.preprocess_document(text)

    st.markdown("### 📊 Text Analysis")

    # Create attractive metric cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📄</div>
            <div class="metric-value">{processed['num_sentences']}</div>
            <div class="metric-label">Sentences</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📝</div>
            <div class="metric-value">{processed['num_words']}</div>
            <div class="metric-label">Words</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        avg_sent_len = processed['num_words'] / max(processed['num_sentences'], 1)
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📏</div>
            <div class="metric-value">{avg_sent_len:.1f}</div>
            <div class="metric-label">Avg Sentence Length</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🏷️</div>
            <div class="metric-value">{len(processed['named_entities'])}</div>
            <div class="metric-label">Named Entities</div>
        </div>
        """, unsafe_allow_html=True)


def display_summarization_controls() -> Tuple[str, int, float]:
    """Display summarization controls in sidebar."""
    st.sidebar.markdown("""
    <div style="
        background: linear-gradient(135deg, var(--primary-color), var(--primary-dark));
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        text-align: center;
    ">
        <h3 style="margin: 0; font-size: 1.25rem;">⚙️ Summarization Settings</h3>
    </div>
    """, unsafe_allow_html=True)

    # Algorithm selection with icons
    st.sidebar.markdown("#### 🤖 Choose Algorithm")
    algorithm_options = {
        "TF-IDF": "🔍 Fast keyword-based extraction",
        "TextRank": "🕸️ Graph-based semantic analysis",
        "Hybrid": "⚖️ Balanced TF-IDF + TextRank"
    }

    algorithm = st.sidebar.selectbox(
        "Algorithm:",
        list(algorithm_options.keys()),
        format_func=lambda x: f"{x} - {algorithm_options[x]}",
        help="Select the summarization algorithm to use"
    )

    st.sidebar.markdown("---")

    # Summary size controls
    st.sidebar.markdown("#### 📏 Summary Size")
    control_type = st.sidebar.radio(
        "Control Method:",
        ["By Percentage", "By Number"],
        help="Choose how to specify summary length"
    )

    if control_type == "By Percentage":
        ratio = st.sidebar.slider(
            "Summary Percentage:",
            min_value=10,
            max_value=80,
            value=30,
            step=5,
            help="Percentage of original text to include in summary"
        ) / 100.0
        num_sentences = None

        st.sidebar.info(f"📊 Will extract ~{ratio:.0%} of the original text")

    else:
        num_sentences = st.sidebar.number_input(
            "Number of Sentences:",
            min_value=1,
            max_value=20,
            value=3,
            help="Exact number of sentences in summary"
        )
        ratio = None

        st.sidebar.info(f"📄 Will generate exactly {num_sentences} sentences")

    return algorithm, num_sentences, ratio


def generate_summary(text: str, algorithm: str, num_sentences: int = None, 
                    ratio: float = None) -> dict:
    """Generate summary using specified algorithm."""
    summarizers = initialize_summarizers()
    
    start_time = time.time()
    
    if algorithm == "TF-IDF":
        result = summarizers['tfidf'].summarize(
            text,
            num_sentences=num_sentences,
            ratio=ratio
        )
    elif algorithm == "TextRank":
        result = summarizers['textrank'].summarize(
            text,
            num_sentences=num_sentences,
            ratio=ratio
        )
    else:  # Hybrid
        result = summarizers['hybrid'].summarize(
            text,
            num_sentences=num_sentences,
            ratio=ratio
        )
    
    execution_time = time.time() - start_time
    
    return {
        'summary': result,
        'execution_time': execution_time
    }


def highlight_summary(text: str, summary_indices: list) -> str:
    """Create highlighted version of original text with summary sentences."""
    preprocessor = TextPreprocessor()
    sentences = preprocessor.sentence_tokenize(text)
    
    highlighted = []
    for idx, sentence in enumerate(sentences):
        if idx in summary_indices:
            highlighted.append(f"<mark style='background-color: #fff59d'>{sentence}</mark>")
        else:
            highlighted.append(sentence)
    
    return " ".join(highlighted)


def display_results(text: str, summary_result: dict, algorithm: str):
    """Display summarization results."""
    st.markdown("### 📊 Summarization Results")

    summary = summary_result['summary'].summary
    execution_time = summary_result['execution_time']

    # Algorithm and metrics in attractive cards
    st.markdown('<div class="card fade-in">', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">🔧</div>
            <div style="font-size: 1.25rem; font-weight: 700; color: var(--primary-color);">{algorithm}</div>
            <div style="color: var(--text-secondary); font-size: 0.875rem;">Algorithm</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">⚡</div>
            <div style="font-size: 1.25rem; font-weight: 700; color: var(--success-color);">{execution_time:.2f}s</div>
            <div style="color: var(--text-secondary); font-size: 0.875rem;">Execution Time</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        compression = summary_result['summary'].compression_ratio
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">📉</div>
            <div style="font-size: 1.25rem; font-weight: 700; color: var(--warning-color);">{compression:.1%}</div>
            <div style="color: var(--text-secondary); font-size: 0.875rem;">Compression</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">📄</div>
            <div style="font-size: 1.25rem; font-weight: 700; color: var(--secondary-color);">{summary_result['summary'].num_sentences_summary}/{summary_result['summary'].num_sentences_original}</div>
            <div style="color: var(--text-secondary); font-size: 0.875rem;">Sentences</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Display summaries side by side in attractive containers
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="card">
            <h3 style="color: var(--text-primary); margin-top: 0;">📖 Original Text</h3>
        </div>
        """, unsafe_allow_html=True)
        st.text_area(
            "Original",
            text,
            height=350,
            disabled=True,
            label_visibility="collapsed"
        )

    with col2:
        st.markdown("""
        <div class="card">
            <h3 style="color: var(--text-primary); margin-top: 0;">✨ Generated Summary</h3>
        </div>
        """, unsafe_allow_html=True)
        st.text_area(
            "Summary",
            summary,
            height=350,
            disabled=True,
            label_visibility="collapsed"
        )

    # Download buttons in an attractive container
    st.markdown("---")
    st.markdown("""
    <div class="card" style="background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);">
        <h3 style="color: var(--text-primary); margin-top: 0; text-align: center;">📥 Download Options</h3>
        <p style="text-align: center; color: var(--text-secondary); margin-bottom: 1rem;">
            Export your summary in different formats
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 3])

    with col1:
        st.download_button(
            label="📥 Download Summary",
            data=summary,
            file_name="summary.txt",
            mime="text/plain",
            use_container_width=True
        )

    with col2:
        report = f"""
TEXT SUMMARIZATION REPORT
========================

ALGORITHM: {algorithm}
EXECUTION TIME: {execution_time:.4f} seconds
COMPRESSION RATIO: {summary_result['summary'].compression_ratio:.2%}
SENTENCES: {summary_result['summary'].num_sentences_summary}/{summary_result['summary'].num_sentences_original}

ORIGINAL TEXT:
{text}

GENERATED SUMMARY:
{summary}

SELECTED SENTENCES: {summary_result['summary'].selected_indices}
"""
        st.download_button(
            label="📥 Download Full Report",
            data=report,
            file_name="summarization_report.txt",
            mime="text/plain",
            use_container_width=True
        )


def display_evaluation(text: str, summary_text: str, num_sentences: int):
    """Display evaluation metrics."""
    st.markdown("### 📈 Evaluation Metrics")

    evaluator = SummaryEvaluator()
    metrics = evaluator.get_full_evaluation(
        text,
        summary_text,
        num_original_sentences=len(TextPreprocessor().sentence_tokenize(text)),
        num_summary_sentences=num_sentences
    )

    # Display key metrics in attractive cards
    st.markdown('<div class="card fade-in">', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">🔤</div>
            <div style="font-size: 1.5rem; font-weight: 700; color: var(--primary-color);">{metrics['lexical_overlap']:.1%}</div>
            <div style="color: var(--text-secondary); font-size: 0.875rem;">Lexical Overlap</div>
            <div style="color: var(--text-secondary); font-size: 0.75rem; margin-top: 0.25rem;">Word overlap between texts</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">🧠</div>
            <div style="font-size: 1.5rem; font-weight: 700; color: var(--success-color);">{metrics['semantic_density_summary']:.1%}</div>
            <div style="color: var(--text-secondary); font-size: 0.875rem;">Semantic Density</div>
            <div style="color: var(--text-secondary); font-size: 0.75rem; margin-top: 0.25rem;">Meaningful content ratio</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">📚</div>
            <div style="font-size: 1.5rem; font-weight: 700; color: var(--secondary-color);">{metrics['fluency_score']:.1%}</div>
            <div style="color: var(--text-secondary); font-size: 0.875rem;">Fluency Score</div>
            <div style="color: var(--text-secondary); font-size: 0.75rem; margin-top: 0.25rem;">Text readability estimate</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Display detailed report in an expandable section
    with st.expander("📊 Detailed Metrics Report", expanded=False):
        st.markdown("""
        <div class="card" style="background: var(--surface-elevated);">
        """, unsafe_allow_html=True)
        report = EvaluationReporter.format_metrics(metrics)
        st.code(report, language="text")
        st.markdown('</div>', unsafe_allow_html=True)


def main():
    """Main application function."""
    display_header()

    # Get input text
    text = get_input_text()

    if text.strip():
        # Display text analysis
        st.markdown("---")
        display_text_analysis(text)

        st.markdown("---")

        # Get summarization settings
        algorithm, num_sentences, ratio = display_summarization_controls()

        # Generate summary button with attractive styling
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            generate_button = st.button(
                "🚀 Generate Summary",
                use_container_width=True,
                help="Click to generate your text summary using the selected algorithm"
            )

        if generate_button:
            with st.spinner("🤖 Analyzing text and generating summary..."):
                result = generate_summary(text, algorithm, num_sentences, ratio)

                if result['summary'].summary:
                    st.success("✅ Summary generated successfully!")

                    # Display results
                    st.markdown("---")
                    display_results(text, result, algorithm)

                    # Display evaluation
                    st.markdown("---")
                    display_evaluation(
                        text,
                        result['summary'].summary,
                        result['summary'].num_sentences_summary
                    )

                    # Comparison feature in an attractive container
                    st.markdown("---")
                    with st.expander("🔄 Compare Algorithms", expanded=False):
                        st.markdown("""
                        <div class="card" style="background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);">
                            <h4 style="color: var(--text-primary); margin-top: 0;">🤖 Algorithm Comparison</h4>
                            <p style="color: var(--text-secondary); margin-bottom: 1rem;">
                                Generate summaries using different algorithms to compare results
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

                        col1, col2, col3 = st.columns(3)

                        if col1.button("🔍 TF-IDF", use_container_width=True, help="Generate summary using TF-IDF algorithm"):
                            with st.spinner("Generating TF-IDF summary..."):
                                tfidf_result = generate_summary(text, "TF-IDF", num_sentences, ratio)
                                st.markdown("**TF-IDF Summary:**")
                                st.write(tfidf_result['summary'].summary)

                        if col2.button("🕸️ TextRank", use_container_width=True, help="Generate summary using TextRank algorithm"):
                            with st.spinner("Generating TextRank summary..."):
                                tr_result = generate_summary(text, "TextRank", num_sentences, ratio)
                                st.markdown("**TextRank Summary:**")
                                st.write(tr_result['summary'].summary)

                        if col3.button("⚖️ Hybrid", use_container_width=True, help="Generate summary using Hybrid algorithm"):
                            with st.spinner("Generating Hybrid summary..."):
                                hybrid_result = generate_summary(text, "Hybrid", num_sentences, ratio)
                                st.markdown("**Hybrid Summary:**")
                                st.write(hybrid_result['summary'].summary)
                else:
                    st.error("❌ Failed to generate summary. Please try again.")
    else:
        # Welcome message for new users
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #e0f2fe 0%, #b3e5fc 100%); text-align: center;">
            <div style="font-size: 4rem; margin-bottom: 1rem;">👋</div>
            <h3 style="color: var(--text-primary); margin-bottom: 1rem;">Welcome to SmartSum!</h3>
            <p style="color: var(--text-secondary); font-size: 1.1rem; margin-bottom: 2rem;">
                Get started by entering some text above. Our AI-powered summarizer will extract the most important information for you.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Show info about the app
        with st.expander("ℹ️ How to Use SmartSum", expanded=True):
            st.markdown("""
            <div class="card">
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1rem;">
                    <div style="text-align: center;">
                        <div style="font-size: 2rem; margin-bottom: 0.5rem;">📝</div>
                        <h4 style="margin: 0.5rem 0;">1. Input Text</h4>
                        <p style="color: var(--text-secondary); margin: 0;">Paste text, upload files, or use samples</p>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 2rem; margin-bottom: 0.5rem;">⚙️</div>
                        <h4 style="margin: 0.5rem 0;">2. Configure</h4>
                        <p style="color: var(--text-secondary); margin: 0;">Choose algorithm and summary length</p>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 2rem; margin-bottom: 0.5rem;">🚀</div>
                        <h4 style="margin: 0.5rem 0;">3. Generate</h4>
                        <p style="color: var(--text-secondary); margin: 0;">Click to create your summary</p>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 2rem; margin-bottom: 0.5rem;">📥</div>
                        <h4 style="margin: 0.5rem 0;">4. Download</h4>
                        <p style="color: var(--text-secondary); margin: 0;">Export summary or full report</p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with st.expander("📚 About the Algorithms", expanded=False):
            st.markdown("""
            <div class="card">
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1.5rem;">
                    <div>
                        <h4 style="color: var(--primary-color); margin-top: 0;">🔍 TF-IDF (Term Frequency-Inverse Document Frequency)</h4>
                        <ul style="color: var(--text-secondary); margin: 0.5rem 0;">
                            <li>Scores sentences based on word importance</li>
                            <li>Fast and efficient algorithm</li>
                            <li>Works well for keyword-focused summaries</li>
                            <li>Best for technical or formal documents</li>
                        </ul>
                    </div>
                    <div>
                        <h4 style="color: var(--success-color); margin-top: 0;">🕸️ TextRank</h4>
                        <ul style="color: var(--text-secondary); margin: 0.5rem 0;">
                            <li>Uses graph-based approach</li>
                            <li>Builds similarity graph between sentences</li>
                            <li>Better at capturing semantic relationships</li>
                            <li>Ideal for narrative or story-like content</li>
                        </ul>
                    </div>
                    <div>
                        <h4 style="color: var(--secondary-color); margin-top: 0;">⚖️ Hybrid</h4>
                        <ul style="color: var(--text-secondary); margin: 0.5rem 0;">
                            <li>Combines TF-IDF and TextRank</li>
                            <li>Weighted average of both approaches</li>
                            <li>Provides balanced results</li>
                            <li>Recommended for most use cases</li>
                        </ul>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with st.expander("📚 About the Algorithms"):
            st.markdown("""
            ### TF-IDF (Term Frequency-Inverse Document Frequency)
            - Scores sentences based on word importance
            - Fast and efficient
            - Works well for keyword-focused summaries
            
            ### TextRank
            - Uses graph-based approach
            - Builds similarity graph between sentences
            - Better at capturing semantic relationships
            
            ### Hybrid
            - Combines TF-IDF and TextRank
            - Weighted average of both approaches
            - Often provides balanced results
            """)


if __name__ == "__main__":
    main()