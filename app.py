import re
import streamlit as st
import fitz
from keybert import KeyBERT
from textblob import TextBlob

# -------------------------
# PAGE CONFIG
# -------------------------

st.set_page_config(
    page_title="AI Text Summarization Studio",
    page_icon="🧠",
    layout="wide"
)

# -------------------------
# CUSTOM CSS
# -------------------------

st.markdown("""
<style>

.main {
    padding:20px;
}

.stButton>button{
    width:100%;
    background:#4CAF50;
    color:white;
    border-radius:10px;
    height:3em;
}

.summary-box{
    padding:20px;
    border-radius:10px;
    background:#f5f5f5;
}

</style>
""", unsafe_allow_html=True)

# -------------------------
# TITLE
# -------------------------

st.title("🧠 AI Text Summarization Studio")
st.caption("Powered by Hugging Face Transformers")

# -------------------------
# LOCAL SUMMARY UTILS
# -------------------------

def summarize_text(text, summary_type):
    def split_sentences(value):
        return [s.strip() for s in re.split(r'(?<=[.!?])\s+', value.strip()) if s.strip()]

    def tokenize(value):
        return [word.lower() for word in re.findall(r"\b[a-zA-Z]+\b", value)]

    sentences = split_sentences(text)

    if not sentences:
        return ""

    stopwords = {
        'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has',
        'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the', 'to', 'was',
        'were', 'will', 'with', 'this', 'these', 'those', 'but', 'or', 'so',
        'if', 'them', 'they', 'their', 'our', 'we', 'you', 'your', 'i', 'me',
        'was', 'had', 'have', 'been', 'being', 'which', 'who', 'whom', 'what',
        'when', 'where', 'why', 'how'
    }

    words = [token for token in tokenize(text) if token not in stopwords]
    word_freq = {}
    for token in words:
        word_freq[token] = word_freq.get(token, 0) + 1

    if not word_freq:
        return sentences[0]

    sentence_scores = []
    for sentence in sentences:
        score = sum(
            word_freq.get(token, 0)
            for token in tokenize(sentence)
            if token not in stopwords
        )
        sentence_scores.append((sentence, score))

    if summary_type == "Short":
        top_n = 1
    elif summary_type == "Medium":
        top_n = 2
    else:
        top_n = min(3, len(sentences))

    top_sentences = sorted(sentence_scores, key=lambda item: item[1], reverse=True)[:top_n]
    top_sentences = sorted(top_sentences, key=lambda item: text.find(item[0]))

    return " ".join([item[0] for item in top_sentences]).strip()

# -------------------------
# SIDEBAR
# -------------------------

st.sidebar.header("Settings")

summary_type = st.sidebar.selectbox(
    "Summary Length",
    [
        "Short",
        "Medium",
        "Detailed"
    ]
)

uploaded_file = st.sidebar.file_uploader(
    "Upload TXT/PDF",
    type=["txt","pdf"]
)

# -------------------------
# TEXT INPUT
# -------------------------

text = ""

if uploaded_file:

    if uploaded_file.name.endswith(".txt"):
        text = uploaded_file.read().decode()

    elif uploaded_file.name.endswith(".pdf"):

        pdf = fitz.open(
            stream=uploaded_file.read(),
            filetype="pdf"
        )

        for page in pdf:
            text += page.get_text()

else:

    text = st.text_area(
        "Paste Article",
        height=300
    )

# -------------------------
# GENERATE
# -------------------------

if st.button("Generate Summary"):

    if not text:

        st.error(
            "Please provide article text."
        )

    else:

        with st.spinner(
            "Analyzing Article..."
        ):

            result = summarize_text(text, summary_type)

            # Summary

            st.subheader(
                "Generated Summary"
            )

            st.success(result)

            # Metrics

            col1,col2,col3 = st.columns(3)

            with col1:
                st.metric(
                    "Original Words",
                    len(text.split())
                )

            with col2:
                st.metric(
                    "Summary Words",
                    len(result.split())
                )

            with col3:
                reduction = round(
                    (
                        1-
                        len(result.split())
                        /
                        len(text.split())
                    )*100
                )

                st.metric(
                    "Reduction %",
                    str(reduction)+"%"
                )

            # Keywords

            st.subheader(
                "Keywords"
            )

            kw_model = KeyBERT()

            keywords = kw_model.extract_keywords(
                text,
                top_n=5
            )

            for word,_ in keywords:
                st.write("•",word)

            # Sentiment

            st.subheader(
                "Sentiment Analysis"
            )

            sentiment = TextBlob(
                text
            ).sentiment.polarity

            if sentiment > 0:
                st.success(
                    "Positive"
                )

            elif sentiment < 0:
                st.error(
                    "Negative"
                )

            else:
                st.info(
                    "Neutral"
                )

            # Download

            st.download_button(
                label="Download Summary",
                data=result,
                file_name="summary.txt"
            )