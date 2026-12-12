import time
import html
import requests
import streamlit as st

from src.retrieval import TaxCodeRetriever
from src.rag import answer_question


# ============================================================
# CONFIGURATION
# ============================================================

QWEN_API_URL = (
    "https://ashot772--armenian-embed-qwen-generate.us-east.modal.run"
)

EMBED_API_URL = (
    "https://ashot772--armenian-embed-inference-embed.us-east.modal.run"
)

EXAMPLE_QUESTIONS = [
    "Ո՞վ է համարվում հարկ վճարող։",
    "Ի՞նչ է կարգավորում Հայաստանի Հանրապետության հարկային օրենսգիրքը։",
    "Ովքե՞ր են ակցիզային հարկ վճարողները։",
    "Ո՞վ է համարվում հարկային գործակալ։",
    "Ի՞նչ է հարկային իրավախախտումը։",
    "Ինչպե՞ս է որոշվում եկամտային հարկի հարկման օբյեկտը։",
    "Ովքե՞ր են բնապահպանական հարկ վճարողները։",
    "Ի՞նչ է հարկային վարչարարությունը։",
]


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="ArmenianEmbed | RAG Demo",
    page_icon="🇦🇲",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# CUSTOM DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(
            ellipse at top left,
            #172554 0%,
            #0b1120 45%,
            #080d18 100%
        );
    color: #e5e7eb;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

.hero {
    padding: 34px;
    border: 1px solid rgba(148,163,184,.18);
    border-radius: 20px;
    background: linear-gradient(
        120deg,
        rgba(30,41,75,.9),
        rgba(15,23,42,.85)
    );
    margin-bottom: 26px;
}

.logo {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 48px;
    height: 48px;
    border-radius: 14px;
    background: linear-gradient(145deg,#2563eb,#7c3aed);
    color: white;
    font-size: 26px;
    font-weight: 800;
    margin-right: 12px;
    vertical-align: middle;
}

.eyebrow {
    color: #93c5fd;
    font-size: 12px;
    font-weight: 750;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    color: #f8fafc;
    font-size: 38px;
    margin: 18px 0 10px 0;
    font-weight: 750;
}

.hero p {
    color: #cbd5e1;
    font-size: 16px;
    line-height: 1.75;
    max-width: 900px;
}

.model-card {
    background: rgba(15,23,42,.82);
    border: 1px solid rgba(148,163,184,.2);
    border-radius: 16px;
    padding: 22px;
    min-height: 155px;
}

.model-card h3 {
    color: #f8fafc;
    margin: 8px 0 10px 0;
}

.model-card p {
    color: #cbd5e1;
    font-size: 14px;
    line-height: 1.7;
}

.our-model {
    color: #a5b4fc;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.answer-card {
    background: rgba(15,23,42,.75);
    border: 1px solid rgba(148,163,184,.18);
    border-radius: 16px;
    padding: 20px;
    min-height: 120px;
    margin-bottom: 12px;
}

.answer-card h3 {
    color: #f8fafc;
    font-size: 19px;
}

.source {
    background: rgba(30,41,59,.7);
    border: 1px solid rgba(148,163,184,.14);
    border-radius: 10px;
    padding: 14px;
    margin: 9px 0;
}

.source-title {
    color: #e2e8f0;
    font-weight: 650;
}

.source-meta {
    color: #94a3b8;
    font-size: 12px;
    margin-top: 5px;
}

div.stButton > button {
    border-radius: 10px;
    border: 1px solid #475569;
    min-height: 43px;
    font-weight: 650;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg,#2563eb,#6d28d9);
    border: none;
    color: white;
}

div[data-testid="stMetric"] {
    background: rgba(30,41,59,.55);
    border: 1px solid rgba(148,163,184,.14);
    padding: 13px;
    border-radius: 12px;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] {
    background-color: rgba(15,23,42,.8);
}

hr {
    border-color: rgba(148,163,184,.2);
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================

st.html("""
<div class="hero">
    <div>
        <span class="logo">A</span>
        <span style="
            font-size:27px;
            font-weight:800;
            color:#f8fafc;
        ">ArmenianEmbed</span>
    </div>

    <div class="eyebrow" style="margin-top:25px;">
        OUR MODEL · ARMENIAN LANGUAGE AI
    </div>

    <h1>A Native Embedding Model for Armenian.</h1>

    <p>
        ArmenianEmbed is our own fine-tuned embedding model,
        developed to improve semantic understanding and information
        retrieval for Armenian text.

        This demo evaluates its retrieval capabilities on the
        Armenian Tax Code and compares its performance with a
        Qwen-only baseline.
    </p>
</div>
""")


# ============================================================
# MODEL EXPLANATION
# ============================================================

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="model-card">
        <div class="our-model">BASELINE</div>
        <h3>Qwen Only</h3>
        <p>
            Qwen generates an answer using its pretrained knowledge,
            without retrieving documents from the Armenian Tax Code.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="model-card">
        <div class="our-model">OUR MODEL · ARMENIANEMBED</div>
        <h3>Qwen + ArmenianEmbed</h3>
        <p>
            Our fine-tuned 768-dimensional embedding model retrieves
            relevant Armenian Tax Code passages.
            Qwen then generates an answer grounded in the retrieved context.
        </p>
    </div>
    """, unsafe_allow_html=True)


st.write("")


# ============================================================
# QUESTION INPUT
# ============================================================

st.markdown("### Ask the Armenian Tax Code")

st.caption(
    "Ask any question in Armenian or choose one of the example questions."
)

selected_example = st.selectbox(
    "Example questions",
    ["Write my own question"] + EXAMPLE_QUESTIONS,
)

default_question = (
    ""
    if selected_example == "Write my own question"
    else selected_example
)

question = st.text_area(
    "Your question",
    value=default_question,
    height=110,
    placeholder="Օրինակ՝ Ո՞վ է համարվում հարկ վճարող։",
    help="You can enter any question related to the Armenian Tax Code.",
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_retriever():
    return TaxCodeRetriever()


# ============================================================
# WARM-UP
# ============================================================

st.markdown("### Prepare the models")

warm_col, description_col = st.columns([1, 2])

with warm_col:
    warmup_clicked = st.button(
        "⚡ Warm up models",
        use_container_width=True,
    )

with description_col:
    st.caption(
        "Initialize both model endpoints before the live demonstration. "
        "Recommended shortly before presenting."
    )

if warmup_clicked:

    sample_question = (
        "Ի՞նչ է կարգավորում Հայաստանի Հանրապետության հարկային օրենսգիրքը։"
    )

    try:
        with st.spinner("Warming up ArmenianEmbed and Qwen..."):

            embed_response = requests.post(
                EMBED_API_URL,
                json={
                    "text": sample_question,
                    "mode": "query",
                },
                timeout=180,
            )
            embed_response.raise_for_status()

            qwen_response = requests.post(
                QWEN_API_URL,
                json={
                    "question": sample_question,
                    "context": "",
                },
                timeout=240,
            )
            qwen_response.raise_for_status()

        st.success("Both model endpoints are ready.")

    except Exception as e:
        st.error(f"Warm-up failed: {e}")


st.write("")


# ============================================================
# MODEL SELECTION
# ============================================================

st.markdown("### Choose a model")

model_choice = st.radio(
    "Select how you want to answer",
    [
        "Qwen Only",
        "Qwen + ArmenianEmbed",
        "Compare Both",
    ],
    horizontal=True,
)

button_labels = {
    "Qwen Only": "Run Qwen Only",
    "Qwen + ArmenianEmbed": "Run Qwen + ArmenianEmbed",
    "Compare Both": "Compare Both Models",
}

button_label = button_labels[model_choice]


# ============================================================
# MODEL EXECUTION
# ============================================================

if st.button(
    button_label,
    type="primary",
    use_container_width=True,
):

    if not question.strip():

        st.warning("Please enter a question first.")

    else:

        qwen_result = None
        rag_result = None

        qwen_time = None
        rag_time = None

        qwen_error = None
        rag_error = None

        # ----------------------------------------------------
        # QWEN ONLY
        # ----------------------------------------------------

        if model_choice in ["Qwen Only", "Compare Both"]:

            try:
                with st.spinner("Qwen is generating an answer..."):

                    start = time.perf_counter()

                    response = requests.post(
                        QWEN_API_URL,
                        json={
                            "question": question.strip(),
                            "context": "",
                        },
                        timeout=240,
                    )

                    response.raise_for_status()

                    qwen_result = response.json()

                    qwen_time = time.perf_counter() - start

                    if "answer" not in qwen_result:
                        raise RuntimeError(
                            f"Unexpected Qwen response: {qwen_result}"
                        )

            except Exception as e:
                qwen_error = str(e)

        # ----------------------------------------------------
        # QWEN + ARMENIANEMBED
        # ----------------------------------------------------

        if model_choice in [
            "Qwen + ArmenianEmbed",
            "Compare Both",
        ]:

            try:
                with st.spinner(
                    "ArmenianEmbed is retrieving documents. "
                    "Qwen is generating an answer..."
                ):

                    retriever = load_retriever()

                    start = time.perf_counter()

                    rag_result = answer_question(
                        retriever,
                        question.strip(),
                        top_k=5,
                    )

                    rag_time = time.perf_counter() - start

            except Exception as e:
                rag_error = str(e)

        # ----------------------------------------------------
        # RESULTS
        # ----------------------------------------------------

        st.markdown("---")
        st.markdown("## Results")

        if model_choice == "Compare Both":

            left, right = st.columns(2)

            with left:

                st.markdown("""
                <div class="answer-card">
                    <h3>Qwen Only</h3>
                    <div class="source-meta">
                        PRETRAINED KNOWLEDGE · NO RETRIEVAL
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if qwen_error:
                    st.error(f"Qwen failed: {qwen_error}")

                elif qwen_result:

                    st.markdown(
                        qwen_result.get("answer", "No answer returned.")
                    )

                    st.metric(
                        "Response time",
                        f"{qwen_time:.2f} sec",
                    )

            with right:

                st.markdown("""
                <div class="answer-card">
                    <h3>Qwen + ArmenianEmbed</h3>
                    <div class="source-meta">
                        OUR FINE-TUNED MODEL · RETRIEVAL-AUGMENTED
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if rag_error:
                    st.error(f"ArmenianEmbed RAG failed: {rag_error}")

                elif rag_result:

                    st.markdown(
                        rag_result.get("answer", "No answer returned.")
                    )

                    st.metric(
                        "Response time",
                        f"{rag_time:.2f} sec",
                    )

        elif model_choice == "Qwen Only":

            st.markdown("""
            <div class="answer-card">
                <h3>Qwen Only</h3>
                <div class="source-meta">
                    PRETRAINED KNOWLEDGE · NO RETRIEVAL
                </div>
            </div>
            """, unsafe_allow_html=True)

            if qwen_error:
                st.error(f"Qwen failed: {qwen_error}")

            elif qwen_result:

                st.markdown(
                    qwen_result.get("answer", "No answer returned.")
                )

                st.metric(
                    "Response time",
                    f"{qwen_time:.2f} sec",
                )

        else:

            st.markdown("""
            <div class="answer-card">
                <h3>Qwen + ArmenianEmbed</h3>
                <div class="source-meta">
                    OUR FINE-TUNED MODEL · RETRIEVAL-AUGMENTED
                </div>
            </div>
            """, unsafe_allow_html=True)

            if rag_error:
                st.error(f"ArmenianEmbed RAG failed: {rag_error}")

            elif rag_result:

                st.markdown(
                    rag_result.get("answer", "No answer returned.")
                )

                st.metric(
                    "Response time",
                    f"{rag_time:.2f} sec",
                )

        # ----------------------------------------------------
        # RETRIEVED SOURCES
        # ----------------------------------------------------

        if rag_result and rag_result.get("sources"):

            st.markdown("---")
            st.markdown("### Retrieved documents")

            st.caption(
                "These passages were retrieved by ArmenianEmbed "
                "and supplied to Qwen as context."
            )

            for source in rag_result["sources"]:

                article = html.escape(
                    str(source.get("article_number", "N/A"))
                )

                title = html.escape(
                    str(source.get("title", ""))
                )

                score = float(source.get("score", 0))

                doc_type = html.escape(
                    str(source.get("document_type", "article"))
                )

                st.markdown(
                    f"""
                    <div class="source">
                        <div class="source-title">
                            {doc_type.title()} {article} · {title}
                        </div>
                        <div class="source-meta">
                            Similarity score: {score:.4f}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("---")

        st.caption(
            "Experimental RAG demonstration. Answer quality depends "
            "on retrieval relevance and the selected source passages."
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div style="
    text-align:center;
    color:#64748b;
    padding-top:45px;
    font-size:12px;
">
    ArmenianEmbed · Fine-tuned multilingual-e5-base
    · 768-dimensional embeddings
    <br><br>
    Armenian Tax Code Retrieval & Question Answering Demo
</div>
""", unsafe_allow_html=True)

