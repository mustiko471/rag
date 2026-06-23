import streamlit as st
import ollama

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="RAG",
    page_icon="",
    layout="wide"
)


# ==========================
# Load Embedding Model
# ==========================
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("BAAI/bge-m3")


model = load_embedding_model()


# ==========================
# UI
# ==========================
st.title("Retrieval-Augmented Generation (RAG)")
st.write("Upload file .txt lalu ajukan pertanyaan")


# ==========================
# Upload File
# ==========================
uploaded_file = st.file_uploader(
    "Upload Knowledge File",
    type=["txt"]
)


# ==========================
# Proses File
# ==========================
if uploaded_file is not None:

    content = uploaded_file.read().decode("utf-8")

    documents = [
        doc.strip()
        for doc in content.split("\n\n")
        if doc.strip()
    ]

    # Buat embedding sekali saja
    if (
        "doc_embeddings" not in st.session_state
        or st.session_state.get("file_name")
        != uploaded_file.name
    ):

        with st.spinner("Membuat embedding..."):

            st.session_state.documents = documents

            st.session_state.doc_embeddings = model.encode(
                documents,
                show_progress_bar=True
            )

            st.session_state.file_name = uploaded_file.name

        st.success("Embedding berhasil dibuat")

    st.write(f"Jumlah dokumen: {len(st.session_state.documents)}")


# ==========================
# Pertanyaan
# ==========================
question = st.text_input(
    "Masukkan pertanyaan"
)


# ==========================
# Proses Pertanyaan
# ==========================
if question:

    if "doc_embeddings" not in st.session_state:

        st.warning(
            "Silakan upload file terlebih dahulu"
        )

    else:

        documents = st.session_state.documents
        doc_embeddings = st.session_state.doc_embeddings

        with st.spinner("Mencari context..."):

            # Embedding pertanyaan
            question_embedding = model.encode(
                [question]
            )

            # Similarity
            similarity = cosine_similarity(
                question_embedding,
                doc_embeddings
            )[0]

            # Ambil 3 context terbaik
            top_indices = similarity.argsort()[-3:][::-1]

            contexts = []

            similarity_scores = []

            for i in top_indices:

                contexts.append(
                    documents[i]
                )

                similarity_scores.append(
                    similarity[i]
                )

            context = "\n\n".join(contexts)

            prompt = f"""
Gunakan informasi berikut untuk menjawab pertanyaan.

INFORMASI:
{context}

PERTANYAAN:
{question}

ATURAN:
- Jawab dalam Bahasa Indonesia.
- Gunakan informasi yang tersedia.
- Jika informasi tidak ditemukan, katakan "Informasi tidak ditemukan pada dokumen."
"""

            response = ollama.chat(
                model="qwen2.5-coder:14b",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

        # ==========================
        # Output
        # ==========================
        st.subheader("Jawaban")

        st.write(
            response["message"]["content"]
        )

        # ==========================
        # Context
        # ==========================
        with st.expander(
            "Context yang digunakan"
        ):

            for idx, i in enumerate(top_indices):

                st.markdown(
                    f"### Context {idx+1}"
                )

                st.write(
                    f"Similarity: {similarity[i]:.4f}"
                )

                st.write(
                    documents[i]
                )

                st.divider()