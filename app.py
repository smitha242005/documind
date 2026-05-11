import streamlit as st
import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

# ---------- LOAD .ENV ----------
BASE_DIR = Path(__file__).resolve().parent
dotenv_file = BASE_DIR / ".env"

if dotenv_file.exists():
    load_dotenv(dotenv_path=dotenv_file)

# ---------- IMPORTS ----------
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

# ---------- LOGIN ----------
USERNAME = "admin"
PASSWORD = "documind123"

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="DocuMind",
    page_icon="📄",
    layout="centered"
)

# ---------- SESSION STATE ----------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None


# ---------- LOGIN PAGE ----------
def login_page():
    st.markdown(
        "<h1 style='text-align:center; color:#4F8BF9;'>📄 DocuMind</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<h4 style='text-align:center; color:gray;'>Chat with your PDF using AI</h4><br>",
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.subheader("🔐 Login")

        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login", use_container_width=True):
            if username == USERNAME and password == PASSWORD:
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("❌ Wrong username or password!")


# ---------- MAIN PAGE ----------
def main_page():
    st.markdown(
        "<h1 style='text-align:center; color:#4F8BF9;'>📄 DocuMind</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<h4 style='text-align:center; color:gray;'>Upload a PDF and chat with it!</h4>",
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([4, 1])

    with col2:
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.chat_history = []
            st.session_state.vectorstore = None
            st.rerun()

    uploaded_file = st.file_uploader("📂 Upload your PDF", type="pdf")

    # ---------- PDF PROCESS ----------
    if uploaded_file and st.session_state.vectorstore is None:
        with st.spinner("🔄 Processing PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            documents = PyMuPDFLoader(tmp_path).load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )

            chunks = splitter.split_documents(documents)

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            st.session_state.vectorstore = FAISS.from_documents(
                chunks,
                embeddings
            )

        st.success("✅ PDF processed successfully! Ask your questions below.")

    # ---------- CHAT ----------
    if st.session_state.vectorstore:
        st.markdown("---")
        st.subheader("💬 Chat with your PDF")

        # Show previous chat history
        for chat in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(chat["question"])

            with st.chat_message("assistant"):
                st.write(chat["answer"])

        question = st.chat_input("Ask a question about your PDF...")

        if question:
            with st.chat_message("user"):
                st.write(question)

            with st.spinner("🤖 Thinking..."):
                retriever = st.session_state.vectorstore.as_retriever(
                    search_kwargs={"k": 3}
                )

                docs = retriever.invoke(question)

                context = "\n\n".join(
                    [doc.page_content for doc in docs]
                )

                api_key = os.getenv("GROQ_API_KEY")

                if not api_key:
                    st.error("❌ GROQ_API_KEY not found. Check your .env file.")
                    st.stop()

                llm = ChatGroq(
                    model="llama-3.1-8b-instant",
                    temperature=0,
                    api_key=api_key
                )

                prompt = f"""
You are a helpful assistant.

Answer ONLY using the context from the uploaded PDF.

If the answer is not found in the PDF, reply:
"I could not find that information in the uploaded PDF."

Context:
{context}

Question:
{question}

Answer:
"""

                response = llm.invoke(prompt)
                answer = response.content

                with st.chat_message("assistant"):
                    st.write(answer)

                st.session_state.chat_history.append({
                    "question": question,
                    "answer": answer
                })


# ---------- START APP ----------
if st.session_state.logged_in:
    main_page()
else:
    login_page()