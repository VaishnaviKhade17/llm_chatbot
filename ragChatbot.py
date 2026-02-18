import streamlit as st

# Import LangChain
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import ollama

# Page config
st.set_page_config(page_title="C++ RAG Chatbot")
st.title("C++ RAG Chatbot")
st.write("Ask any question related to C++ Introduction")

# Load and cache vectorstore
@st.cache_resource
def load_vectorstore():

    # Load document
    loader = TextLoader("C++_introduction.txt", encoding="utf-8")
    documents = loader.load()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    final_documents = text_splitter.split_documents(documents)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Create FAISS vector store
    db = FAISS.from_documents(final_documents, embeddings)

    return db


# Load DB
db = load_vectorstore()

#load llm
llm = ollama(model="gemma:2b")
user_question = st.text_input("Ask a question anout c++")
if user_question:
    with st.spinner("thinking..."):
        docs = db.similarity_search(user_question)
        context = "\n".join([doc.page_content for doc in docs])
        prompt = f""" 
        Answer the question using only the context below.docs

        Context:
        {context}

        Question:
        {user_question}

        Answer:
        """

        response = llm.invoke(prompt)

        st.subheader("Answer:")
        st.write(response)