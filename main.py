import os
import streamlit as st
import pickle
import time
from pathlib import Path

from langchain_groq import ChatGroq
from typing import Any
from langchain.chains import RetrievalQAWithSourcesChain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

class SafeChatGroq(ChatGroq):

    def _combine_llm_outputs(self, llm_outputs):

        def merge_dicts(target, source):
            for key, value in source.items():

                if value is None:
                    continue

                if isinstance(value, dict):
                    if key not in target:
                        target[key] = {}

                    merge_dicts(target[key], value)

                elif isinstance(value, (int, float)) and key in target:
                    target[key] += value

                else:
                    target[key] = value

        overall_token_usage = {}
        system_fingerprint = None

        for output in llm_outputs:

            if output is None:
                continue

            token_usage = output.get("token_usage")

            if isinstance(token_usage, dict):
                merge_dicts(overall_token_usage, token_usage)

            if system_fingerprint is None:
                system_fingerprint = output.get("system_fingerprint")

        combined = {
            "token_usage": overall_token_usage,
            "model_name": self.model_name
        }

        if system_fingerprint:
            combined["system_fingerprint"] = system_fingerprint

        if self.service_tier:
            combined["service_tier"] = self.service_tier

        return combined


st.title("Research Tool Agent")
st.sidebar.title("News Article URLs")

urls = []

for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")

filepath = "faiss_store_local.pkl"

main_placeholder = st.empty()

llm = SafeChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.7
)

if process_url_clicked:

    # Load Data
    valid_urls = [url.strip() for url in urls if url.strip()]

    if not valid_urls:
        st.error("Please enter at least one URL.")
        st.stop()

    loader = UnstructuredURLLoader(urls=valid_urls)

    main_placeholder.text("Data Loading Started...")
    data = loader.load()

    if not data:
        st.error("No data could be loaded from the provided URLs.")
        st.stop()

    # Split Data
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", ","],
        chunk_size=1000,
        chunk_overlap=200
    )

    main_placeholder.text("Text Splitting Started...")
    docs = text_splitter.split_documents(data)

    # Create Embeddings
    main_placeholder.text("Building Embeddings and FAISS Vector Store...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(docs, embeddings)

    time.sleep(1)

    # Save FAISS Index
    with open(filepath, "wb") as f:
        pickle.dump(vectorstore, f)

    main_placeholder.success("URLs processed and FAISS database saved successfully!")

query = main_placeholder.text_input('Question: ')

if query:
    if os.path.exists(filepath):
        with open(filepath, "rb") as f:
            vectorstore = pickle.load(f)

        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 4}
        )

        chain = RetrievalQAWithSourcesChain.from_llm(
            llm=llm,
            retriever=retriever
        )

        with st.spinner("Researching your question..."):
            result = chain.invoke(
                {"question": query},
                return_only_outputs=True
            )

        st.header("Answer")
        st.write(result.get("answer", "No answer found."))


    else:
        st.warning("Please process URLs first.")