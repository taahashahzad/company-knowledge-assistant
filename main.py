from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import streamlit as st
import time


load_dotenv()

files = ["companie_info.pdf", "Rules_Plans_Pricing_Guide.pdf", "FAQs.pdf"]
all_data = []

for file in files:
    loader = PyPDFLoader(file)
    data = loader.load()
    all_data.extend(data)

text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = text_splitter.split_documents(all_data)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

persist_dir = "chroma_db"

if not os.path.exists(persist_dir):
    # First time: create database
    vectorstore = Chroma.from_documents(docs, embeddings, persist_directory=persist_dir)
    vectorstore.persist()
else:
    # Later runs: load existing DB
    vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings)


retriever = vectorstore.as_retriever()

llm = ChatOpenAI(model="gpt-4o", temperature=0)

prompt_template = """
You are a helpful assistant for answering questions about company documents.
Use ONLY the provided context to answer the user’s question.
If the answer is not in the documents, say politely that you don’t know
and do NOT make up information.

Context:
{context}

Question: {question}

Answer:
"""

CUSTOM_PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, chain_type_kwargs={"prompt": CUSTOM_PROMPT})

st.set_page_config(page_title="📑 Company Knowledge Assistant", layout="wide")

# Sidebar
st.sidebar.title("⚙️ Settings")
if st.sidebar.button("🗑️ Clear Chat History"):
    with st.spinner("Clearing chat history..."):
        time.sleep(1)  # simulate process
        st.session_state.messages = []
    st.success("✅ Chat history cleared!")

st.sidebar.markdown("💡 *Ask anything about company.*")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
st.title("📑 Company Knowledge Assistant")
st.caption("Your AI-powered helper for company documents.")
for msg in st.session_state.messages:
    role, text = msg["role"], msg["content"]
    if role == "user":
        st.chat_message("user").markdown(text)
    else:
        st.chat_message("assistant").markdown(text)

# User input
if query := st.chat_input("💬 Ask a question..."):
    # Save user message
    st.session_state.messages.append({"role": "user", "content": query})
    st.chat_message("user").markdown(query)

    # Generate answer
    with st.spinner("Thinking..."):
        answer = qa_chain.run(query)

    # Save assistant message
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.chat_message("assistant").markdown(answer)




