from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_community.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st
import os
import shutil

### data in st session

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages=[]

def process_document(path):
    ## load the documents

    loader=PyPDFDirectoryLoader(path)
    docs=loader.load()
    st.write("Total PDF pages:", len(docs))
    if not docs:
        st.error("No PDF documents found in the directory.")
        st.stop()

    ## split into chunks

    splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    splitted_docs=splitter.split_documents(docs)
    if not splitted_docs:
        st.error("No text found in this PDF. It may be a scanned document.")
        st.stop()

    ## embeddings and vectorDB

    embeddings=GoogleGenerativeAIEmbeddings( model="models/gemini-embedding-001")
    vector_store=InMemoryVectorStore.from_documents(
        documents=splitted_docs,
        embedding=embeddings
    )
    st.session_state.vector_store = vector_store
    ### create a agent - tool,llm,prompt

    llm=ChatGroq(model="openai/gpt-oss-20b")

    @tool
    def retrieve_context(query:str):
        """
        Retrieve documents relevant to a query from the knowledge base.

        """
    
        data=vector_store.similarity_search(query=query,k=4)
        if not data:
            return "No relevant information found in the uploaded documents."

        context=""
        for doc in data:
            context+=doc.page_content+"\n\n"
        return context

    system_prompt=""" you are helpful assistant that answers questions using the uploaded documents.
       You have access to a retrieve_context tool.

        Rules:
        1. Always use retrieve_context for questions about the uploaded documents.
        2. Answer using only the retrieved context.
        3. Do not use your own knowledge to invent answers.
        4. If the answer is not available in the retrieved context, respond:

        "I don't know. The information is not available in the uploaded document."

        5. Give clear and concise answers.

    """
    memory=InMemorySaver()

    agent=create_agent(
        model=llm,
        tools=[retrieve_context],
        system_prompt=system_prompt,
        checkpointer=memory
    )
    st.session_state.agent= agent
    st.session_state.document_uploaded= True

### upload ui

if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(label="Select PDF Files",type=["pdf"],accept_multiple_files=True)
    if uploaded:
        with st.spinner("Processing..."):
            path="./doc_files/"
            shutil.rmtree(path, ignore_errors=True)   # remove old PDFs
            os.makedirs(path, exist_ok=True)          # make sure the folder exists
            for file in uploaded:
                with open(os.path.join(path, file.name), "wb") as f:
                    f.write(file.getvalue())
            process_document(path)
            st.rerun()

### chat ui

if st.session_state.document_uploaded and st.session_state.agent:
    if st.button("Upload New Documents"):
        st.session_state.document_uploaded = False
        st.session_state.agent = None
        st.session_state.vector_store = None
        st.session_state.messages = []
        st.rerun()

        
    for message in st.session_state.messages:
        role=message["role"]
        content=message["content"]
        st.chat_message(role).markdown(content)
    

    query=st.chat_input("Ask anything related to uploaded documents....")
    if query:
        st.session_state.messages.append({"role":"user","content":query})
        st.chat_message("user").markdown(query)
        response=st.session_state.agent.invoke(
            {"messages":[{"role":"user","content":query}]},
            {"configurable":{"thread_id":1}}
        )
        answer=response["messages"][-1].content
        st.chat_message("assistant").markdown(answer)
        st.session_state.messages.append({"role":"assistant","content":answer})
