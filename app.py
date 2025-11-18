import streamlit as st
from pypdf import PdfReader
import faiss
import boto3
import json
import os
from dotenv import load_dotenv
import numpy as np

load_dotenv(override=True)

# Page config
st.set_page_config(
    page_title="Resume Q&A",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Resume Q&A Chatbot")
st.markdown("Ask questions about the resume and get answers powered by RAG!")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.chunks = None
    st.session_state.br = None

@st.cache_resource
def load_resume_and_build_index(pdf_path="resume.pdf"):
    """Load PDF, extract text, chunk it, and build the FAISS index"""
    
    # Load PDF
    reader = PdfReader(pdf_path)
    text = "".join([page.extract_text() for page in reader.pages])
    
    # Chunk text
    chunks = [text[i:i+500] for i in range(0, len(text), 500)]
    
    # Initialize Bedrock client
    aws_access_key = os.getenv('AWS_ACCESS_KEY_ID') or os.getenv('aws_access_key_id')
    aws_secret_key = os.getenv('AWS_SECRET_ACCESS_KEY') or os.getenv('aws_secret_access_key')
    aws_session_token = os.getenv('AWS_SESSION_TOKEN') or os.getenv('aws_session_token')
    
    client_config = {
        'service_name': 'bedrock-runtime',
        'region_name': 'eu-west-1',
        'aws_access_key_id': aws_access_key,
        'aws_secret_access_key': aws_secret_key,
    }
    
    if aws_session_token:
        client_config['aws_session_token'] = aws_session_token
    
    br = boto3.client(**client_config)
    
    # Embedding function
    def embed(texts):
        body = {
            "inputText": texts,
        }
        response = br.invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            body=json.dumps(body)
        )
        return json.loads(response["body"].read())["embedding"]
    
    # Build vector index
    with st.spinner("Building vector index from resume..."):
        embeddings = [embed(c) for c in chunks]
        dimension = len(embeddings[0])
        
        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(embeddings))
    
    return index, chunks, br, embed

# Load resume and build index
if st.session_state.index is None:
    try:
        index, chunks, br, embed_func = load_resume_and_build_index()
        st.session_state.index = index
        st.session_state.chunks = chunks
        st.session_state.br = br
        st.session_state.embed_func = embed_func
        st.success("✅ Resume loaded and indexed successfully!")
    except Exception as e:
        st.error(f"Error loading resume: {str(e)}")
        st.stop()

def ask_question(query, index, chunks, br, embed_func):
    """Query the RAG system with a question"""
    q_emb = embed_func(query)
    k = 3
    D, I = index.search(np.array([q_emb]), k)
    context = "\n".join([chunks[i] for i in I[0]])
    
    # Ask LLM using Bedrock converse API
    response = br.converse(
        modelId="anthropic.claude-3-sonnet-20240229-v1:0",
        system=[{"text": "You answer questions using the provided context. If answer not found, say so."}],
        messages=[
            {
                "role": "user",
                "content": [
                    {"text": f"Context:\n{context}\n\nQuestion: {query}"}
                ]
            }
        ]
    )
    
    return response["output"]["message"]["content"][0]["text"]

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about the resume..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = ask_question(
                    prompt,
                    st.session_state.index,
                    st.session_state.chunks,
                    st.session_state.br,
                    st.session_state.embed_func
                )
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

