# Resume Q&A Chatbot

A Streamlit-based chatbot application that uses Retrieval-Augmented Generation (RAG) to answer questions about a resume PDF. The app leverages AWS Bedrock for embeddings and LLM inference, along with FAISS for efficient vector similarity search.

## Features

- 📄 **PDF Processing**: Automatically extracts and processes text from resume PDFs
- 🔍 **Vector Search**: Uses FAISS for fast similarity search across document chunks
- 🤖 **AI-Powered Q&A**: Answers questions using AWS Bedrock (Claude 3 Sonnet) with RAG
- 💬 **Interactive Chat Interface**: Clean, user-friendly Streamlit chat UI
- ⚡ **Cached Indexing**: Vector index is cached for fast subsequent queries
- 📝 **Conversation History**: Maintains chat history during the session

## Prerequisites

- Python 3.8 or higher
- AWS Account with access to:
  - AWS Bedrock Runtime service
  - `amazon.titan-embed-text-v2:0` embedding model
  - `anthropic.claude-3-sonnet-20240229-v1:0` LLM model
- AWS credentials (Access Key ID, Secret Access Key, and optionally Session Token)

## Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd pdf-embedding
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

1. **Create a `.env` file** in the project root with your AWS credentials:
   ```env
   AWS_ACCESS_KEY_ID=your_access_key_id
   AWS_SECRET_ACCESS_KEY=your_secret_access_key
   AWS_SESSION_TOKEN=your_session_token  # Optional, only if using temporary credentials
   ```

2. **Ensure your resume PDF is named `resume.pdf`** and placed in the project root directory.

   Alternatively, you can modify the `pdf_path` parameter in `app.py` (line 38) to point to your PDF file.

## Usage

1. **Start the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** to the URL shown in the terminal (typically `http://localhost:8501`)

3. **Wait for the resume to load** - The app will automatically:
   - Extract text from the PDF
   - Chunk the text into 500-character segments
   - Generate embeddings using AWS Bedrock Titan
   - Build a FAISS vector index

4. **Start asking questions** in the chat input at the bottom, such as:
   - "What technologies can this candidate work with?"
   - "What is the candidate's experience?"
   - "What are the candidate's skills?"
   - "Tell me about the candidate's education"

## Project Structure

```
pdf-embedding/
├── app.py                 # Streamlit chat application
├── pdf-to-vector.py       # Original RAG implementation (standalone script)
├── requirements.txt       # Python dependencies
├── resume.pdf            # Resume PDF file (your input document)
├── .env                  # AWS credentials (create this file)
└── README.md             # This file
```

## How It Works

1. **PDF Loading**: The app uses `pypdf` to extract text from the resume PDF
2. **Text Chunking**: Text is split into 500-character chunks for processing
3. **Embedding Generation**: Each chunk is embedded using AWS Bedrock Titan Embeddings model
4. **Vector Index**: FAISS (Facebook AI Similarity Search) creates an efficient vector index
5. **Query Processing**: 
   - User question is embedded using the same model
   - Similar chunks are retrieved using vector similarity search (top 3)
   - Retrieved chunks are provided as context to Claude 3 Sonnet
   - LLM generates an answer based on the context

## Technical Details

- **Embedding Model**: `amazon.titan-embed-text-v2:0`
- **LLM Model**: `anthropic.claude-3-sonnet-20240229-v1:0`
- **Vector Store**: FAISS IndexFlatL2 (L2 distance)
- **Chunk Size**: 500 characters
- **Top-K Retrieval**: 3 most similar chunks
- **AWS Region**: `eu-west-1` (configurable in `app.py`)

## Dependencies

- `streamlit` - Web app framework
- `pypdf` - PDF text extraction
- `boto3` - AWS SDK for Python
- `faiss-cpu` - Vector similarity search
- `numpy` - Numerical operations
- `python-dotenv` - Environment variable management

## Troubleshooting

### AWS Credentials Issues
- Ensure your `.env` file is in the project root
- Verify your AWS credentials have the necessary permissions for Bedrock
- Check that the AWS region is correct (default: `eu-west-1`)

### Model Access Issues
- Ensure your AWS account has access to the Bedrock models used
- You may need to enable model access in the AWS Bedrock console

### PDF Loading Errors
- Verify `resume.pdf` exists in the project root
- Check that the PDF is not corrupted or password-protected

### Memory Issues
- For very large PDFs, consider reducing chunk size or using `faiss-gpu` instead of `faiss-cpu`

## License

This project is for personal/educational use.

