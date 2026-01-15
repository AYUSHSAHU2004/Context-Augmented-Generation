# main.py
import os
import tempfile
from urllib.parse import urlparse, parse_qs
import requests  # ADD THIS

from langchain_community.document_loaders import YoutubeLoader
from langchain_community.document_loaders.youtube import TranscriptFormat
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled

from langchain_core.documents import Document
from typing import Optional, List

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware


from langchain_community.document_loaders import (
    WikipediaLoader,
    PyPDFLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_core.output_parsers import StrOutputParser

# ---------------- CONFIG ----------------

# set this via env var before running:
#   PowerShell:  $env:GEMINI_API_KEY = "your_key"
#   CMD:        set GEMINI_API_KEY=your_key
# GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# if not GEMINI_API_KEY:
#     raise RuntimeError("GEMINI_API_KEY not set")

# # new google-genai client (if you need it directly)
# client = genai.Client(api_key=GEMINI_API_KEY)

LOCAL_LLM_URL = "http://localhost:9000/generate"

app = FastAPI(title="Phase1 RAG Backend")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- SHARED OBJECTS ----------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)


# def normalize_youtube_url(url: str) -> str:
#     # Accept full URL or youtu.be, return https://www.youtube.com/watch?v=ID
#     parsed = urlparse(url.strip())
#     if "youtu.be" in parsed.netloc:
#         video_id = parsed.path.lstrip("/")
#         return f"https://www.youtube.com/watch?v={video_id}"
#     if "youtube.com" in parsed.netloc:
#         qs = parse_qs(parsed.query)
#         vid = qs.get("v", [None])[0]
#         if vid:
#             return f"https://www.youtube.com/watch?v={vid}"
#     # If user pasted only ID
#     if " " not in url and len(url) >= 6 and "http" not in url:
#         return f"https://www.youtube.com/watch?v={url}"
#     return url  # last resort


# def load_youtube_documents(youtube_url: str):
#     youtube_url = youtube_url.strip()
#     loader = YoutubeLoader.from_youtube_url(
#         youtube_url,
#         add_video_info=True,
#         transcript_format=TranscriptFormat.CHUNKS,
#         chunk_size_seconds=60,
#         language=["en"],
#         translation="en",
#     )
#     try:
#         docs = loader.load()
#     except Exception as e:
#         # Let your API return a clean error instead of 500
#         raise ValueError(f"Failed to load YouTube transcript: {e}")
#     return text_splitter.split_documents(docs)


def extract_video_id(url_or_id: str) -> str:
    s = url_or_id.strip()
    if "http" not in s and "youtu" not in s:
        return s
    parsed = urlparse(s)
    if "youtu.be" in parsed.netloc:
        return parsed.path.lstrip("/")
    if "youtube.com" in parsed.netloc:
        qs = parse_qs(parsed.query)
        vid = qs.get("v", [None])[0]
        if vid:
            return vid
    raise ValueError("Could not extract YouTube video id")

def load_youtube_documents(youtube_url: str):
    video_id = extract_video_id(youtube_url)
    try:
        # ✅ Use instance method
        client = YouTubeTranscriptApi()
        transcript_list = client.fetch(video_id)
    except TranscriptsDisabled:
        raise ValueError("Transcripts are disabled for this video")
    except Exception as e:
        raise ValueError(f"Failed to fetch YouTube transcript: {e}")

    docs = []
    for item in transcript_list:
        start = item.start  # Changed from .get("start", 0)
        text = item.text    # Changed from .get("text", "")
        if not text.strip():
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": "youtube",
                    "video_id": video_id,
                    "start": start,
                    "youtube_url": f"https://www.youtube.com/watch?v={video_id}&t={int(start)}s",
                },
            )
        )

    if not docs:
        raise ValueError("No transcript text found for this video")

    return text_splitter.split_documents(docs)


def load_wikipedia_documents(query: str):
    loader = WikipediaLoader(query=query, load_max_docs=3)
    docs = loader.load()
    return text_splitter.split_documents(docs)


def load_pdf_documents(uploaded_file: UploadFile):
    """Load PDF and split into chunks"""
    print(f"[PDF] Loading: {uploaded_file.filename}")
    
    if not uploaded_file:
        print(f"[PDF] ❌ No file provided")
        raise ValueError("No PDF file provided")
    
    if not uploaded_file.filename.endswith('.pdf'):
        print(f"[PDF] ❌ Not a PDF file: {uploaded_file.filename}")
        raise ValueError("File must be a PDF")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = uploaded_file.file.read()
            print(f"[PDF] Read {len(content)} bytes")
            tmp.write(content)
            tmp_path = tmp.name
            print(f"[PDF] Temp file: {tmp_path}")

        print(f"[PDF] Loading with PyPDFLoader...")
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        print(f"[PDF] ✅ Loaded {len(docs)} pages")
        
        # DEBUG: Print each page
        for i, doc in enumerate(docs):
            content_preview = doc.page_content[:100] if doc.page_content else "[EMPTY]"
            print(f"[PDF] Page {i}: {len(doc.page_content)} chars - {content_preview}")
        
        if not docs:
            print(f"[PDF] ❌ No pages extracted from PDF")
            raise ValueError("No content extracted from PDF")
            
    except Exception as e:
        print(f"[PDF] ❌ Error loading PDF: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        raise ValueError(f"Failed to load PDF: {e}")
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
                print(f"[PDF] Cleaned up temp file")
            except:
                pass

    split_docs = text_splitter.split_documents(docs)
    print(f"[PDF] ✅ Split into {len(split_docs)} chunks")
    return split_docs


def build_vector_store(docs):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = FAISS.from_documents(docs, embeddings)
    return vector_store

def call_local_llm(prompt: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
    """Call local LLM at localhost:9000"""
    print(f"[LLM] Calling local LLM at {LOCAL_LLM_URL}")
    print(f"[LLM] Prompt length: {len(prompt)} chars")
    
    payload = {
        "prompt": prompt,
        "max_new_tokens": max_tokens,
        "temperature": temperature,
    }
    
    try:
        response = requests.post(LOCAL_LLM_URL, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        
        print(f"[LLM] Raw response: {result}")
        
        # Extract the generated text - YOUR LLM USES "output"
        if isinstance(result, dict):
            text = result.get("output", result.get("text", result.get("generated_text", "")))
        else:
            text = str(result)
        
        print(f"[LLM] ✅ Got response: {len(text)} chars - {text[:100]}")
        return text.strip()
    except requests.exceptions.ConnectionError:
        print(f"[LLM] ❌ Cannot connect to {LOCAL_LLM_URL}")
        raise ValueError(f"Local LLM not running at {LOCAL_LLM_URL}")
    except Exception as e:
        print(f"[LLM] ❌ Error: {e}")
        raise ValueError(f"LLM error: {e}")


def build_rag_chain(vector_store):
    """Build RAG chain with retriever + local LLM"""
    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )

    prompt_template = PromptTemplate(
        template=(
            "You are a compliance assistant.\n"
            "Answer ONLY using the context below.\n"
            "If the context is insufficient, say you don't know.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer:"
        ),
        input_variables=["context", "question"],
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def invoke_llm(inputs):
        """Custom function to call local LLM"""
        context = inputs["context"]
        question = inputs["question"]
        full_prompt = prompt_template.format(context=context, question=question)
        answer = call_local_llm(full_prompt, temperature=0.2, max_tokens=512)
        return answer

    parallel_chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
    )

    rag_chain = parallel_chain | RunnableLambda(invoke_llm)
    return rag_chain, retriever





# def build_rag_chain(vector_store):
#     retriever = vector_store.as_retriever(
#         search_type="similarity", search_kwargs={"k": 4}
#     )
#     llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2)

#     prompt = PromptTemplate(
#         template=(
#             "You are a compliance assistant.\n"
#             "Answer ONLY using the context below.\n"
#             "If the context is insufficient, say you don't know.\n\n"
#             "Context:\n{context}\n\n"
#             "Question: {question}\n\n"
#             "Answer:"
#         ),
#         input_variables=["context", "question"],
#     )

#     def format_docs(docs):
#         return "\n\n".join(doc.page_content for doc in docs)

#     parallel_chain = RunnableParallel(
#         {
#             "context": retriever | RunnableLambda(format_docs),
#             "question": RunnablePassthrough(),
           
#         }
#     )

#     parser = StrOutputParser()

#     rag_chain = parallel_chain | prompt | llm | parser
#     return rag_chain, retriever


# ---------------- ENDPOINT ----------------


@app.post("/rag")
async def rag_endpoint(
    question: str = Form(...),
    youtube_url: Optional[str] = Form(None),
    wiki_query: Optional[str] = Form(None),
    pdf: Optional[UploadFile] = File(None),
):
    """
    RAG endpoint:
    - Load documents
    - Build vector store
    - Retrieve relevant chunks
    - Call local LLM
    """

    # ---------------------------
    # 1) LOAD + SPLIT DOCUMENTS
    # ---------------------------
    all_docs = []
    yt_docs: List = []
    wiki_docs: List = []
    pdf_docs: List = []

    if youtube_url:
        yt_docs = load_youtube_documents(youtube_url)
        all_docs.extend(yt_docs)

    if wiki_query:
        wiki_docs = load_wikipedia_documents(wiki_query)
        all_docs.extend(wiki_docs)

    if pdf is not None:
        pdf_docs = load_pdf_documents(pdf)
        all_docs.extend(pdf_docs)

    if not all_docs:
        return {
            "error": "Provide at least one source: youtube_url, wiki_query, or pdf."
        }

    # ---------------------------
    # 2) BUILD VECTOR STORE + RETRIEVE
    # ---------------------------
    vector_store = build_vector_store(all_docs)
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    retrieved_docs = retriever.invoke(question)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    context_text = format_docs(retrieved_docs)

    # ---------------------------
    # 3) BUILD PROMPT
    # ---------------------------
    prompt = PromptTemplate(
        template=(
            "You are a compliance assistant.\n"
            "Answer ONLY using the context below.\n"
            "If the context is insufficient, say you don't know.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer:"
        ),
        input_variables=["context", "question"],
    )

    final_prompt = prompt.format(
        context=context_text,
        question=question,
    )

    # ---------------------------
    # 4) CALL LOCAL LLM
    # ---------------------------
    answer = call_local_llm(
        final_prompt,
        temperature=0.2,
        max_tokens=512,
    )

    # ---------------------------
    # 5) PREPARE SOURCES
    # ---------------------------
    sources = [
        {
            "content": doc.page_content[:400],
            "metadata": doc.metadata,
        }
        for doc in retrieved_docs
    ]

    # ---------------------------
    # 6) RETURN RESPONSE
    # ---------------------------
    return {
        "answer": answer,
        "sources": sources,
    }

@app.post("/inspect")
async def inspect_pipeline(
    question: str = Form(...),
    youtube_url: Optional[str] = Form(None),
    wiki_query: Optional[str] = Form(None),
    pdf: Optional[UploadFile] = File(None),
):
    """
    Inspect RAG internals WITHOUT calling Gemini:
    - documents loaded from each source
    - chunks that would go into vector store
    - retrieved chunks for the question
    - context text and final prompt string
    """
    # DEBUG
    print(f"youtube_url: {youtube_url}")
    print(f"wiki_query: {wiki_query}")
    print(f"pdf: {pdf}")
    print(f"pdf is not None: {pdf is not None}")
    all_docs = []
    yt_docs: List = []
    wiki_docs: List = []
    pdf_docs: List = []



    # 1) load + split
    if youtube_url:
        yt_docs = load_youtube_documents(youtube_url)
        all_docs.extend(yt_docs)

    if wiki_query:
        wiki_docs = load_wikipedia_documents(wiki_query)
        all_docs.extend(wiki_docs)

    if pdf is not None:
        print(f"Loading PDF: {pdf.filename}")
        pdf_docs = load_pdf_documents(pdf)
        all_docs.extend(pdf_docs)
    else:
        print("PDF is None")


    if not all_docs:
        return {"error": "Provide at least one source: youtube_url, wiki_query, or pdf."}

    # 2) build vector store (embeddings) – same as /rag
    vector_store = build_vector_store(all_docs)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    # 3) simulate chain steps (without llm)
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    retrieved_docs = retriever.invoke(question)
    context_text = format_docs(retrieved_docs)

    # same prompt as in build_rag_chain
    prompt = PromptTemplate(
        template=(
            "You are a compliance assistant.\n"
            "Answer ONLY using the context below.\n"
            "If the context is insufficient, say you don't know.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer:"
        ),
        input_variables=["context", "question"],
    )
    final_prompt = prompt.format(context=context_text, question=question)

    def preview(docs: List, n: int = 3):
        return [
            {
                "content": doc.page_content[:300],
                "metadata": doc.metadata,
            }
            for doc in docs[:n]
        ]

    return {
        "question": question,
        "counts": {
            "youtube_chunks": len(yt_docs),
            "wikipedia_chunks": len(wiki_docs),
            "pdf_chunks": len(pdf_docs),
            "total_chunks": len(all_docs),
            "retrieved_chunks": len(retrieved_docs),
        },
        "youtube_preview": preview(yt_docs),
        "wikipedia_preview": preview(wiki_docs),
        "pdf_preview": preview(pdf_docs),
        "retrieved_preview": preview(retrieved_docs, n=4),
        "context_text_sample": context_text[:1000],
        "final_prompt_sample": final_prompt[:1500],
    }

@app.post("/test-llm")
async def test_llm(prompt: str = Form(...)):
    """
    Quick test endpoint to manually test local LLM
    """
    print(f"\n[TEST-LLM] Testing with prompt: {prompt}")
    
    try:
        answer = call_local_llm(prompt, temperature=0.1, max_tokens=64)
        print(f"[TEST-LLM] ✅ Got: {answer}")
        return {
            "prompt": prompt,
            "answer": answer,
        }
    except Exception as e:
        print(f"[TEST-LLM] ❌ Error: {e}")
        return {"error": str(e)}
