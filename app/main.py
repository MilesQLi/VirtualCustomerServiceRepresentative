from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pydantic_settings import BaseSettings
from typing import Optional
import os
import json
import uuid

from langchain_openai import ChatOpenAI
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.agents import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

from pypdf import PdfReader

STORAGE_DIR = os.path.join(os.path.dirname(__file__), "..", "storage")
VECTOR_DIR = os.path.join(STORAGE_DIR, "faiss_index")
CONFIG_PATH = os.path.join(STORAGE_DIR, "config.json")

os.makedirs(STORAGE_DIR, exist_ok=True)


class AppSettings(BaseSettings):
	LOCAL_API_BASE: str = "http://localhost:1234/v1"
	LOCAL_MODEL_NAME: str = "gpt-oss:20b"
	OLLAMA_LOCAL_API_BASE: str = "http://localhost:11434"
	EMBEDDING_MODEL_NAME: str = "nomic-embed-text"
	SYSTEM_PROMPT: str = (
		"You are a virtual customer service representative. Be concise, helpful, "
		"and use the provided knowledge base when relevant."
	)

	class Config:
		env_prefix = "VR_"


# Load/save config to disk so admin UI persists changes

def load_config() -> AppSettings:
	if os.path.exists(CONFIG_PATH):
		with open(CONFIG_PATH, "r", encoding="utf-8") as f:
			data = json.load(f)
		return AppSettings(**data)
	return AppSettings()


def save_config(cfg: AppSettings) -> None:
	with open(CONFIG_PATH, "w", encoding="utf-8") as f:
		json.dump(cfg.model_dump(), f, ensure_ascii=False, indent=2)


app = FastAPI(title="Virtual Representative")
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_methods=["*"],
	allow_headers=["*"],
)

# Static hosting for admin and chat pages
STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ConfigModel(BaseModel):
	LOCAL_API_BASE: str
	LOCAL_MODEL_NAME: str
	OLLAMA_LOCAL_API_BASE: str
	EMBEDDING_MODEL_NAME: str
	SYSTEM_PROMPT: str


# In-memory agent checkpointer for sessions
checkpointer = MemorySaver()


# Vector store helpers

def get_embeddings(cfg: AppSettings):
	return OllamaEmbeddings(
		model=cfg.EMBEDDING_MODEL_NAME,
		base_url=cfg.OLLAMA_LOCAL_API_BASE,
	)


def load_vectorstore(cfg: AppSettings) -> Optional[FAISS]:
	if os.path.exists(VECTOR_DIR):
		try:
			return FAISS.load_local(VECTOR_DIR, get_embeddings(cfg), allow_dangerous_deserialization=True)
		except Exception:
			return None
	return None


def save_vectorstore(vs: FAISS) -> None:
	os.makedirs(VECTOR_DIR, exist_ok=True)
	vs.save_local(VECTOR_DIR)


# Tool: knowledge base search
@tool
def knowledge_search(query: str) -> str:
	"""Search the indexed knowledge base for relevant passages."""
	cfg = load_config()
	vs = load_vectorstore(cfg)
	if vs is None:
		return "Knowledge base is empty."
	docs = vs.similarity_search(query, k=5)
	snippets = []
	for d in docs:
		snippets.append(d.page_content)
	return "\n---\n".join(snippets)


# Build agent per request using current config

def build_agent(cfg: AppSettings):
	llm = ChatOpenAI(
		model=cfg.LOCAL_MODEL_NAME,
		base_url=cfg.LOCAL_API_BASE,
		api_key="not-needed",
		streaming=False,
	)
	tools = [knowledge_search]
	agent = create_react_agent(llm, tools)
	return agent


@app.get("/")
async def root() -> FileResponse:
	return FileResponse(os.path.join(STATIC_DIR, "chat.html"))


@app.get("/admin")
async def admin() -> FileResponse:
	return FileResponse(os.path.join(STATIC_DIR, "admin.html"))


@app.get("/api/config", response_model=ConfigModel)
async def get_config():
	cfg = load_config()
	return ConfigModel(**cfg.model_dump())


@app.post("/api/config", response_model=ConfigModel)
async def set_config(cfg: ConfigModel):
	current = load_config()
	updated = AppSettings(**{**current.model_dump(), **cfg.model_dump()})
	save_config(updated)
	return ConfigModel(**updated.model_dump())


class ChatRequest(BaseModel):
	session_id: Optional[str] = None
	message: str


class ChatResponse(BaseModel):
	session_id: str
	answer: str


@app.post("/api/chat", response_model=ChatResponse)
async def chat(body: ChatRequest):
	cfg = load_config()
	agent = build_agent(cfg)
	thread_id = body.session_id or str(uuid.uuid4())
	inputs = {
		"messages": [
			SystemMessage(content=cfg.SYSTEM_PROMPT),
			HumanMessage(content=body.message),
		],
	}
	# Use checkpointer to keep lightweight state by session
	response = agent.invoke(inputs, config={"configurable": {"thread_id": thread_id}, "checkpointer": checkpointer})
	# Agent returns a list of messages; get final AI content
	answer = ""
	msgs = response["messages"] if isinstance(response, dict) and "messages" in response else response
	if isinstance(msgs, list) and len(msgs) > 0:
		last = msgs[-1]
		if isinstance(last, AIMessage):
			answer = last.content
		else:
			# Fallback: best effort
			answer = getattr(last, "content", str(last))
	return ChatResponse(session_id=thread_id, answer=answer)


# Indexing endpoint
@app.post("/api/index")
async def index_file(file: UploadFile = File(...)):
	cfg = load_config()
	if file.content_type not in ["application/pdf", "text/plain"]:
		raise HTTPException(status_code=400, detail="Only PDF or plain text files are supported")
	content_bytes = await file.read()
	text = ""
	if file.content_type == "text/plain":
		text = content_bytes.decode("utf-8", errors="ignore")
	else:
		# PDF
		with open(os.path.join(STORAGE_DIR, "_tmp_upload.pdf"), "wb") as tmp:
			tmp.write(content_bytes)
		reader = PdfReader(os.path.join(STORAGE_DIR, "_tmp_upload.pdf"))
		pages = []
		for p in reader.pages:
			pages.append(p.extract_text() or "")
		text = "\n\n".join(pages)

	if not text.strip():
		raise HTTPException(status_code=400, detail="No extractable text found in file")

	splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
	chunks = splitter.split_text(text)
	docs = [Document(page_content=chunk) for chunk in chunks]

	emb = get_embeddings(cfg)
	vs_existing = load_vectorstore(cfg)
	if vs_existing is None:
		vs = FAISS.from_documents(docs, emb)
	else:
		vs_existing.add_documents(docs)
		vs = vs_existing
	save_vectorstore(vs)
	return JSONResponse({"status": "ok", "chunks_indexed": len(docs)})


if __name__ == "__main__":
	import uvicorn
	uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
