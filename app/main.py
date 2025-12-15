from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pathlib import Path
import logging

from app.config import settings
from app.database import engine, Base
from app.api.v1 import api_router

# Configure logging first
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize MLflow tracking
try:
    from app.services.mlflow_tracker import initialize_mlflow
    initialize_mlflow(
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name=settings.mlflow_experiment_name,
        enabled=settings.mlflow_enabled
    )
except Exception as e:
    logger.warning(f"Could not initialize MLflow: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    # Startup
    # Note: In production, you might want to run migrations here
    # For now, we'll rely on Alembic migrations
    yield
    # Shutdown
    await engine.dispose()


app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    debug=settings.debug,
    lifespan=lifespan
)

# Add CORS middleware to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router, prefix="/api/v1")

# Serve static files (HTML, CSS, JS)
static_dir = Path(__file__).parent.parent
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "AI Banking API",
        "version": settings.api_version,
        "docs": "/docs",
        "chat": "/chat.html"
    }


@app.get("/chat.html")
async def chat():
    """Serve the chat interface"""
    chat_file = Path(__file__).parent.parent / "chat.html"
    if chat_file.exists():
        return FileResponse(chat_file)
    else:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Chat file not found")


@app.get("/sse_example.html")
async def sse_example():
    """Serve the SSE example page"""
    sse_file = Path(__file__).parent.parent / "sse_example.html"
    if sse_file.exists():
        return FileResponse(sse_file)
    else:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="SSE example file not found")


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy"}
