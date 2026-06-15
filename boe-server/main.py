from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers.summarize import router as summarize_router
from app.routers.alarms import router as alarms_router
from app.routers.extract import router as extract_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="BOE AI Server",
    description="AI-powered server for summarizing and searching BOE documents",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(summarize_router, prefix="/api/v1", tags=["Summarization"])
app.include_router(alarms_router, prefix="/api/v1", tags=["Alarms"])
app.include_router(extract_router, prefix="/api/v1", tags=["Extraction"])


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "boe-ai-server"}
