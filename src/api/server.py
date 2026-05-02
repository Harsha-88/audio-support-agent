import os
import asyncio
from typing import Dict, Any, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.pipeline import AudioSupportPipeline
from src.models import TranscriptData, EnhancedAudioResponse, EnhancedTextResponse, TextRequest

app = FastAPI(title="Audio Customer Support Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = None

@app.on_event("startup")
async def startup_event():
    global pipeline
    pipeline = AudioSupportPipeline()
    await pipeline.initialize()

@app.get("/")
async def root():
    return {
        "message": "Audio Customer Support Agent API",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health")
async def health_check():
    global pipeline
    if pipeline and pipeline.is_initialized:
        return {"status": "healthy", "components": {"pipeline": True}, "message": "All components ready"}
    return {"status": "unhealthy", "components": {"pipeline": False}, "message": "Pipeline not initialized"}

@app.post("/chat/text", response_model=EnhancedTextResponse)
async def chat_text(request: TextRequest):
    global pipeline
    if not pipeline or not pipeline.is_initialized:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    try:
        agent_response, audio_response, processing_time_ms = await pipeline.process_text_with_timing(request.message)
        
        return EnhancedTextResponse(
            success=True,
            response_text=agent_response,
            audio_response=audio_response,
            processing_time_ms=processing_time_ms
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/audio", response_model=EnhancedAudioResponse)
async def chat_audio(audio: UploadFile = File(...)):
    global pipeline
    if not pipeline or not pipeline.is_initialized:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    try:
        audio_bytes = await audio.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Empty audio file")
            
        audio_response, transcript, processing_time_ms = await pipeline.process_audio_with_transcript(audio_bytes)
        
        return EnhancedAudioResponse(
            success=True,
            audio_response=audio_response,
            transcript=transcript,
            processing_time_ms=processing_time_ms
        )
        
    except Exception as e:
        print(f"Audio processing failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.server:app", host="0.0.0.0", port=8000, reload=True)