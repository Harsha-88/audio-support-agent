from pydantic import BaseModel

class TranscriptData(BaseModel):
    user_input: str
    agent_response: str

class EnhancedAudioResponse(BaseModel):
    success: bool
    audio_response: str
    transcript: TranscriptData
    processing_time_ms: int

class EnhancedTextResponse(BaseModel):
    success: bool
    response_text: str
    audio_response: str
    processing_time_ms: int

class TextRequest(BaseModel):
    message: str
