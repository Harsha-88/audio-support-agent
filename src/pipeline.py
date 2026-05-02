import os
import time
import base64
import tempfile
import asyncio
from src.models import TranscriptData

class AudioSupportPipeline:
    def __init__(self):
        self.stt_model = None
        self.agent = None
        self.is_initialized = False

    async def initialize(self):
        try:
            import whisper
            from src.llm.agent import CustomerSupportAgent
            
            self.agent = CustomerSupportAgent()
            await self.agent.initialize()
            
            self.stt_model = whisper.load_model("base")
            self.is_initialized = True
        except Exception as e:
            print(f"Error initializing pipeline: {e}")
            raise e

    async def process_text_with_timing(self, text: str):
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
            
        start_time = time.perf_counter()
        
        # 2. RAG + LLM pipeline
        agent_response = await self.agent.process_query(text)
        
        # 3. TTS
        import edge_tts
        tts_input = agent_response
        print("LLM OUTPUT:", agent_response)
        print("TTS INPUT:", tts_input)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_mp3:
            tmp_mp3_path = tmp_mp3.name
            
        t = edge_tts.Communicate(tts_input, "en-US-AriaNeural")
        await t.save(tmp_mp3_path)
        
        with open(tmp_mp3_path, "rb") as f:
            out_audio_bytes = f.read()
            
        os.remove(tmp_mp3_path)
        
        audio_response = base64.b64encode(out_audio_bytes).decode("utf-8")
        
        # 4. Stop timer
        processing_time_ms = int((time.perf_counter() - start_time) * 1000)
        
        return agent_response, audio_response, processing_time_ms

    async def process_audio_with_transcript(self, audio_bytes: bytes):
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
            
        start_time = time.perf_counter()
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
            
        # 2. STT -> convert audio -> user_input
        user_input = self.stt_model.transcribe(tmp_path)["text"].strip()
        os.remove(tmp_path)
        
        # 3. RAG -> retrieve context & 4. LLM -> generate agent_response
        agent_response = await self.agent.process_query(user_input)
        
        # 5. Use ONLY agent_response for TTS
        import edge_tts
        tts_input = agent_response
        
        # 6. Logging
        print("STT OUTPUT:", user_input)
        print("LLM OUTPUT:", agent_response)
        print("TTS INPUT:", tts_input)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_mp3:
            tmp_mp3_path = tmp_mp3.name
            
        t = edge_tts.Communicate(tts_input, "en-US-AriaNeural")
        await t.save(tmp_mp3_path)
        
        # 6. Convert audio -> base64
        with open(tmp_mp3_path, "rb") as f:
            out_audio_bytes = f.read()
            
        os.remove(tmp_mp3_path)
        
        audio_response = base64.b64encode(out_audio_bytes).decode("utf-8")
        
        # 7. Stop timer
        processing_time_ms = int((time.perf_counter() - start_time) * 1000)
        print("TOTAL TIME:", processing_time_ms)
        
        transcript = TranscriptData(
            user_input=user_input,
            agent_response=agent_response
        )
        
        return audio_response, transcript, processing_time_ms