import asyncio
import os

class WhisperSTT:
    def __init__(self):
        try:
            import whisper
            # Suppress FP16 warning by using fp16=False if possible, but load_model doesn't have it directly. 
            self.model = whisper.load_model("base")
        except Exception as e:
            print(f"Error loading Whisper model: {e}")
            self.model = None

    def transcribe(self, path):
        if not self.model:
            return "Error: Whisper model not loaded."
        if not os.path.exists(path):
            return f"Error: Audio file {path} not found."
        try:
            return self.model.transcribe(path)["text"].strip()
        except Exception as e:
            return f"Error transcribing audio: {e}"

async def text_to_speech(text, out):
    try:
        import edge_tts
        t = edge_tts.Communicate(text, "en-US-AriaNeural")
        await t.save(out)
    except Exception as e:
        print(f"Error generating TTS: {e}")

from src.llm.agent import CustomerSupportAgent

class Pipeline:
    def __init__(self):
        self.stt = WhisperSTT()
        self.agent = CustomerSupportAgent()

    async def run(self, audio):
        try:
            await self.agent.initialize()
        except Exception as e:
            print(f"Error initializing agent: {e}")
            return None

        text = self.stt.transcribe(audio)
        if text.startswith("Error"):
            print(text)
            return None

        try:
            response = await self.agent.process_query(text)
        except Exception as e:
            print(f"Error processing query: {e}")
            response = "Sorry, I could not find relevant information in the knowledge base."
        
        print("User Question:", text)
        print("Final Answer:", response)
        final_output = response
        print("TTS INPUT:", final_output)
        out = "response.mp3"
        await text_to_speech(final_output, out)
        return out

async def main():
    p = Pipeline()
    out = await p.run("input.mp3")

if __name__ == "__main__":
    asyncio.run(main())
