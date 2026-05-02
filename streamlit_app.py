"""
Streamlit UI for Audio Customer Support Agent Testing
"""

import streamlit as st
import requests
import json
import time
import io
import wave
import numpy as np
from typing import Dict, Any, Optional
import base64
from datetime import datetime

try:
    import sounddevice as sd
    AUDIO_RECORDING_AVAILABLE = True
except ImportError:
    AUDIO_RECORDING_AVAILABLE = False
    st.warning("Audio recording not available. Install sounddevice: `pip install sounddevice`")

DEFAULT_SERVER_URL = "http://localhost:8000"
AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1

def init_session_state():
    if "server_url" not in st.session_state:
        st.session_state.server_url = DEFAULT_SERVER_URL
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "server_status" not in st.session_state:
        st.session_state.server_status = "Unknown"
    if "recording" not in st.session_state:
        st.session_state.recording = False
    if "audio_data" not in st.session_state:
        st.session_state.audio_data = None

def check_server_status(server_url: str) -> Dict[str, Any]:
    try:
        response = requests.get(f"{server_url}/", timeout=5)
        root_info = response.json() if response.status_code == 200 else {"status": "error"}
        
        health_response = requests.get(f"{server_url}/health", timeout=5)
        health_info = health_response.json() if health_response.status_code == 200 else {"status": "unhealthy", "message": "Health endpoint failed"}
        
        return {
            "server_running": True,
            "root_info": root_info,
            "health_info": health_info
        }
    except requests.exceptions.RequestException as e:
        return {"server_running": False, "error": str(e)}

def send_text_message(server_url: str, text: str, parameters: Dict[str, Any] = None) -> Dict[str, Any]:
    try:
        payload = {"message": text}
        response = requests.post(f"{server_url}/chat/text", json=payload, headers={"Content-Type": "application/json"}, timeout=30)
        
        if response.status_code == 200:
            return {"success": True, "data": response.json()}
        else:
            return {"success": False, "error": f"HTTP {response.status_code}: {response.text}"}
    except requests.exceptions.RequestException as e:
        return {"success": False, "error": str(e)}

def send_audio_message(server_url: str, audio_data: bytes) -> Dict[str, Any]:
    try:
        files = {'audio': ('audio.wav', audio_data, 'audio/wav')}
        response = requests.post(f"{server_url}/chat/audio", files=files, timeout=60)
        
        if response.status_code == 200:
            return {"success": True, "data": response.json()}
        else:
            return {"success": False, "error": f"HTTP {response.status_code}: {response.text}"}
    except requests.exceptions.RequestException as e:
        return {"success": False, "error": str(e)}

def record_audio(sample_rate: int = AUDIO_SAMPLE_RATE) -> Optional[bytes]:
    if not AUDIO_RECORDING_AVAILABLE:
        st.error("Audio recording not available. Please install sounddevice.")
        return None
    try:
        duration = 10
        st.info(" Recording will last up to 10 seconds. Speak now!")
        audio_data = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=AUDIO_CHANNELS, dtype=np.float32)
        sd.wait()
        
        audio_int16 = (audio_data * 32767).astype(np.int16)
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, 'wb') as wav_file:
            wav_file.setnchannels(AUDIO_CHANNELS)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio_int16.tobytes())
        return wav_buffer.getvalue()
    except Exception as e:
        st.error(f"Error recording audio: {str(e)}")
        return None

def main():
    st.set_page_config(page_title="Audio Support Agent Tester", layout="wide", initial_sidebar_state="expanded")
    init_session_state()
    
    st.title(" Audio Customer Support Agent Tester")
    
    with st.sidebar:
        st.header(" Configuration")
        server_url = st.text_input("API Server URL", value=st.session_state.server_url)
        st.session_state.server_url = server_url
        
        if st.button("🔄 Check Server Status"):
            with st.spinner("Checking server..."):
                st.session_state.server_status = check_server_status(server_url)
        
        if st.session_state.server_status != "Unknown":
            status = st.session_state.server_status
            if isinstance(status, dict) and status.get("server_running"):
                st.success(" Server is running")
            else:
                st.error(" Server not accessible")
                if status.get("error"):
                    st.error(f"Error: {status['error']}")
    
    tab1, tab2, tab3 = st.tabs([" Text Chat", " Audio Chat", " Health Monitor"])
    
    with tab1:
        st.header(" Text Chat Interface")
        user_message = st.text_input("Your message:", placeholder="Ask about returns, shipping, support, etc.", key="text_input")
        
        if st.button("Send Message", type="primary", key="send_text_btn") and user_message:
            with st.spinner("Sending message..."):
                result = send_text_message(server_url, user_message)
            
            timestamp = datetime.now().strftime("%H:%M:%S")
            st.session_state.chat_history.append({"timestamp": timestamp, "user": user_message, "result": result})
        
        if st.session_state.chat_history:
            st.subheader(" Conversation History")
            for chat in reversed(st.session_state.chat_history[-10:]):
                with st.container():
                    st.markdown(f"**[{chat['timestamp']}] You:** {chat['user']}")
                    
                    if chat['result']['success']:
                        data = chat['result']['data']
                        st.markdown(f"**Agent:** {data.get('response_text', 'No response')}")
                        
                        if 'audio_response' in data:
                            audio_bytes = base64.b64decode(data['audio_response'])
                            st.audio(audio_bytes, format="audio/mpeg")
                            
                        if 'processing_time_ms' in data:
                            st.caption(f"Processing time: {data['processing_time_ms']}ms")
                    else:
                        st.error(f" Error: {chat['result']['error']}")
                    st.divider()
            
            if st.button(" Clear Chat History"):
                st.session_state.chat_history = []
                st.rerun()
    
    with tab2:
        st.header(" Audio Chat Interface")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader(" Audio Input")
            if AUDIO_RECORDING_AVAILABLE:
                if st.button(" Record Audio", key="start_recording", type="primary"):
                    with st.spinner("Recording for 10 seconds... Speak now!"):
                        st.session_state.audio_data = record_audio()
                    if st.session_state.audio_data:
                        st.success(" Recording completed!")
            else:
                st.warning(" Audio recording not available. Install sounddevice to record audio.")
            
            if st.session_state.audio_data:
                st.audio(st.session_state.audio_data, format='audio/wav')
            
            st.markdown("**Or upload an audio file:**")
            uploaded_file = st.file_uploader("Choose audio file", type=['wav', 'mp3', 'ogg', 'flac'])
            
            if uploaded_file:
                st.session_state.audio_data = uploaded_file.read()
                st.audio(st.session_state.audio_data)
        
        with col2:
            st.subheader(" Audio Output")
            if st.session_state.audio_data:
                if st.button(" Send Audio to Agent", type="primary"):
                    with st.spinner("Processing audio... This may take a while."):
                        result = send_audio_message(server_url, st.session_state.audio_data)
                    
                    if result['success']:
                        st.success(" Audio processed successfully!")
                        data = result['data']
                        
                        if 'audio_response' in data:
                            audio_bytes = base64.b64decode(data['audio_response'])
                            st.audio(audio_bytes, format="audio/mpeg")
                            
                        if 'transcript' in data:
                            st.markdown("### Transcript")
                            st.markdown(f"**User:** {data['transcript'].get('user_input', '')}")
                            st.markdown(f"**Agent:** {data['transcript'].get('agent_response', '')}")
                            
                        if 'processing_time_ms' in data:
                            st.caption(f"Processing time: {data['processing_time_ms']}ms")
                    else:
                        st.error(f" Error: {result['error']}")
            else:
                st.info("👆 Record or upload audio first")
                
    with tab3:
        st.header(" Health Monitor")
        if st.button("🔄 Refresh Status"):
            with st.spinner("Checking component health..."):
                st.session_state.server_status = check_server_status(server_url)
                
        status = st.session_state.server_status
        if isinstance(status, dict) and status.get("server_running"):
            st.success("Server is healthy and responding.")
            st.json(status)
        elif status != "Unknown":
            st.error("Server is not running or unreachable.")

if __name__ == "__main__":
    main()