# Audio Customer Support Agent

An AI-based customer support system that can answer user queries using both **voice and text**.

---

## 🚀 Features
- Speech-to-Text (STT) using Whisper  
- Retrieval-Augmented Generation (RAG) using ChromaDB  
- Text-to-Speech (TTS) using Edge-TTS  
- Supports both audio and text queries  
- Generates short, clear, and relevant answers  

---

## ⚙️ How It Works
**Audio Input → Text (Whisper) → RAG Search → Answer → Voice Output**

---

## 🧠 Implementation
- Implemented RAG search using ChromaDB to retrieve relevant documents  
- Converted user audio input into text using Whisper  
- Generated concise answers from the knowledge base  
- Converted final responses into speech using Edge-TTS  
- Built a complete end-to-end pipeline from input to output  

---

## 🎥 Demo Flow
1. User provides a query (audio or text)  
2. System converts audio into text  
3. RAG searches the knowledge base  
4. System returns the answer in **both text and voice**  

---

## 🎯 Example

**Input (Voice/Text):**  
What is your return policy?

**Text Output:**  
We offer a 30-day return policy for all products.

**Voice Output:**  
"Question: What is your return policy? Answer: We offer a 30-day return policy for all products."

---

## 📂 Project Structure
- `src/stt` → Speech-to-Text module  
- `src/llm` → RAG + agent logic  
- `src/tts` → Text-to-Speech module  
- `src/pipeline.py` → Complete workflow  
- `main.py` → Entry point  

---

## ▶️ Run the Project
```bash
python3 main.py


##🛠 Tech Stack
Python
Whisper (Speech-to-Text)
ChromaDB (RAG / Vector Database)
Edge-TTS (Text-to-Speech)


##📌 Conclusion

This project demonstrates how to build an end-to-end AI customer support system that processes user queries in both audio and text formats. It uses RAG to retrieve accurate information and provides responses in a clear, user-friendly way through both text and voice output.
