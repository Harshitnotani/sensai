import os
from typing import Optional

import httpx
import openai
# Import whisper for local transcription
import whisper
from config import HOST, OPENAI_API_KEY, PORT
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Sensai Voice Backend")

# Initialize OpenAI client
openai.api_key = OPENAI_API_KEY

# Add CORS middleware to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/recognize-intent")
async def recognize_intent(text: str):
    """
    Recognize user intent using GPT-based model.
    """
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OpenAI API key not configured.")

    try:
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an intent recognition system. Based on the user's utterance, identify their primary intent from the following options: sign-up, join-course, submit-offline. If no clear intent is recognized, respond with 'none'."},
                {"role": "user", "content": text}
            ],
            max_tokens=10,
            temperature=0.0,
        )
        intent = response.choices[0].message.content.strip().lower()
        return {"intent": intent}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Intent recognition failed: {str(e)}")

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """
    Transcribe audio file using local Whisper model
    """
    if not file.content_type.startswith('audio/'):
        raise HTTPException(status_code=400, detail="File must be an audio file")
    try:
        # Save uploaded file to a temporary location
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # Load whisper model (small for speed, change to 'base' or 'medium' for better accuracy)
        model = whisper.load_model("small")
        result = model.transcribe(tmp_path)

        # Clean up temp file
        os.remove(tmp_path)

        return {"text": result.get("text", "")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
