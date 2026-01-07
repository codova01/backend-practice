import os
import re
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from youtube_transcript_api import YouTubeTranscriptApi
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(title="YouTube Video Summarizer")
templates = Jinja2Templates(directory="templates")

# Configure Gemini API
GENI_API_KEY = os.getenv("GEMINI_API_KEY")
if GENI_API_KEY:
    genai.configure(api_key=GENI_API_KEY)
else:
    print("Warning: GEMINI_API_KEY not found in environment variables.")

class VideoRequest(BaseModel):
    url: str

class SummaryResponse(BaseModel):
    video_id: str
    transcript: str
    summary: str

def extract_video_id(url: str) -> str:
    """
    Extracts the video ID from various YouTube URL formats.
    """
    patterns = [
        r'(?:v=|\/)([0-9A-Za-z_-]{11})(?:&|#|\?|$)',  # Standard and Shorts
        r'youtu\.be\/([0-9A-Za-z_-]{11})(?:\?|#|$)'   # Shortened youtu.be
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

@app.post("/summarize", response_model=SummaryResponse)
async def summarize_video(request: VideoRequest):
    video_id = extract_video_id(request.url)
    if not video_id:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL")

    try:
        # Get transcript
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        full_transcript = " ".join([item['text'] for item in transcript_list])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not retrieve transcript: {str(e)}")

    if not GENI_API_KEY:
        raise HTTPException(status_code=500, detail="Gemini API key not configured")

    try:
        # Use Gemini to summarize
        model = genai.GenerativeModel("gemini-1.5-flash")
        prompt = f"Please summarize the following YouTube video transcript in a concise way with bullet points. Focus on the main points and key takeaways:\n\n{full_transcript}"
        
        response = model.generate_content(prompt)
        summary = response.text
        
        return SummaryResponse(
            video_id=video_id,
            transcript=full_transcript[:1000] + "..." if len(full_transcript) > 1000 else full_transcript,
            summary=summary
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating summary: {str(e)}")

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
