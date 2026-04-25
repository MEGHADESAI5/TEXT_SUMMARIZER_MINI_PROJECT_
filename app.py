from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
import re
import uvicorn
from pathlib import Path
import os

# FORCE CPU ONLY - Disable CUDA completely
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_USE_CUDA_DSA"] = "0"

# Initialize FastAPI app
app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
model = None
tokenizer = None
device = torch.device("cpu")  # Force CPU

# Load model on startup
@app.on_event("startup")
async def load_model():
    global model, tokenizer
    
    try:
        print("Loading tokenizer...")
        tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")
        
        print("Loading model...")
        # Force CPU and disable any GPU optimizations
        model = T5ForConditionalGeneration.from_pretrained(
            "./saved_summary_model",
            torch_dtype=torch.float32  # Use float32 for CPU stability
        )
        model.to(device)
        model.eval()
        
        print(f"Model loaded successfully on {device}!")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None
        tokenizer = None

# Request model
class DialogueInput(BaseModel):
    dialogue: str

# Clean text function
def clean_text(text):
    if not text:
        return ""
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.strip()
    return text

# Summarization function
def summarize(text):
    global model, tokenizer
    
    if model is None or tokenizer is None:
        return "Model not loaded. Please check if model exists in './saved_summary_model'"
    
    try:
        # Clean text
        text = clean_text(text)
        
        if len(text) < 10:
            return "Please enter more text (at least 10 characters)"
        
        # Tokenize
        inputs = tokenizer(
            text,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Generate summary with STRONG anti-repetition parameters
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=80,                    # Reduced from 150
                min_length=15,                    # Reduced
                num_beams=6,                      # Increased beams for better quality
                early_stopping=True,
                no_repeat_ngram_size=3,           # Block any 3-word repetition
                repetition_penalty=3.0,           # Strong penalty for repetition
                temperature=0.5,                  # Lower = more focused
                do_sample=False,
                length_penalty=0.8,               # Slightly shorter summaries
                num_return_sequences=1
            )
        
        # Decode
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Advanced post-processing to remove repetitions
        sentences = summary.split('. ')
        unique_sentences = []
        for sent in sentences:
            if sent not in unique_sentences:
                unique_sentences.append(sent)
        summary = '. '.join(unique_sentences)
        
        # Remove duplicate phrases within same sentence
        words = summary.split()
        cleaned_words = []
        for i, word in enumerate(words):
            if i < 2:
                cleaned_words.append(word)
            elif word != words[i-1] and word != words[i-2]:
                cleaned_words.append(word)
        summary = ' '.join(cleaned_words)
        
        return summary if summary else "Could not generate summary"
        
    except Exception as e:
        print(f"Summarization error: {e}")
        return f"Error: {str(e)}"
        
        # Tokenize
        inputs = tokenizer(
            text,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Generate summary (no .to(device) needed, already on CPU)
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=150,
                min_length=30,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3
            )
        
        # Decode
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return summary if summary else "Could not generate summary"
        
    except Exception as e:
        print(f"Summarization error: {e}")
        return f"Error: {str(e)}"

# API Endpoints
@app.post("/summarize")
async def create_summary(dialogue_input: DialogueInput):
    if not dialogue_input.dialogue or len(dialogue_input.dialogue.strip()) == 0:
        raise HTTPException(status_code=400, detail="Empty text provided")
    
    summary = summarize(dialogue_input.dialogue)
    
    return {
        "summary": summary,
        "status": "success"
    }

@app.get("/")
async def home():
    # Read HTML file
    html_file = Path(__file__).parent / "index.html"
    
    if html_file.exists():
        with open(html_file, "r", encoding="utf-8") as f:
            html_content = f.read()
        return HTMLResponse(content=html_content)
    else:
        return HTMLResponse(content=f"""
        <html>
        <head><title>Text Summarizer</title></head>
        <body>
            <h1>Text Summarizer</h1>
            <p>Please create index.html file in the project directory.</p>
            <p>Current path: {html_file}</p>
        </body>
        </html>
        """)

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(device)
    }

# Run the app
if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=False
    )