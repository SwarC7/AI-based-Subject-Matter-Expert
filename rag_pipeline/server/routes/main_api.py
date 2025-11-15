from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from rag_pipeline.server.routes import chat, quiz, report, explain, reasoning
from rag_pipeline.server.routes.conversation import router as conversation_router
from dotenv import load_dotenv
load_dotenv()

# Import the prompt_integration separately to avoid circular imports
from rag_pipeline.prompts.integration import prompt_integration
# Import profanity filter for global use
from rag_pipeline.utils.profanity_filter import is_safe_input


app = FastAPI(title="SME Agent API")

# Add CORS middleware to allow requests from the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # Expose the headers that frontend might need to access
    expose_headers=["Access-Control-Allow-Origin"]
)

app.include_router(chat.router)
app.include_router(quiz.router)
app.include_router(report.router)
app.include_router(reasoning.router)
app.include_router(explain.router)
app.include_router(conversation_router)  # Include the minimal conversation routes for session management

@app.get("/")
def root():
    return {"message": "SME Agent Running 🚀"}

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "SME Agent API"}

# Global profanity check function
def check_profanity_global(text: str):
    """Global function to check profanity across the application."""
    if not is_safe_input(text):
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="Input contains profanity. Please try again without offensive language.")
