from pydantic import BaseModel, Field
from typing import List, Optional

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=10)

class Source(BaseModel):
    page: int
    score: float
    text: str

class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    disclaimer: str
