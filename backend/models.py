from typing import Literal

from pydantic import BaseModel, Field

from backend.config import MAX_QUESTIONS

QuestionType = Literal["mcq", "true_false", "fill_blank"]
Difficulty = Literal["easy", "medium", "hard"]


class QuizRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=300)
    num_questions: int = Field(default=5, ge=1, le=MAX_QUESTIONS)
    difficulty: Difficulty = "medium"
    question_types: list[QuestionType] = Field(default=["mcq"], min_length=1)
    doc_ids: list[str] | None = None


class Source(BaseModel):
    document: str
    chapter: str = ""
    section: str = ""
    page: int
    quote: str


class Question(BaseModel):
    type: QuestionType
    question: str
    options: list[str]
    answer: str
    explanation: str
    source: Source


class QuizResponse(BaseModel):
    topic: str
    questions: list[Question]
    message: str = ""
    trace: list[str] = []


# --- What the LLM fills in -------------------------------------------------


class SearchQueries(BaseModel):
    queries: list[str] = Field(description="Three short, different search queries")


class PassageGrade(BaseModel):
    relevant_ids: list[str] = Field(description="IDs of passages that teach the topic, e.g. S2")


class DraftQuestion(BaseModel):
    type: QuestionType
    question: str
    options: list[str] = Field(description="4 for mcq; True, False for true_false; empty otherwise")
    answer: str = Field(description="For mcq and true_false, an exact copy of the right option")
    explanation: str = Field(description="One or two sentences on why the answer is right")
    source_id: str = Field(description="ID of the passage used, e.g. S2")
    quote: str = Field(description="Sentence copied word for word from that passage as proof")


class DraftQuiz(BaseModel):
    questions: list[DraftQuestion]


class Solution(BaseModel):
    number: int
    answer: str = Field(description="Your answer, using only the passage")
    answerable: bool = Field(description="False if the passage does not settle the question")
    single_answer: bool = Field(description="False if more than one option could be right")


class Solutions(BaseModel):
    solutions: list[Solution]
