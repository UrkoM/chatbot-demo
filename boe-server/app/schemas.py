from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum


class AlarmType(str, Enum):
    KEYWORD = "keyword"
    ENTITY = "entity"
    TOPIC = "topic"
    PATTERN = "pattern"


class Alarm(BaseModel):
    id: str
    name: str
    type: AlarmType
    value: str
    description: Optional[str] = None


class SummarizeRequest(BaseModel):
    document_url: Optional[str] = None
    max_summary_length: int = Field(2000, ge=500, le=10000)
    language: str = "es"
    include_entities: bool = True


class SectionSummary(BaseModel):
    title: str
    pages: str
    summary: str
    key_points: List[str]


class EntityList(BaseModel):
    companies: List[str] = []
    people: List[str] = []
    places: List[str] = []
    legal_references: List[str] = []


class DocumentSummary(BaseModel):
    document_title: str
    publication_date: Optional[str] = None
    total_pages: int
    executive_summary: str
    key_points: List[str]
    sections: List[SectionSummary]
    entities: EntityList
    processing_info: Dict[str, Any] = {}


class AlarmCheckRequest(BaseModel):
    document_url: Optional[str] = None
    alarms: List[Alarm]
    context_length: int = Field(500, ge=100, le=2000)


class AlarmMatch(BaseModel):
    alarm_id: str
    alarm_name: str
    alarm_type: AlarmType
    matched_text: str
    context: str
    page_numbers: List[int]
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    explanation: str


class AlarmCheckResult(BaseModel):
    document_title: str
    total_pages: int
    alarms_checked: int
    total_matches: int
    matches: List[AlarmMatch]
    summary: str
    processing_info: Dict[str, Any] = {}


class ExtractRequest(BaseModel):
    document_url: Optional[str] = None
    ocr: bool = True


class PageText(BaseModel):
    page_number: int
    text: str
    char_count: int


class ExtractResult(BaseModel):
    document_title: str
    total_pages: int
    pages_with_text: int
    pages: List[PageText]
    full_text: str
    processing_info: Dict[str, Any] = {}
