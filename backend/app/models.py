from pydantic import BaseModel
from typing import List, Optional

class UploadResponse(BaseModel):
    job_id: str

class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: float
    result_id: Optional[str] = None
    error: Optional[str] = None

class AnalysisResult(BaseModel):
    id: str
    tonic: str
    mode: str
    solfa_sequence: List[str]
    midi_sequence: List[int]
