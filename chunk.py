from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Chunk:
    _id: int
    text: str
    count: int
    embedding: Optional[List[float]] = None
