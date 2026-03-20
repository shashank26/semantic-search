from typing import Generator, List

from chunk import Chunk


def batch_chunks(
    chunk_stream: Generator[Chunk, None, None], batch_size: int = 32
) -> Generator[List[Chunk], None, None]:

    batch: List[Chunk] = []

    for chunk in chunk_stream:
        batch.append(chunk)

        if len(batch) == batch_size:
            yield batch
            batch = []

    if batch:
        yield batch
