import numpy as np
from embedding import generate_embeddings
import json


def retrive_chunk(question, doc_dir):
    ques_embedding = generate_embeddings([question])[0]
    with open(doc_dir/"embeddings.json", "r", encoding="utf-8") as f:
        embeddings=json.load(f)

    embeddings = np.array(embeddings)
    ques_embedding = np.array(ques_embedding)

    scores= embeddings @ ques_embedding

    indices = np.argsort(scores)[::-1][:5]

    with open(doc_dir/"chunks.json","r", encoding="utf-8") as f:
        chunks=np.array(json.load(f))

    return chunks[indices].tolist()