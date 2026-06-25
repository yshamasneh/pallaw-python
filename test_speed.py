import time
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

print("Loading model...")
model = SentenceTransformer('intfloat/multilingual-e5-base')

# Embedding time
start = time.time()
model.encode(['query: ما هي حقوق العامل عند الفصل التعسفي؟'])
emb_time = round((time.time()-start)*1000)
print(f'Embedding time: {emb_time} ms')

# FAISS time
index = faiss.read_index('vector_data/law_index.faiss')
vec = np.random.rand(1, 768).astype('float32')
start = time.time()
index.search(vec, 20)
faiss_time = round((time.time()-start)*1000)
print(f'FAISS time: {faiss_time} ms') 