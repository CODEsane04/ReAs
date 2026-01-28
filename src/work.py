import os
import json

import pdfplumber

# nlp tokenization
import nltk
from nltk.tokenize import sent_tokenize
nltk.download("punkt")
nltk.download('punkt_tab')

#sentence -> embeddings
from sentence_transformers import SentenceTransformer

#numerical and vector operations
import numpy as np

#vector similarity search
import faiss

#tokenize any corpus into sentences
def tokenize_to_sentences(corpus) :
    sentences = nltk.sent_tokenize(corpus)

    return sentences
