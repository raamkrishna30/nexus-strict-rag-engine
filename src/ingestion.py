from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from PIL import Image
import easyocr
import numpy as np
from config import CHUNK_SIZE, CHUNK_OVERLAP

def extract_text_from_file(uploaded_file):
    """Extract raw text from uploaded PDF or Image files."""
    file_name = uploaded_file.name.lower()
    text = ""

    if file_name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    elif file_name.endswith((".png", ".jpg", ".jpeg")):
        image = Image.open(uploaded_file).convert("RGB")
        img_np = np.array(image)
        reader = easyocr.Reader(["en"], gpu=False)
        results = reader.readtext(img_np, detail=0)
        text = " ".join(results)

    return text.strip()

def chunk_text(text):
    """Split text into overlapping chunks for optimal vector indexing."""
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_text(text)
