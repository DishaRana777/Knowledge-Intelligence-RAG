
import re
import os
from pypdf import PdfReader


def extract_and_clean_pdf(pdf_path):
    pdf_filename = os.path.basename(pdf_path)
    reader = PdfReader(pdf_path)

    cleaned_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text()

        if raw_text:
            clean_text = re.sub(r'[ \t]+', ' ', raw_text)
            clean_text = re.sub(r'\n{3,}', '\n\n', clean_text)
            clean_text = clean_text.strip()

            cleaned_pages.append({
                "source": pdf_filename,
                "page": page_number,
                "text": clean_text
            })

    return cleaned_pages


def combine_pages(cleaned_pages):
    full_text = ""
    page_positions = []

    for page in cleaned_pages:
        start = len(full_text)
        full_text += page["text"] + "\n"
        end = len(full_text)

        page_positions.append({
            "page": page["page"],
            "start": start,
            "end": end
        })

    return full_text, page_positions


def create_chunks(full_text, page_positions,
                  pdf_filename, chunk_size=500, overlap=100):

    chunks = []
    start = 0

    while start < len(full_text):
        end = min(start + chunk_size, len(full_text))
        chunk_text = full_text[start:end]

        pages = [
            p["page"] for p in page_positions
            if p["start"] < end and p["end"] > start
        ]

        if pages:
            chunks.append({
                "source": pdf_filename,
                "start_page": min(pages),
                "end_page": max(pages),
                "text": chunk_text
            })

        start += chunk_size - overlap

    return chunks


def process_pdf(pdf_path, chunk_size=500, overlap=100):
    cleaned_pages = extract_and_clean_pdf(pdf_path)

    full_text, page_positions = combine_pages(cleaned_pages)

    pdf_filename = os.path.basename(pdf_path)

    chunks = create_chunks(
        full_text,
        page_positions,
        pdf_filename,
        chunk_size,
        overlap
    )

    print("Pages processed:", len(cleaned_pages))
    print("Combined characters:", len(full_text))
    print("Total chunks:", len(chunks))

    return chunks
