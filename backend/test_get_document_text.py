from app.rag import get_document_text

filename = "resume_sample_student8ea47e04a8fe67e6b7acff0000376a3b.pdf"
text = get_document_text(filename)
print("Filename:", filename)
print("Length of returned text:", len(text))
print("Start of text:", repr(text[:100]))
