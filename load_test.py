from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

pdf_path = Path(__file__).parent / "papers" / "Attention is all you need.pdf"
docs = PyPDFLoader(str(pdf_path)).load()

splitter = RecursiveCharacterTextSplitter(
  chunk_size=500,
  chunk_overlap=100
)
chunks = splitter.split_documents(docs)
print("片段 A 的结尾")
print(chunks[0].page_content[-100:])

print("片段 B 的开头")
print(chunks[1].page_content[:100])

print("页数：", len(docs), "段数：", len(chunks))

for chunk in chunks[:10]:
    print("=" * 40)
    print("第", chunk.metadata["page"] + 1, "页")
    print(chunk.page_content)

