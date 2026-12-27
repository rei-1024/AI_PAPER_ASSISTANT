import re
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def remove_references(docs):
    """遇到单独成行的 References 标题，就丢掉它和后面的所有内容"""
    pattern = re.compile(r"^\s*(\d+\.?\s*)?(References|REFERENCES)\s*$", re.MULTILINE)
    result = []
    for doc in docs:
        match = pattern.search(doc.page_content)
        if match:
            print("在第", doc.metadata["page"] + 1, "页找到参考文献")
            doc.page_content = doc.page_content[:match.start()]  # 只留标题之前的部分
            if doc.page_content.strip():
                result.append(doc)
            return result
        result.append(doc)
    print("没有找到参考文献标题")
    return result


papers_dir = Path(__file__).parent / "papers"
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks = []

for pdf_path in papers_dir.glob("*.pdf"):    # 找出文件夹里所有 PDF
    print("正在处理：", pdf_path.name)
    docs = PyPDFLoader(str(pdf_path)).load()
    docs = remove_references(docs)
    chunks += splitter.split_documents(docs)  # 切好的段落加进总列表

print("总段数：", len(chunks))

for chunk in chunks[:2] + chunks[-2:]:   # 看开头两段和结尾两段
    print("=" * 40)
    print("第", chunk.metadata["page"] + 1, "页，长度", len(chunk.page_content))
    print(chunk.page_content)