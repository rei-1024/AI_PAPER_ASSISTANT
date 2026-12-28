"""离线建库：MD5 去重 → 解析清洗 → 切分 → 向量化入库 → 记录 MD5"""
import hashlib
import re
import tempfile
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config_data as config


def get_md5(data: bytes) -> str:
    """内容相同的文件，MD5 相同（和文件名无关）"""
    return hashlib.md5(data).hexdigest()


def is_processed(md5: str) -> bool:
    if not config.MD5_FILE.exists():
        return False
    return md5 in config.MD5_FILE.read_text(encoding="utf-8").split()


def save_md5(md5: str) -> None:
    with config.MD5_FILE.open("a", encoding="utf-8") as f:
        f.write(md5 + "\n")


def remove_references(docs):
    """丢掉参考文献列表；后面如果有 Appendix 标题，从那里开始继续保留"""
    ref = re.compile(r"^\s*(\d+\.?\s*)?(References|REFERENCES)\s*$", re.MULTILINE)
    appendix = re.compile(r"^\s*(Appendix|APPENDIX)\b", re.MULTILINE)
    result = []
    skipping = False  # 是否正处在参考文献部分
    for doc in docs:
        text = doc.page_content
        if skipping:
            match = appendix.search(text)
            if not match:
                continue
            text = text[match.start():]
            skipping = False
        else:
            match = ref.search(text)
            if match:
                text, rest = text[:match.start()], text[match.end():]
                back = appendix.search(rest)  # 附录和参考文献在同一页
                if back:
                    text += rest[back.start():]
                else:
                    skipping = True
        if text.strip():
            doc.page_content = text
            result.append(doc)
    return result


def parse_and_split(data: bytes, file_name: str):
    """PDF 字节 → 带文件名和页码的文本段"""
    # PyPDFLoader 只能读磁盘上的文件，所以先写到临时目录
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "paper.pdf"
        path.write_bytes(data)
        docs = PyPDFLoader(str(path)).load()

    docs = remove_references(docs)
    for doc in docs:
        # page 从 0 开始，保存时 +1，之后引用页码可以直接用
        doc.metadata = {"file_name": file_name, "page": doc.metadata["page"] + 1}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)


def get_vector_store(embeddings=None):
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings or DashScopeEmbeddings(model=config.EMBEDDING_MODEL),
        persist_directory=str(config.CHROMA_DIR),
    )


def add_pdf(data: bytes, file_name: str, store=None) -> str:
    """入库一篇论文，返回结果说明（网页上也会用到）"""
    md5 = get_md5(data)
    if is_processed(md5):
        return f"跳过：{file_name} 已经处理过"

    chunks = parse_and_split(data, file_name)
    if not chunks:
        return f"失败：{file_name} 没有提取到文字（可能是扫描版）"

    store = store or get_vector_store()
    # 固定 id：中途失败后重跑会覆盖，不会重复入库
    store.add_documents(chunks, ids=[f"{md5}-{i}" for i in range(len(chunks))])
    save_md5(md5)  # 放在最后：入库成功才记录
    return f"完成：{file_name}，共 {len(chunks)} 段"


if __name__ == "__main__":
    pdfs = list(config.PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        print("请先把 PDF 放进", config.PAPERS_DIR)
    for pdf_path in pdfs:
        print(add_pdf(pdf_path.read_bytes(), pdf_path.name))
