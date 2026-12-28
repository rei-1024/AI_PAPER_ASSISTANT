"""在线问答：问题向量化 → 检索 → 拼提示词 → Qwen 回答（带页码引用）"""
from langchain_community.chat_models.tongyi import ChatTongyi

import config_data as config
from knowledge_base import get_vector_store

PROMPT = """You answer questions about research papers.
Use only the sources below. Cite them like [1] after each claim.
If the sources do not contain the answer, say you could not find it in the paper.
Reply in the same language as the question.

Sources:
{sources}

Question: {question}"""


def list_papers(store):
    """向量库里有哪些论文"""
    metadatas = store.get(include=["metadatas"])["metadatas"]
    return sorted({m["file_name"] for m in metadatas})


def answer(question: str, file_name: str, store=None, llm=None):
    """返回 (回答, 引用来源列表)，网页上也会用到"""
    store = store or get_vector_store()
    # 只在选中的那篇论文里检索
    docs = store.similarity_search(question, k=config.TOP_K, filter={"file_name": file_name})
    if not docs:
        return "No content found for this paper.", []

    sources = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, 1))
    llm = llm or ChatTongyi(model=config.LLM_MODEL)
    reply = llm.invoke(PROMPT.format(sources=sources, question=question))
    # 文件名和页码由代码给出，不让模型自己写，避免编造
    cites = [f"[{i}] {d.metadata['file_name']}, p.{d.metadata['page']}" for i, d in enumerate(docs, 1)]
    return reply.content, cites


if __name__ == "__main__":
    store = get_vector_store()
    papers = list_papers(store)
    if not papers:
        raise SystemExit("向量库是空的，请先运行 python knowledge_base.py")
    for i, name in enumerate(papers, 1):
        print(i, name)
    name = papers[int(input("选择论文编号：")) - 1]
    while question := input("\n问题（直接回车退出）：").strip():
        text, cites = answer(question, name, store)
        print(text)
        print("\nRetrieved sources:", *cites, sep="\n  ")
