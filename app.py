"""网页界面：python -m streamlit run app.py"""
import streamlit as st

from knowledge_base import add_pdf, get_vector_store
from rag import answer, list_papers

st.set_page_config(page_title="AI Paper Reading Assistant")
st.title("AI Paper Reading Assistant")


@st.cache_resource  # 向量库只创建一次，不用每次刷新都重建
def load_store():
    return get_vector_store()


try:
    store = load_store()
except Exception as e:
    st.error(f"Could not open the vector store. Check DASHSCOPE_API_KEY.\n\n{e}")
    st.stop()

# 左侧：上传和选择论文
with st.sidebar:
    files = st.file_uploader("Upload papers (PDF)", type="pdf", accept_multiple_files=True)
    if st.button("Add to library", disabled=not files):
        for f in files:
            with st.spinner(f"Indexing {f.name}..."):
                try:
                    st.write(add_pdf(f.getvalue(), f.name, store))
                except Exception as e:
                    st.error(f"{f.name}: {e}")

    papers = list_papers(store)
    paper = st.selectbox("Paper", papers) if papers else None

if not paper:
    st.info("Upload a PDF in the sidebar to start.")
    st.stop()

# 每篇论文单独保存页面上的问答记录（只用于显示，不传给模型）
history = st.session_state.setdefault("history", {}).setdefault(paper, [])


def show(item):
    question, text, cites = item
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        st.markdown(text)
        if cites:
            with st.expander("Retrieved sources"):
                for cite in cites:
                    st.text(cite)


for item in history:
    show(item)

if question := st.chat_input(f"Ask about {paper}"):
    try:
        with st.spinner("Searching the paper..."):
            text, cites = answer(question, paper, store)
    except Exception as e:
        st.error(f"Could not get an answer: {e}")
    else:
        history.append((question, text, cites))
        show(history[-1])
