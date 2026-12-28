"""配置：所有可调参数都放在这里"""
from pathlib import Path

BASE_DIR = Path(__file__).parent
PAPERS_DIR = BASE_DIR / "papers"            # 命令行建库时读取的文件夹
CHROMA_DIR = BASE_DIR / "chroma_db"         # 向量库保存位置
MD5_FILE = BASE_DIR / "md5.txt"             # 文件的指纹

COLLECTION_NAME = "papers"
EMBEDDING_MODEL = "text-embedding-v4"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
LLM_MODEL = "qwen-plus"
TOP_K = 4                                   # 每次检索几段

