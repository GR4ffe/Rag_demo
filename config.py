"""项目配置（方案一：简单常量配置）。

保持最小改动：把 app.py 顶部的配置区挪到这里，app.py 通过 import 引用。
"""

#=======================配置区=========================
CHUNK_SIZE = 3000
CHUNK_OVERLAP = 300
CHROMA_COLLECTION_NAME = "rag_demo"
OLLAMA_BASE_URL = "http://localhost:11434"
TOP_K = 5  # query 时取最相关的 5 段
PREVIEW_CHARS = 350  # 打印每段 chunk 的前多少字符用于预览
ANSWER_MAX_CONTEXT_CHARS = 18000  # 给 LLM 的上下文上限（简单截断，后续可改为更智能）

# OCR 配置（尽量不影响现有流程：默认只对“疑似图片页”补 OCR）
ENABLE_OCR = True
OCR_MIN_TEXT_CHARS = 50  # 页内抽取文本少于该阈值，就尝试 OCR
OCR_LANG = "chi_sim+eng"  # 你的课件是英文，用 eng；如需要中英混合可改为 "chi_sim+eng"（前提是本机装了对应语言包）

# Windows: 显式指定 tesseract.exe 路径，避免依赖 PATH
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
