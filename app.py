import argparse
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama

import os
from dotenv import load_dotenv

# 读取 .env（如不存在则只使用默认值）
load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    try:
        return int(v)
    except ValueError:
        return default


#=======================配置区（来自 .env，可覆盖默认）=========================
CHUNK_SIZE = _env_int("CHUNK_SIZE", 3000)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 300)
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag_demo")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
TOP_K = _env_int("TOP_K", 5)  # query 时取最相关的 5 段
PREVIEW_CHARS = _env_int("PREVIEW_CHARS", 350)  # 打印每段 chunk 的前多少字符用于预览
ANSWER_MAX_CONTEXT_CHARS = _env_int("ANSWER_MAX_CONTEXT_CHARS", 18000)

# OCR 配置
ENABLE_OCR = _env_bool("ENABLE_OCR", True)
OCR_MIN_TEXT_CHARS = _env_int("OCR_MIN_TEXT_CHARS", 10)
OCR_LANG = os.getenv("OCR_LANG", "eng")
TESSERACT_CMD = os.getenv("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")

# OCR (route B): PyMuPDF render + Tesseract
import io
import fitz  # pymupdf
from PIL import Image
import pytesseract

# Windows: 显式指定 tesseract.exe 路径，避免依赖 PATH
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

#=======================主程序区=========================

def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal RAG demo (Step 1: CLI skeleton)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent / "data",
        help="Folder containing source documents (default: ./data)",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=Path(__file__).parent / "chroma_db",
        help="Folder to persist Chroma DB (default: ./chroma_db)",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="gemma3:12b",
        help="Ollama chat model name (default: gemma3:12b)",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default="nomic-embed-text",
        help="Ollama embedding model name (default: nomic-embed-text)",
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ingest", action="store_true", help="Ingest documents into Chroma")
    mode.add_argument("--query", type=str, help="Ask a question using the RAG pipeline")

    args = parser.parse_args()

    print("=== RAG Demo (Step 5: retrieve + generate) ===")
    print(f"data_dir     = {args.data_dir}")
    print(f"db_dir       = {args.db_dir}")
    print(f"llm_model    = {args.llm_model}")
    print(f"embed_model  = {args.embed_model}")
    print(f"chunk_size   = {CHUNK_SIZE}")
    print(f"overlap      = {CHUNK_OVERLAP}")
    print(f"collection   = {CHROMA_COLLECTION_NAME}")
    print(f"ollama_url   = {OLLAMA_BASE_URL}")
    print(f"top_k        = {TOP_K}")

    if args.ingest:
        if not args.data_dir.exists():
            raise SystemExit(f"data_dir does not exist: {args.data_dir}")
        ingest_pdfs(args.data_dir, args.db_dir, args.embed_model)
        print("Next step will: retrieve -> call Ollama -> answer")
    else:
        query_text = args.query
        query_and_answer(query_text, args.db_dir, args.embed_model, args.llm_model)


#=======================处理区=========================

def build_context(results) -> tuple[str, list[tuple[str | None, int | None, float | None]]]:
    # results: list[(Document, score)]
    sources: list[tuple[str | None, int | None, float | None]] = []
    context_parts: list[str] = []

    for i, (doc, score) in enumerate(results, start=1):
        source = doc.metadata.get("source")
        page = doc.metadata.get("page")
        sources.append((source, page, float(score) if score is not None else None))

        text = doc.page_content.strip().replace("\n", " ")
        context_parts.append(f"[{i}] score={score} source={source} page={page}\n{text}")

    context = "\n\n".join(context_parts)
    # 简单截断，避免上下文过长（后续我们会做更合理的截断策略）
    context = context[:ANSWER_MAX_CONTEXT_CHARS]
    return context, sources


def call_llm_answer(query_text: str, context: str, llm_model: str) -> str:
    llm = Ollama(model=llm_model, base_url=OLLAMA_BASE_URL)

    prompt = (
        "你是一个RAG问答助手。请严格根据给定的参考资料回答问题。\n"
        "如果参考资料里没有答案，就回答：\"不知道\"。\n\n"
        f"问题：{query_text}\n\n"
        "参考资料：\n"
        f"{context}\n\n"
        "请给出详细回答："
    )

    return llm.invoke(prompt)


def maybe_ocr_pdf_pages(pdf_path: Path, docs_list: list) -> None:
    """对抽取文本很少的页做 OCR，并把 OCR 结果作为额外 Document 追加到 docs_list。

    最小介入：不替换原 page 文本，只是补一份 ocr 文本（metadata 增加 ocr=True）。
    """
    if not ENABLE_OCR:
        return

    # 找出这个 PDF 在 docs_list 中对应的页（PyPDFLoader 的 metadata['source'] 是完整路径字符串）
    src = str(pdf_path)
    weak_pages = [d for d in docs_list if d.metadata.get("source") == src and len(d.page_content.strip()) < OCR_MIN_TEXT_CHARS]
    if not weak_pages:
        return

    try:
        pdf_doc = fitz.open(src)
    except Exception as e:
        print(f"[ocr] failed open {pdf_path.name}: {e}")
        return

    added = 0
    for d in weak_pages:
        page_index = d.metadata.get("page")
        if page_index is None:
            continue

        try:
            page = pdf_doc.load_page(int(page_index))
            # 2x 放大，提升 OCR 精度（更慢但通常更准）
            mat = fitz.Matrix(2, 2)
            pix = page.get_pixmap(matrix=mat)
            img = Image.open(io.BytesIO(pix.tobytes("png")))

            text = pytesseract.image_to_string(img, lang=OCR_LANG)
            text = (text or "").strip()
            if not text:
                continue

            # 复用原 metadata，并打上 ocr 标记
            meta = dict(d.metadata)
            meta["ocr"] = True
            docs_list.append(type(d)(page_content=text, metadata=meta))
            added += 1
        except Exception as e:
            print(f"[ocr] failed {pdf_path.name} page={page_index}: {e}")

    pdf_doc.close()
    if added:
        print(f"[ocr] {pdf_path.name}: added ocr pages = {added}")


def ingest_pdfs(data_dir: Path, db_dir: Path, embed_model: str) -> None:
    review_pdfs = sorted(data_dir.glob("*.pdf"))
    if not review_pdfs:
        raise SystemExit(f"No PDF files found under: {data_dir}")

    # Load only extractable text (scanned-image pages will mostly be empty until OCR step).
    docs_list = []
    for pdf_files in review_pdfs:
        loader = PyPDFLoader(str(pdf_files))
        docs_list.extend(loader.load())  # 1 Document per page, with metadata like {'source', 'page'}

        # 对本 PDF 的弱文本页做 OCR 补充
        maybe_ocr_pdf_pages(pdf_files, docs_list)

    # Chunk，chunk_overlap代表相邻chunk之间的重复文本长度，便于保持上下文连续性。
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs_list)

    # Quick sanity stats so you can verify extraction worked.
    empty_pages = sum(1 for d in docs_list if not d.page_content.strip())
    ocr_pages = sum(1 for d in docs_list if d.metadata.get("ocr") is True)
    print(f"Loaded pages: {len(docs_list)} (empty pages: {empty_pages}, ocr_added_pages: {ocr_pages})")
    print(f"Chunks: {len(chunks)}")

    # Embed + persist to Chroma
    db_dir.mkdir(parents=True, exist_ok=True)

    # 显式指定 base_url，避免从环境变量推断导致连错地址/端口。
    embeddings = OllamaEmbeddings(model=embed_model, base_url=OLLAMA_BASE_URL)

    # 简化版：每次 ingest 都重建 collection（便于理解）。后续我们再做增量更新。
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(db_dir),
        collection_name=CHROMA_COLLECTION_NAME,
    )
    vectorstore.persist()

    print(f"Chroma persisted to: {db_dir}")


def llm_route_to_pdf(query_text: str, data_dir: Path, llm_model: str) -> str | None:
    """让 LLM 在当前 data_dir 的 PDF 文件列表中选择最相关的一份。

    返回：文件名（如 'DMV_01_Intro.pdf'）或 None（表示不确定，走全库检索）。
    """
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        return None

    pdf_names = [p.name for p in pdfs]

    llm = Ollama(model=llm_model, base_url=OLLAMA_BASE_URL)

    prompt = (
        "你是一个检索路由器。你需要从给定的PDF文件列表中，选择最可能包含答案的那一个文件。\n"
        "要求：只输出一个文件名（必须来自列表中），不要输出任何解释。\n"
        "如果无法判断，请只输出：ALL\n\n"
        f"用户问题：{query_text}\n\n"
        "PDF文件列表：\n"
        + "\n".join(f"- {name}" for name in pdf_names)
        + "\n\n"
        "你的输出："
    )

    raw = (llm.invoke(prompt) or "").strip()
    raw = raw.strip('"').strip("'").strip()

    if not raw or raw.upper() == "ALL":
        return None

    # 只接受列表里真实存在的名字，避免模型胡编
    if raw in pdf_names:
        return raw

    return None


def query_and_answer(query_text: str, db_dir: Path, embed_model: str, llm_model: str) -> None:
    if not db_dir.exists():
        raise SystemExit(f"db_dir does not exist, run --ingest first: {db_dir}")

    embeddings = OllamaEmbeddings(model=embed_model, base_url=OLLAMA_BASE_URL)

    vectorstore = Chroma(
        persist_directory=str(db_dir),
        embedding_function=embeddings,
        collection_name=CHROMA_COLLECTION_NAME,
    )

    # LLM 路由：尽量选定某一份 PDF 来检索（不确定则不过滤）
    data_dir = Path(__file__).parent / "data"
    routed_pdf = llm_route_to_pdf(query_text, data_dir, llm_model)

    chroma_filter = None
    if routed_pdf:
        # 注意：Chroma 的 where/filter 不支持 $contains。
        # ingest 时 metadata['source'] 通常是完整路径，所以这里用 $in 精确匹配完整路径。
        routed_sources = [str(p) for p in data_dir.glob(routed_pdf)]
        if routed_sources:
            chroma_filter = {"source": {"$in": routed_sources}}
        print(f"\n[router] routed_pdf = {routed_pdf}")
        if routed_sources:
            print(f"[router] filter sources = {routed_sources}")
        else:
            print("[router] WARNING: routed_pdf not found on disk, fallback to ALL")
    else:
        print("\n[router] routed_pdf = ALL")

    # 方案B：带 score 的检索结果（路由过滤后如无命中，自动回退到全库检索）
    if chroma_filter:
        results = vectorstore.similarity_search_with_score(query_text, k=TOP_K, filter=chroma_filter)
        if len(results) == 0:
            print("[router] 0 hits with filter, fallback to ALL")
            results = vectorstore.similarity_search_with_score(query_text, k=TOP_K)
    else:
        results = vectorstore.similarity_search_with_score(query_text, k=TOP_K)

    print("\n=== Retrieved chunks ===")
    print(f"question: {query_text}")
    print(f"hits: {len(results)}")

    for i, (doc, score) in enumerate(results, start=1):
        source = doc.metadata.get("source")
        page = doc.metadata.get("page")
        preview = doc.page_content[:PREVIEW_CHARS].replace("\n", " ")
        print(f"\n[{i}] score={score} source={source} page={page}")
        print(preview)

    context, sources = build_context(results)
    answer = call_llm_answer(query_text, context, llm_model)

    print("\n=== Answer ===")
    print(answer)

    print("\n=== Sources ===")
    for source, page, score in sources:
        print(f"- {source} (page={page}, score={score})")


def query_mvp(query_text: str, db_dir: Path, embed_model: str) -> None:
    # 保留旧函数：只做检索不做生成（方便对比/调试）。
    if not db_dir.exists():
        raise SystemExit(f"db_dir does not exist, run --ingest first: {db_dir}")

    embeddings = OllamaEmbeddings(model=embed_model, base_url=OLLAMA_BASE_URL)

    vectorstore = Chroma(
        persist_directory=str(db_dir),
        embedding_function=embeddings,
        collection_name=CHROMA_COLLECTION_NAME,
    )

    results = vectorstore.similarity_search(query_text, k=TOP_K)

    print("\n=== Retrieved chunks ===")
    print(f"question: {query_text}")
    print(f"hits: {len(results)}")

    for i, doc in enumerate(results, start=1):
        source = doc.metadata.get("source")
        page = doc.metadata.get("page")
        preview = doc.page_content[:PREVIEW_CHARS].replace("\n", " ")
        print(f"\n[{i}] source={source} page={page}")
        print(preview)

if __name__ == "__main__":
    main()