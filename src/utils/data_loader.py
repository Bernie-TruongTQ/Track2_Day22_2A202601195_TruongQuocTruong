"""
Tiện ích để tải và xử lý dữ liệu cho RAG pipeline.

Cách dùng:
    from utils.data_loader import load_knowledge_base, split_text, build_vectorstore

    text        = load_knowledge_base()
    chunks      = split_text(text, chunk_size=500, chunk_overlap=50)
    vectorstore = build_vectorstore(chunks, embeddings)
"""
from pathlib import Path


def load_knowledge_base(path: str = None) -> str:
    """
    Đọc file knowledge base và trả về nội dung dạng chuỗi.

    Args:
        path: đường dẫn tới file text.
              Mặc định: data/knowledge_base.txt (thư mục gốc của project)

    Returns:
        Nội dung file dưới dạng str
    """
    if path is None:
        path = Path(__file__).parent.parent.parent / "data" / "knowledge_base.txt"
    return Path(path).read_text(encoding="utf-8")


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """
    Chia văn bản thành các đoạn nhỏ (chunks) để index.

    Dùng RecursiveCharacterTextSplitter — tách ưu tiên theo đoạn văn, câu, rồi ký tự.

    Args:
        text         : văn bản cần chia
        chunk_size   : số ký tự tối đa mỗi chunk (mặc định: 500)
        chunk_overlap: số ký tự chồng lên nhau giữa 2 chunks liên tiếp (mặc định: 50)

    Returns:
        list[str] — danh sách các chuỗi chunk
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)


def build_vectorstore(chunks: list, embeddings, cache_dir: str = None):
    """
    Tạo FAISS vectorstore từ danh sách chunks và embeddings (có hỗ trợ cache và batching để tránh rate limit).

    Args:
        chunks    : list[str] — danh sách text chunks đã chia
        embeddings: Embeddings instance (từ get_embeddings())
        cache_dir : Thư mục lưu cache FAISS index

    Returns:
        FAISS vectorstore đã được index và sẵn sàng dùng để retrieve
    """
    import time
    from langchain_community.vectorstores import FAISS

    if cache_dir is None:
        cache_dir = Path(__file__).parent.parent.parent / "data" / "faiss_index"
    else:
        cache_dir = Path(cache_dir)

    if cache_dir.exists() and (cache_dir / "index.faiss").exists():
        print(f"📦 Đang nạp FAISS index từ bộ nhớ cache ({cache_dir}) ...")
        try:
            vectorstore = FAISS.load_local(str(cache_dir), embeddings, allow_dangerous_deserialization=True)
            print("✅ FAISS vectorstore đã sẵn sàng.")
            return vectorstore
        except Exception as e:
            print(f"⚠️ Không thể đọc cache cũ ({e}), đang tiến hành nhúng mới...")

    print(f"🔨 Đang tạo FAISS index từ {len(chunks)} chunks ...")
    batch_size = 20
    vectorstore = None
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        print(f"  Đang nhúng chunks {i + 1} -> {min(i + batch_size, len(chunks))}/{len(chunks)} ...")
        
        # Retry logic with backoff
        for attempt in range(5):
            try:
                if vectorstore is None:
                    vectorstore = FAISS.from_texts(batch, embeddings)
                else:
                    vectorstore.add_texts(batch)
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    wait_time = 15 + attempt * 10
                    print(f"  ⏳ Chạm giới hạn tốc độ (429), chờ {wait_time}s rồi thử lại (lần {attempt + 1}/5)...")
                    time.sleep(wait_time)
                else:
                    raise e
                    
        if i + batch_size < len(chunks):
            time.sleep(2)

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(cache_dir))
        print(f"💾 Đã lưu cache FAISS index tại {cache_dir}")
    except Exception as e:
        print(f"⚠️ Không thể lưu cache: {e}")

    print("✅ FAISS vectorstore đã sẵn sàng.")
    return vectorstore

