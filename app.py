"""화성시 민원 문서 기반 RAG 챗봇."""

import hashlib
import os
from pathlib import Path

import chromadb
import streamlit as st
from chromadb.config import Settings
from openai import OpenAI
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "hwaseong_civil_documents"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
# Chroma cosine distance: 0 is identical; values above this are weakly related.
MAX_RELEVANCE_DISTANCE = 0.55


def split_text(text: str) -> list[str]:
    """Split a document into overlapping chunks, favoring paragraph boundaries."""
    text = text.strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            paragraph_break = text.rfind("\n\n", start, end)
            line_break = text.rfind("\n", start, end)
            boundary = paragraph_break if paragraph_break > start + CHUNK_SIZE // 2 else line_break
            if boundary > start + CHUNK_SIZE // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


def document_fingerprint() -> str:
    hasher = hashlib.sha256()
    for path in sorted(DATA_DIR.glob("*.txt")):
        hasher.update(path.name.encode("utf-8"))
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR), settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def build_vector_db(openai_client: OpenAI, progress_callback=None) -> int:
    """Rebuild the local vector collection from every TXT file in data/."""
    collection = get_collection()
    # ChromaDB 1.x does not accept an empty `where={}` as a delete-all query.
    existing_ids = collection.get(include=[])["ids"]
    if existing_ids:
        collection.delete(ids=existing_ids)

    records: list[tuple[str, str, dict]] = []
    for path in sorted(DATA_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for index, chunk in enumerate(split_text(text)):
            records.append((f"{path.stem}-{index}", chunk, {"source": path.name, "chunk": index}))

    batch_size = 100
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=[item[1] for item in batch],
        )
        collection.add(
            ids=[item[0] for item in batch],
            documents=[item[1] for item in batch],
            metadatas=[item[2] for item in batch],
            embeddings=[item.embedding for item in response.data],
        )
        if progress_callback:
            progress_callback(min(start + len(batch), len(records)) / len(records))

    (DB_DIR / "fingerprint.txt").write_text(document_fingerprint(), encoding="utf-8")
    return len(records)


def needs_rebuild() -> bool:
    marker = DB_DIR / "fingerprint.txt"
    return not marker.exists() or marker.read_text(encoding="utf-8") != document_fingerprint()


def retrieve(openai_client: OpenAI, question: str, limit: int = 4) -> list[dict]:
    embedding = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=question).data[0].embedding
    result = get_collection().query(query_embeddings=[embedding], n_results=limit, include=["documents", "metadatas", "distances"])

    matches = []
    for document, metadata, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        if distance <= MAX_RELEVANCE_DISTANCE:
            matches.append({"text": document, "source": metadata["source"], "distance": distance})
    return matches


def answer_question(openai_client: OpenAI, question: str, matches: list[dict]) -> str:
    context = "\n\n".join(f"[근거 {index}]\n{match['text']}" for index, match in enumerate(matches, start=1))
    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "당신은 화성시 민원 문서 안내 챗봇입니다. 반드시 제공된 근거 내용만 사용해 한국어로 답하세요. "
                    "근거에 없는 정보는 추측하거나 보완하지 마세요. 질문에 답할 충분한 근거가 없으면 정확히 "
                    "'자료에서 확인할 수 없습니다'라고 답하세요. 답변에 출처 파일명은 쓰지 마세요."
                ),
            },
            {"role": "user", "content": f"질문: {question}\n\n근거 문서:\n{context}"},
        ],
    )
    return response.choices[0].message.content.strip()


def main() -> None:
    st.set_page_config(page_title="화성시 민원 챗봇", page_icon="🏙️")
    st.title("🏙️ 화성시 민원 챗봇")
    st.caption("화성시 민원 관련 제공 문서에서만 근거를 찾아 안내합니다.")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("환경변수 OPENAI_API_KEY를 설정한 뒤 다시 실행해 주세요.")
        st.code('$env:OPENAI_API_KEY="your-api-key"  # PowerShell')
        st.stop()
    openai_client = OpenAI(api_key=api_key)

    try:
        if needs_rebuild():
            with st.status("문서를 벡터 DB에 저장하고 있습니다...", expanded=True) as status:
                progress = st.progress(0)
                count = build_vector_db(openai_client, progress.progress)
                status.update(label=f"문서 저장 완료: {count}개 조각", state="complete")
    except Exception as error:
        st.error(f"벡터 DB 생성 중 오류가 발생했습니다: {error}")
        st.stop()

    question = st.chat_input("예: 공영주차장 장기 방치 차량은 어떻게 되나요?")
    if not question:
        return

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("관련 문서를 찾고 있습니다..."):
            try:
                matches = retrieve(openai_client, question)
                if not matches:
                    answer = "자료에서 확인할 수 없습니다"
                    sources: list[str] = []
                else:
                    answer = answer_question(openai_client, question, matches)
                    sources = sorted({match["source"] for match in matches})
            except Exception as error:
                st.error(f"질문 처리 중 오류가 발생했습니다: {error}")
                return
        st.write(answer)
        if sources:
            st.caption("출처 파일: " + ", ".join(sources))


if __name__ == "__main__":
    main()
