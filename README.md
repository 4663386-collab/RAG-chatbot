# RAG 기반 화성시 민원 챗봇

`data/` 폴더의 화성시 민원 TXT 문서를 OpenAI 임베딩으로 벡터화하여 ChromaDB에 저장하고, 질문과 의미상 가까운 문서 조각을 근거로 답변하는 Streamlit 앱입니다.

## 기능

- OpenAI `text-embedding-3-small` 임베딩과 로컬 ChromaDB 사용
- `data/` 아래의 모든 TXT 문서를 자동으로 청크 분할·색인
- 검색된 문서 근거만 이용하여 답변 생성
- 관련 문서가 없으면 `자료에서 확인할 수 없습니다`라고 안내
- 답변마다 근거가 된 출처 파일명 표시
- API 키를 코드에 저장하지 않고 `OPENAI_API_KEY` 환경변수에서 읽음

## 설치

Python 3.10 이상에서 다음을 실행하세요. Windows에서 `python` 명령이 인식되지 않으면 아래 명령의 `python`을 `py -3.14`로 바꿔 실행할 수 있습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## API 키 설정

PowerShell에서 현재 창에만 키를 설정하거나, `.env.example`을 복사해 `.env` 파일을 만든 뒤 키를 입력합니다. 실제 키를 소스 코드나 Git 저장소에 넣지 마세요.

```powershell
$env:OPENAI_API_KEY="your-api-key"
```

`.env` 파일 예시:

```env
OPENAI_API_KEY=your-openai-api-key
```

영구 설정이 필요하면 Windows 환경 변수 설정 화면에서 `OPENAI_API_KEY`를 사용자 환경 변수로 추가하세요.

## 실행

```powershell
python -m streamlit run app.py
```

처음 실행할 때와 `data/` 문서가 변경됐을 때에는 문서를 자동으로 다시 벡터 DB에 저장합니다. 생성되는 `chroma_db/`는 로컬 캐시이며 Git에 포함되지 않습니다.

## 사용 모델

- 임베딩: `text-embedding-3-small`
- 답변 생성: `gpt-4o-mini`

필요하면 `app.py` 상단의 `EMBEDDING_MODEL`, `CHAT_MODEL` 값을 변경할 수 있습니다.
