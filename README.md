# News Search & RAG

**한국어** | [日本語](README.ja.md)

**공개 재구성판(RECONSTRUCTED)**　증분 인덱싱 · 일본어 하이브리드 검색 · 검색 품질 평가

[일본어 138문항 실험](evaluation/README.md) · [집계표](evaluation/scores.md) · [Docker 실습](docs/demo.md) · [검색 코드](src/news_rag_reconstruction/comparison.py)

정답이 있는 114문항에서 반환 기사 중 정답 비율은 **29.4% → 85.8%**로 올랐습니다. 반면 상위 10건 안에 정답을 찾은 질문은 **114개 → 108개**로 줄었습니다. 6문항에서 모든 정답을 걸러내 API 기본값은 기준 버전으로 유지했습니다. 수치는 공개용 재구성 환경에서 관찰한 결과입니다.

### [실제 일본어 기사 1,000건으로 검증한 본문 검색](evaluation/fulltext/README.md)

제목과 본문을 모두 검색했을 때 반환 정밀도는 27.3%에서 82.0%로 올랐지만, 상위 10개에 정답이 있는 질문은 73/88에서 45/88로 줄었습니다. 특히 본문에만 단서가 있는 40문항 중 33개는 후보에 정답이 있었는데, 최종 결과에 정답이 남은 질문은 6개였습니다.

### [14일간 새 기사로 다시 검증한 결과](evaluation/jp14/README.md)

2026년 12월 17~31일, 별도 환경에서 초기 기사 46건과 신규 기사 620건을 관찰했습니다. 예약 185회가 누락됐지만 원장과 세 저장소의 기사 ID는 **666건 모두 일치**했습니다. 수집 공백에 피드에서 사라진 기사 수는 알 수 없습니다.

이전 138문항 평가와 별도로 한국어·일본어 40문항에서 두 검색 설정을 비교했습니다. 후보는 정답이 있는 질문의 반환 정밀도에서 80.0% → 85.8%를 기록했지만, 정답이 없는 질문에 올바르게 빈 목록을 반환한 횟수는 7/10 → 6/10으로 줄었습니다. 목표 8/10에 미달해 기본 설정을 유지했습니다. [일별 집계](evaluation/jp14/daily.csv) · [문항별 검산](evaluation/jp14/queries.csv)

## 당시 프로젝트

뉴스 기사를 검색에 활용하기 위해 **검색용 인덱싱, 키워드·벡터 검색, RAG 답변 흐름**을 구축한 프로젝트입니다. 반복 처리의 부담을 줄이고 신규 기사가 검색에 더 빠르게 반영되도록 인덱싱 방식을 개선했습니다.
<!-- CLM-005: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-014: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-021: USER,RETROSPECTIVE / CONFIRMED; CLM-043: USER / CONFIRMED -->

**사용 장면 예시:** “어제의 반도체 관련 뉴스를 알려줘” → 날짜 범위 해석 → 관련 기사 검색 → 검색 결과를 바탕으로 답변 생성. 당시 기능을 설명하는 가상 질의이며 현재 공개 코드의 실행 결과는 아닙니다.
<!-- CLM-064: USER,CODE,PROPOSAL,RETROSPECTIVE / CONFIRMED; CLM-065: USER,CODE,RETROSPECTIVE / CONFIRMED; CLM-067: USER,RETROSPECTIVE / CONFIRMED; CLM-021: USER,RETROSPECTIVE / CONFIRMED; REC-007: RECONSTRUCTED -->

- **기간:** 2025.08–2026.02
- **담당:** 기존 기사 저장소 이후의 검색용 Elasticsearch 리인덱싱, Qdrant 적재, RAG 파이프라인
- **검색:** Elasticsearch BM25 + Qdrant dense retrieval, 최종 결과 결합에 RRF 사용
- **규모:** Elasticsearch 적재 과정에서 누적 약 1만 건의 기사 확인
<!-- CLM-046: USER / CONFIRMED; CLM-041: USER / CONFIRMED; CLM-014: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-015: USER,RETROSPECTIVE,CODE,PROPOSAL / CONFIRMED; CLM-038: USER,RETROSPECTIVE / CONFIRMED -->

> **이 저장소의 범위**
>
> 본인이 확인한 경험을 바탕으로 AI를 활용해 인덱싱부터 검색 API까지 재구현했습니다. 답변 생성과 Graph Search는 공개 구현에서 제외했습니다. 재구성 과정에서 내린 설계 판단은 당시의 선택 이유와 구분합니다.
<!-- REC-001, REC-007: RECONSTRUCTED; CLM-014: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-021: USER,RETROSPECTIVE / CONFIRMED; CLM-031: USER,CODE,RETROSPECTIVE / CONFIRMED -->

[프로젝트 구조](#프로젝트-구조) · [문제 해결](#문제-해결) · [현재 코드](#현재-공개-코드) · [테스트](#테스트와-실행)

## 프로젝트 구조

### 당시 기능 관계

![당시 기능 관계: 기존 기사 저장소에서 읽어 인덱싱하고 Elasticsearch와 Qdrant를 거쳐 하이브리드 검색과 RAG 답변으로 연결](assets/diagrams/historical-flow.svg)

담당 범위는 기존 기사 저장소를 **읽는 단계부터**입니다. 초기 데이터가 해당 저장소에 들어오기까지의 적재는 다른 팀원이 담당했습니다. 그림은 확인된 기능 관계를 나타냅니다. [구조와 확인 범위](docs/architecture.md)
<!-- CLM-005: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-041: USER / CONFIRMED; CLM-014: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-015: USER,RETROSPECTIVE,CODE,PROPOSAL / CONFIRMED; CLM-021: USER,RETROSPECTIVE / CONFIRMED; CLM-052: USER,CODE,PROPOSAL,RETROSPECTIVE / UNRESOLVED -->

### 인덱싱 방식의 변화

| | v1 | v2 |
|---|---|---|
| 기사 처리 | 하루 2회 정기 배치 | 10분마다 확인해 **새로 들어온 기사만** 증분 처리 |
| Qdrant 저장 | 단일 dense vector | 제목·본문을 위한 두 named vectors |

v2는 반복 조회·처리의 부담을 줄이고 신규 뉴스가 검색에 더 빨리 반영되도록 개선한 버전입니다. 기존 기사 수정·삭제의 동기화는 대상이 아니었습니다. 이는 **개선 목적**이며 정량적인 처리 시간 비교는 확인되지 않았습니다.
<!-- CLM-001: USER,CODE,PROPOSAL / CONFIRMED; CLM-002: USER / CONFIRMED; CLM-003: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-004: USER,CODE,RETROSPECTIVE / CONFIRMED; CLM-043: USER / CONFIRMED -->

| 범위 | 당시 프로젝트 | 현재 공개 코드 |
|---|---|---|
| 인덱싱 | 기사 리인덱싱 및 청크 벡터 적재 | Airflow·Docker·증분 처리 |
| 검색 | BM25·dense 검색 결합 및 RRF | 날짜 조건·BM25·dense·RRF·검색 API |
| RAG | 검색 결과를 문맥으로 답변 생성 | 미구현 |
| Graph Search | Neo4j 조회 결과를 답변 문맥에 활용 | 미구현 |
<!-- CLM-005: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-014: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-015: USER,RETROSPECTIVE,CODE,PROPOSAL / CONFIRMED; CLM-021: USER,RETROSPECTIVE / CONFIRMED; CLM-031: USER,CODE,RETROSPECTIVE / CONFIRMED; REC-001, REC-007: RECONSTRUCTED -->

## 문제 해결

### 키워드 검색과 의미 검색 결합

**접근:** Elasticsearch의 BM25 검색과 Qdrant의 dense 검색을 모두 실행해 결과를 결합했고, 최종 fusion으로 RRF를 사용했습니다.

**확인 범위:** 두 검색의 결합과 최종 RRF 사용은 확인됐습니다. 정확한 결합 단계와 가중치는 확인되지 않아 여기서 확정하지 않습니다.
<!-- CLM-014: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-015: USER,RETROSPECTIVE,CODE,PROPOSAL / CONFIRMED; CLM-017: USER,CODE,PROPOSAL / PROBABLE; CLM-018: CODE,PROPOSAL,RETROSPECTIVE / UNRESOLVED -->

### Neo4j deadlock

| 단계 | 당시 경험 |
|---|---|
| 문제 | 기사별 병렬 `MERGE` 중 `DeadlockDetected` 발생 |
| 대응 | `UNWIND` batch upsert와 retry/backoff 적용 |
| 결과 | 변경을 반영하고 재실행해 해당 장애 해결 |
| 한계 | 영구 무재발과 정량적인 성능 효과는 확인되지 않음 |
<!-- CLM-028: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-029: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED -->

당시 해결 경험을 설명한 사례이며, 현재 공개 코드에 Neo4j 구현이 포함되어 있다는 뜻은 아닙니다. [문제 해결 상세](docs/neo4j-deadlock.md)
<!-- CLM-028, CLM-029: USER,CODE,RUNTIME,RETROSPECTIVE / CONFIRMED; REC-007: RECONSTRUCTED -->

### 규모와 응답 시간

- **누적 기사 약 1만 건:** Elasticsearch 적재 과정에서 직접 확인한 규모입니다. 일일 처리량이나 Qdrant point 수를 뜻하지 않습니다.
- **30초 이상 → 10~15초:** 당시 직접 보고한 RAG 응답 시간 관측입니다. 반복 benchmark나 특정 개선 하나의 효과로 확정된 수치는 아닙니다.
<!-- CLM-038: USER,RETROSPECTIVE / CONFIRMED; CLM-023: USER,RUNTIME,RETROSPECTIVE / CONFIRMED; CLM-044: USER,CODE,PROPOSAL,RETROSPECTIVE / UNRESOLVED -->

## 현재 공개 코드

### v2 · RECONSTRUCTED

[Airflow DAG](dags/news_v2.py) → [Docker worker](src/news_rag_reconstruction/index_v2.py) → Elasticsearch + Qdrant → [FastAPI](src/news_rag_reconstruction/search_api.py)

10분마다 원본 ES를 확인하고, 두 저장소에 모두 쓰기를 마친 기사 ID를 SQLite에 기록합니다. 검색 시 양쪽에 날짜 조건을 적용하고 제목·본문 벡터 검색 순위를 통합해 BM25와 결합합니다. [비교 조건과 한계](evaluation/README.md)

### v1 · 배치 처리 예시

현재 구현은 기사 본문을 청크로 나누고 벡터 포인트로 변환합니다. 임베딩과 point ID는 인터페이스로 분리했으며, 어댑터를 통해 기사와 포인트를 저장합니다. **테스트용 벡터는 의미 검색 모델이 아닙니다.**
<!-- REC-001, REC-007: RECONSTRUCTED -->

| 살펴볼 부분 | 구현과 테스트 |
|---|---|
| 기사 → 청크 → point 변환 | [pipeline.py](src/news_rag_reconstruction/pipeline.py) · [chunking.py](src/news_rag_reconstruction/chunking.py) |
| ES·Qdrant 저장 경계 | [storage.py](src/news_rag_reconstruction/storage.py) · [adapters](src/news_rag_reconstruction/adapters/) |
| 배치 저장과 부분 실패 | [batch.py](src/news_rag_reconstruction/batch.py) · [부분 실패 테스트](tests/test_batch.py#L133) |

배치는 변환 뒤 ES, Qdrant 순서로 저장합니다. Qdrant 저장이 실패하면 이미 끝난 ES 저장은 되돌리지 않으며, 이 v1 배치 함수는 rollback·retry·checkpoint를 제공하지 않습니다. 이 저장 순서와 실패 경계는 현재 재구현의 선택입니다.
<!-- REC-007: RECONSTRUCTED -->

**v1 배치의 설계와 한계**

- 임베딩과 저장소를 인터페이스로 분리해, 외부 서비스 없이 가상의 데이터와 대체 구현으로 변환·실패 경계를 확인할 수 있습니다.
- 같은 namespace·기사 ID·청크 번호에 같은 point ID를 부여하지만, 기존 기사 내용이 짧아져 청크가 줄면 **이전 청크가 Qdrant에 남을 수 있습니다.** 기사 수정·삭제 동기화와 오래된 청크 정리는 구현하지 않았습니다.
- Elasticsearch 대량 저장이 실패해도 일부 문서는 이미 저장됐을 수 있습니다. Qdrant의 응답 시간 초과도 작업이 적용되지 않았다는 뜻은 아닙니다. 두 저장소 간 원자적 저장과 배치 차원의 복구는 제공하지 않습니다. [실패 경계 상세](docs/architecture.md#실패-경계)
<!-- REC-001, REC-007: RECONSTRUCTED -->

### 실행하지 않고 보는 변환 예시

가상의 기사 한 건을 나눈 **실제 실행 결과**입니다. 각 청크는 같은 기사 ID를 갖고, 길이가 3인 테스트용 벡터와 함께 point로 만들어집니다.

```text
입력 기사: news-001 | 가상 도서관 야간 운영 연장
본문: 도서관이 야간 열람 시간을 두 시간 연장한다.

chunk[0] article_id=news-001 text="도서관이 야간 열람 시간을" vector_dim=3
chunk[1] article_id=news-001 text=" 시간을 두 시간 연장한다" vector_dim=3
chunk[2] article_id=news-001 text="연장한다." vector_dim=3
```

청크 크기 14·겹침 4와 벡터 차원 3은 예제용이며, 이 예제는 검색이나 외부 DB 저장을 실행하지 않습니다. [변환 예제와 실행 방법](docs/usage.md#example) · [당시 구조와 현재 코드](docs/architecture.md)

## 테스트와 실행

Python 3.11 이상과 [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
uv sync --locked --dev
uv run --no-sync pytest
```

초기 의존성 설치에는 네트워크가 필요할 수 있습니다. 테스트는 가상 기사, stub, Qdrant 메모리 저장소를 사용하며 API 키나 외부 서버가 필요하지 않습니다.
<!-- REC-001, REC-007: RECONSTRUCTED -->

[GitHub Actions 설정](.github/workflows/checks.yml)은 push와 pull request에서 Python 3.11로 같은 테스트와 정적 검사를 실행합니다.

<details>
<summary>정적 검사와 실행 예제</summary>

```bash
uv run --no-sync ruff check src tests
uv run --no-sync ruff format --check src tests
uv run --no-sync mypy src tests
```

가상 기사 변환을 직접 실행하려면 [사용 안내](docs/usage.md)를 참고하세요.

</details>
