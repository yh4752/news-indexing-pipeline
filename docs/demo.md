# v2 · Docker / Airflow / FastAPI

**RECONSTRUCTED** · [日本語](../README.ja.md) · [한국어](../README.md) · [評価 / 평가](../evaluation/README.md)

[検証結果 / 가상 기사 실행 결과](../evaluation/demo-result.json) · worker 3 → 0 · DAG manual success (0) · ES = Qdrant = A, B, C

## 1. 集計だけを再現する / 평가표 재현

リポジトリ直下で実行。標準ライブラリだけで保存済みの順位から再集計できます。

저장소 루트에서 실행합니다. 공개 순위로 재집계하며 Docker나 API 키가 필요 없습니다.

```bash
python3 evaluation/score.py
```

## 2. 架空記事を登録する / 가상 기사 색인

Python 3.11、uv、Docker Compose v2 と初回のモデル・イメージ取得用のネットワークが必要です。ローカル専用の構成です。

Python 3.11, uv, Docker Compose v2와 초기 다운로드를 위한 네트워크가 필요합니다. 로컬 전용 설정입니다.

```bash
uv sync --locked --dev --python 3.11
docker compose up -d --wait elasticsearch qdrant
uv run --no-sync python evaluation/seed_demo.py
docker compose build index
docker compose run --rm index
docker compose run --rm index
```

| ID | Date (UTC+09) | Source | Topic |
|---|---|---|---|
| A | 2026-12-15 | MLIT | 橋の点検計画 |
| B | 2026-12-15 | NHK | 点検計画についての解説 |
| C | 2026-12-14 | MLIT | 鉄道の運行調査 |

空の環境では初回3件、2回目は処理済みのため新規0件。空の状態で下の DAG を先に試すには、上の最後の2行を飛ばします。

빈 환경에서는 처음 3건을 쓰고 다음 실행은 0건입니다. DAG로 첫 색인을 실행하려면 마지막 두 줄을 건너뜁니다.

## 3. Airflow DAG を手動テストする / 수동 DAG 테스트

Docker デーモンにアクセスできるローカル環境で実行します。スケジュール実行の証明とは区別します。

로컬 Docker 데몬에 접근 가능한 환경에서 실행합니다. 이 명령은 예약 실행과 구분되는 수동 테스트입니다.

```bash
UV_PROJECT_ENVIRONMENT=.venv-airflow uv sync --locked --python 3.11 --group airflow
.venv-airflow/bin/python -m news_rag_reconstruction.local_airflow_v2 \
  --docker-url "$(docker context inspect --format '{{.Endpoints.docker.Host}}')" --test
```

`reconstructed_v2_indexing` → `index_new_articles` → `state=success`

10分間隔、catchup 無効。既存の ID は Docker ボリューム上の SQLite で判定します。

10분 간격이며 누락 회차를 소급 실행하지 않습니다. Docker 볼륨의 SQLite에서 완료 ID를 확인합니다.

## 4. 検索を比較する / 검색 비교

```bash
uv run --no-sync python -m news_rag_reconstruction.search_api
```

別のターミナルで実行します。日付解析と発表元の解釈を固定し、検索は実際の ES・Qdrant に対して行います。

다른 터미널에서 실행합니다. 날짜와 발행처 해석만 고정하고 실제 ES·Qdrant에서 검색합니다.

```bash
for mode in baseline enhanced; do
  curl -fsS http://127.0.0.1:29680/v1/search \
    -H 'Content-Type: application/json' \
    -d "{\"query\":\"昨日の国土交通省の報道発表を教えて\",\"mode\":\"$mode\"}" \
    | python3 -m json.tool
done
```

- **baseline → A, B**　12月16日を基準に前日の記事を返します。 12월 16일 기준 전날 기사입니다.
- **enhanced → A**　国土交通省が発表した記事だけに絞ります。 국토교통성 발표만 남습니다.

既定の API はこの1問だけに対応します。他の質問には HTTP 422 を返します。`--llm-config` を指定すると質問が設定先に送られます。今回の比較では外部モデルを呼び出していません。

기본 API는 이 예시 한 문항만 지원합니다. 다른 질문에는 HTTP 422를 반환합니다. `--llm-config` 지정 시 질문이 설정한 모델 서버로 전송됩니다. 이번 비교에서 외부 모델을 새로 호출하지 않았습니다.

## 5. バッチ評価と終了 / 일괄 평가와 종료

API を Ctrl+C で停止し、検索用ストレージを起動したまま実行します。

API를 Ctrl+C로 종료한 뒤 저장소가 실행 중인 상태에서 진행합니다.

```bash
out="evidence/private/demo-$(date +%s).jsonl"
uv run --no-sync python evaluation/run.py configs/local-search-v2.json evaluation/sample.json "$out"
python3 evaluation/score.py "$out"
docker compose down
```

架空の2問と実験の138問は別のデータです。終了後もデータと処理済み ID は残ります。サブネットが衝突する場合は空いている範囲を環境変数 `DEMO_SUBNET` で設定します。

가상 실습 2문항은 본 실험 138문항과 별도입니다. 종료 후에도 볼륨과 완료 ID는 남습니다. 네트워크 주소가 겹치면 `DEMO_SUBNET`에 사용 가능한 대역을 지정합니다.
