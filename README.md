# RL_2048: 강화학습으로 2048 점수 올리기

대학 강화학습 수업 팀 프로젝트의 실험 코드, 기록, 결과예요. 과제의 목표는 "강화학습으로 2048 점수를 최대한 올리기"예요.

## 먼저 읽을 문서

| 문서 | 내용 |
|---|---|
| [`FINAL_REPORT.md`](FINAL_REPORT.md) | 최종 정리: 최종 모델과 점수, 단계별 결과, 시행착오, 한계, 재현 방법 |
| [`TRIAL_AND_ERROR_STORY.md`](TRIAL_AND_ERROR_STORY.md) | 같은 과정을 일어난 순서대로 쓴 이야기: 무엇이 궁금했고, 무엇을 해 봤고, 왜 그렇게 됐을지 |

두 문서는 `research_log/` 안에도 같은 내용으로 있어요. 문서 안의 상대 링크(`00_setup.md` 등)는 `research_log/` 쪽에서 열어야 맞게 연결돼요.

## 결과 요약

| 구분 | 모델 | 공식 100판 평균 (과제 평가 함수) | 내부 평가 |
|---|---|---|---|
| 순수 RL (학습한 가치함수로 탐욕 선택) | R401g2M | 215,704 | 213,406 (5만 판) |
| 모델 기반 RL + 탐색 깊이 2 (최종 최고 기록) | R401g2M + 배운 타일 확률 | 306,055 | 313,031 (6,000판) |
| (참고) 보조 패턴 모델 + 탐색 깊이 2 | R402g15M | 332,358 | 328,719 (3,000판), 32768 도달이 거의 없어 최종 모델로는 쓰지 않음 |

방법: 6칸 n-tuple 네트워크(4개 × 대칭 8) + afterstate TD(0) 역순 갱신 + TC 적응 학습률, numba 비트보드 엔진, 6스레드 공유 학습. 자세한 내용은 `FINAL_REPORT.md`에 있어요.

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `research_log/` | 모든 실험 기록: 단계별 문서 `00`~`13`, 탐색 단계 종합 `SUMMARY.md`, 할 일 `BACKLOG.md`, 폴더 규칙 `README.md` |
| `research_log/experiments.csv` | 공식 평가 장부 (실험 69개). 숫자는 `log_result.py`가 평가 폴더에서 직접 읽어 기록했어요 |
| `research_log/fixed_orders.csv`, `speed_mt.csv`, `search_cost.csv` | 고정 순서 기준선 24개, 멀티스레드 속도, 탐색 깊이별 비용 |
| `research_log/scripts/` | 모든 실험 코드. 본격 실험의 학습기·평가기는 `nt6.py`, 보조 패턴판은 `nt6aux.py` |
| `research_log/configs/` | 스타터 DQN 설정 실험용 JSON |
| `research_log/colab/` | 코랩 속도 측정 노트북 (실제로는 쓰지 않음) |
| `rl2048/outputs/exp/` | 학습·평가 결과 기록: 실험별 `config.json`, `run_info.json`, 학습 로그 CSV, 평가 폴더(`<ID>_eval/`), 내부 평가 JSON(`evalint*`, `plan_eval/`), 타일 생성 모델(`spawn_model/`), 실행 로그(`logs/`, `plan_queue/`) |

## 저장소에 없는 것

- **가중치 파일 (`*.npy`, `*.npz`, `*.pt`, 합계 약 53GB):** 한 파일이 최대 537MB라 GitHub 파일 크기 제한(100MB)을 넘어요. 최종 모델은 로컬의 `rl2048/outputs/exp/R401/weights_g2000000.npy`예요.
- **과제 스타터 코드 `rl2048/` 본체:** 수업 자료라서 올리지 않았어요. 실험 중에도 원본은 한 줄도 고치지 않았어요.
- numba 캐시(`__pycache__`), 백업 폴더.

## 실행하려면

1. 수업에서 받은 `rl2048/` 폴더를 이 저장소 루트에 놓아요 (이미 있는 `rl2048/outputs/`와 합쳐져요). 스크립트는 `research_log/scripts/`에서 `../../rl2048/` 경로로 과제 코드와 결과 폴더를 찾아요.
2. `rl2048/README`대로 Python 3.12 가상환경을 만들고, 추가로 numba를 설치해요.

```bash
cd rl2048
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install numpy==2.5.4 matplotlib==3.11.2 numba==0.68.1
```

3. `research_log/scripts/`에서 실행해요. 예:

```bash
cd research_log/scripts
../../rl2048/.venv/Scripts/python.exe nt6.py --selftest      # 규칙 일치 자체 검증
../../rl2048/.venv/Scripts/python.exe test_mt.py             # 멀티스레드 학습기 검증
```

학습·평가 명령 전체는 `FINAL_REPORT.md` 10절(재현 방법)에 있어요. 공식 평가를 다시 하려면 가중치 파일이 필요해요.

## 환경

Windows 11, AMD Ryzen 5 7500F (물리 6코어 / 논리 12스레드), RAM 31.6GB, GPU는 쓰지 않음. Python 3.12.10, torch 2.14.1+cpu, numpy 2.5.4, numba 0.68.1.
