# 00. 환경 세팅 (2026-11-17)

## PC 사양

- Windows 11 Home, CPU **AMD Ryzen 5 7500F (물리 6코어 / 논리 12스레드)**, RAM 31.6GB, GPU: NVIDIA GeForce RTX 4070 SUPER
- **정정 (2026-11-23):** 처음에는 `nproc` 출력(12)을 보고 "12코어"라고 적었는데, 이건 논리 스레드 수예요. 물리 코어는 6개예요. 그래서 탐색 단계에서 7개 이상 동시에 돌린 실험(예: 1차 DQN 5개 + n-tuple 3개 + REINFORCE 3개, 2차 정찰 11개 프로세스)은 SMT로 코어를 나눠 썼고, 벽시계 시간과 초당 스텝이 단독 실행보다 느리게 기록됐어요 (SUMMARY의 L5와 같은 문제).

## 추가 설치 (2026-11-23)

- **numba 0.68.1** (+ llvmlite 0.50.0): `pip install numba==0.68.1`. numpy 2.5.4는 바뀌지 않았고 `pip check`도 통과했어요. 본격 실험(R 계열)의 핵심 루프 가속용이에요. **팀원 환경에도 설치가 필요해요** (`requirements.txt`에는 아직 반영하지 않음).
- 설치된 Python: 3.15.2 (기본값), 3.12.10 (`py -3.12`로 접근 가능)
- uv, conda 없음

## 결정과 이유

| 결정 | 이유 |
|---|---|
| Python **3.12**로 가상환경 생성 (`rl2048/.venv`) | README가 Windows + Python 3.12 + CPU에서 테스트했다고 명시. PC 기본값 3.15에는 torch가 설치돼 있지 않았고, 3.15용 PyTorch가 있는지는 확인하지 않음 |
| `requirements-tested.txt`의 버전 그대로 설치 | 검증된 조합 재현: torch 2.14.1+cpu, numpy 2.5.4, matplotlib 3.11.2 |
| **CPU** 버전 PyTorch | 기본 네트워크가 작고 게임 시뮬레이션은 CPU(Python)에서 돌아서 GPU 이득이 작다고 판단. 큰 모델을 쓰게 되면 CUDA 버전으로 교체 검토 |

설치 명령 (`rl2048` 폴더에서):

```bash
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install numpy==2.5.4 matplotlib==3.11.2
```

## 검증

- `python -m unittest discover -s tests -v`: 19개 모두 통과 (1.5초)
- `python tests/verify_outputs.py`: 저장된 평가 5종과 truncation 종료 코드(2) 검증 통과
- 짧은 실행 테스트: DQN 2000스텝 학습과 10판 평가 정상 동작

## 학습 속도 (20000스텝, 스레드 1개, 3개 동시 실행)

| 설정 | 시간 | 초당 스텝 |
|---|---|---|
| DQN CNN (one-hot) | 36.4초 | 550 |
| DQN MLP (log2) | 16.4초 | 1221 |
| REINFORCE MLP (log2) | 10.6초 | 1884 |

`torch_threads=1`이라 12코어에서 실험 여러 개를 동시에 돌려도 서로 거의 방해하지 않아요.

## 시행착오

### 1. 병렬 실행 시 셸 변수가 전달되지 않음

- **증상:** 3개 학습을 동시에 돌렸는데 DQN MLP와 REINFORCE가 `/dqn_mlp.log: Permission denied`로 바로 실패. DQN CNN만 실행됨.
- **원인:** Git Bash에서 `L=... && PY=... && ( cmd1 ) & ( cmd2 ) &` 형태로 썼더니, `&&`로 묶인 첫 체인 전체(변수 할당 포함)가 백그라운드 서브셸로 들어감. 그래서 두 번째, 세 번째 명령에서는 `$L`, `$PY`가 빈 값이 되어 로그 경로가 `/dqn_mlp.log`(루트)가 됨.
- **해결:** 변수 할당을 별도 줄에 두고, 각 명령 끝에만 `&`를 붙임. 이후 실험은 `scripts/run_exp.sh`로 통일.
- **피해:** 없음. 실패한 두 개는 출력 폴더가 생기기 전에 실패해서 그대로 다시 실행함.

### 2. 결과 요약 명령이 아무것도 출력하지 않음

- **증상:** 평가 요약을 뽑으려고 `python - <<EOF ... EOF || .venv/.../python.exe - <<EOF2 ... EOF2` 식으로 "시스템 python이 실패하면 가상환경 python으로" 대체 실행을 짰는데, 아무 결과도 나오지 않았어요.
- **원인:** 두 heredoc을 한 줄에 겹쳐 쓰면서 첫 번째 heredoc 본문이 비어 버렸어요. 시스템 python은 빈 스크립트를 "성공"으로 끝내서 대체 실행도 돌지 않았어요.
- **해결:** 처음부터 가상환경 python 하나만 쓰도록 단순화했어요. 이후 모든 스크립트는 `rl2048/.venv/Scripts/python.exe`로 실행해요.

### 3. 출력 폴더 용량

1차 탐색 후 `rl2048/outputs/exp/`가 약 182MB예요. 대부분 n-tuple 가중치(실험당 4.5MB × 체크포인트 수)와 DQN 체크포인트예요. 정리가 필요하면 중간 체크포인트(`step_*.pt`, `weights_game*.npy`)부터 지우면 돼요 (최종 가중치와 평가 결과는 유지).

### 4. 출력 폴더는 비어 있어야 함

`train.py`와 `evaluate.py`는 비어 있지 않은 출력 폴더를 거부해요(`prepare_output`). 실험마다 새 폴더를 써야 하고, 같은 ID로 다시 돌리려면 기존 폴더를 먼저 옮기거나 지워야 해요.
