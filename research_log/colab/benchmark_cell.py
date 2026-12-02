# ===== 2048 RL: Colab CPU 속도 측정 셀 (파일 업로드 필요 없음, 3~6분) =====
# 우리 프로젝트의 실제 학습 코드(nt6.py의 학습 함수 그대로)로, 처음부터 TD+TC 학습을 10만 판 돌려
# 초당 스텝을 잰다. 같은 조건의 로컬 PC(Ryzen 5 7500F, 6코어) 기록과 비교해 출력한다.
import os, platform, subprocess, sys, threading, time
try:
    import numba
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numba"], check=True)
    import numba
import numpy as np
from numba import njit

def _sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    except Exception as e:
        return str(e)

print("=== 하드웨어 ===")
print("논리 CPU 수(os.cpu_count):", os.cpu_count())
print(_sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread\\(s\\) per core|Core\\(s\\) per socket|Socket\\(s\\)|L3 cache'"))
print(_sh("free -g | head -2"))
print("python", platform.python_version(), "| numpy", np.__version__, "| numba", numba.__version__)
print("컴파일 중 (첫 실행 20~60초)...")

U = np.uint64

# ------------------------------------------------------------------ rule tables (built in Python)


def _build_tables():
    left = np.zeros(65536, np.uint64)
    right = np.zeros(65536, np.uint64)
    lsc = np.zeros(65536, np.int64)
    rsc = np.zeros(65536, np.int64)

    def rev(r):
        return ((r >> 12) & 0xF) | ((r >> 4) & 0xF0) | ((r << 4) & 0xF00) | ((r << 12) & 0xF000)

    lrow = [0] * 65536
    lscore = [0] * 65536
    for row in range(65536):
        vals = [(row >> (4 * i)) & 0xF for i in range(4)]
        vals = [v for v in vals if v]
        out, sc, i = [], 0, 0
        while i < len(vals):
            if i + 1 < len(vals) and vals[i] == vals[i + 1] and vals[i] < 15:
                out.append(vals[i] + 1)
                sc += 1 << (vals[i] + 1)
                i += 2
            else:
                out.append(vals[i])
                i += 1
        out += [0] * (4 - len(out))
        lrow[row] = out[0] | (out[1] << 4) | (out[2] << 8) | (out[3] << 12)
        lscore[row] = sc
    for row in range(65536):
        left[row], lsc[row] = lrow[row], lscore[row]
        right[row], rsc[row] = rev(lrow[rev(row)]), lscore[rev(row)]
    return left, right, lsc, rsc


LEFT, RIGHT, LSC, RSC = _build_tables()

PATTERNS = [[0, 1, 2, 3, 4, 5], [4, 5, 6, 7, 8, 9], [0, 1, 2, 4, 5, 6], [4, 5, 6, 8, 9, 10]]
NP_, NS, PL = len(PATTERNS), 8, 6
NFEAT = NP_ * NS  # 32 lookups per evaluation


def _sym(cell, k):
    r, c = divmod(cell, 4)
    if k >= 4:
        c = 3 - c
    for _ in range(k % 4):
        r, c = c, 3 - r
    return 4 * r + c


_iso = np.array([[[_sym(c, k) for c in p] for k in range(NS)] for p in PATTERNS])
assert all(len({tuple(sorted(_iso[p, k])) for k in range(NS)}) >= 1 for p in range(NP_))
SH = (4 * _iso).astype(np.uint64)              # bit shift of each pattern cell under each symmetry
KSH = (4 * np.arange(PL)).astype(np.uint64)    # nibble position inside the feature index
TABLE = 16 ** PL

F4 = U(0xF)
M16 = U(0xFFFF)
S12, S16, S24, S32, S48 = U(12), U(16), U(24), U(32), U(48)
MA1, MA2, MA3 = U(0xF0F00F0FF0F00F0F), U(0x0000F0F00000F0F0), U(0x0F0F00000F0F0000)
MB1, MB2, MB3 = U(0xFF00FF0000FF00FF), U(0x00FF00FF00000000), U(0x00000000FF00FF00)

# ------------------------------------------------------------------ numba kernels


@njit(cache=False)
def transpose(x):
    a1 = x & MA1
    a2 = x & MA2
    a3 = x & MA3
    a = a1 | (a2 << S12) | (a3 >> S12)
    b1 = a & MB1
    b2 = a & MB2
    b3 = a & MB3
    return b1 | (b2 >> S24) | (b3 << S24)


@njit(cache=False)
def move(b, a):
    """Env action ids: 0 up, 1 left, 2 right, 3 down -> (afterstate, score gain)."""
    x = b if (a == 1 or a == 2) else transpose(b)
    r0 = x & M16
    r1 = (x >> S16) & M16
    r2 = (x >> S32) & M16
    r3 = (x >> S48) & M16
    if a == 1 or a == 0:
        y = LEFT[r0] | (LEFT[r1] << S16) | (LEFT[r2] << S32) | (LEFT[r3] << S48)
        sc = LSC[r0] + LSC[r1] + LSC[r2] + LSC[r3]
    else:
        y = RIGHT[r0] | (RIGHT[r1] << S16) | (RIGHT[r2] << S32) | (RIGHT[r3] << S48)
        sc = RSC[r0] + RSC[r1] + RSC[r2] + RSC[r3]
    if a == 0 or a == 3:
        y = transpose(y)
    return y, sc


@njit(cache=False)
def seed_rng(s):
    np.random.seed(s)


@njit(cache=False)
def spawn(b):
    n = 0
    for i in range(16):
        if (b >> U(4 * i)) & F4 == U(0):
            n += 1
    k = int(np.random.random() * n)
    tile = U(2) if np.random.random() < 0.1 else U(1)
    for i in range(16):
        if (b >> U(4 * i)) & F4 == U(0):
            if k == 0:
                return b | (tile << U(4 * i))
            k -= 1
    return b


@njit(cache=False)
def max_exp(b):
    m = U(0)
    for i in range(16):
        v = (b >> U(4 * i)) & F4
        if v > m:
            m = v
    return int(m)


@njit(cache=False)
def _row0(W, b, stage_exp):
    """Multi-stage: W has NP rows per stage. 1 stage (4 rows) = original behaviour.
    2 stages (8 rows): afterstates whose max exponent >= stage_exp use rows 4..7."""
    if W.shape[0] == NP_:
        return 0
    return NP_ if max_exp(b) >= stage_exp else 0


@njit(cache=False)
def value(W, b, stage_exp):
    r0 = _row0(W, b, stage_exp)
    v = 0.0
    for p in range(SH.shape[0]):
        for s in range(SH.shape[1]):
            idx = U(0)
            for k in range(SH.shape[2]):
                idx |= ((b >> SH[p, s, k]) & F4) << KSH[k]
            v += W[r0 + p, idx]
    return v


@njit(cache=False)
def update(W, b, u, stage_exp):
    r0 = _row0(W, b, stage_exp)
    for p in range(SH.shape[0]):
        for s in range(SH.shape[1]):
            idx = U(0)
            for k in range(SH.shape[2]):
                idx |= ((b >> SH[p, s, k]) & F4) << KSH[k]
            W[r0 + p, idx] += u


@njit(cache=False)
def update_tc(W, E, A, b, delta, alpha, stage_exp):
    r0 = _row0(W, b, stage_exp)
    for p in range(SH.shape[0]):
        for s in range(SH.shape[1]):
            idx = U(0)
            for k in range(SH.shape[2]):
                idx |= ((b >> SH[p, s, k]) & F4) << KSH[k]
            acc = A[r0 + p, idx]
            beta = abs(E[r0 + p, idx]) / acc if acc > 0 else 1.0
            W[r0 + p, idx] += alpha * beta * delta
            E[r0 + p, idx] += delta
            A[r0 + p, idx] += abs(delta)


@njit(cache=False)
def best_move(W, b, stage_exp):
    best_a, best_q, best_after, best_r, best_v = -1, 0.0, U(0), 0, 0.0
    for a in range(4):
        after, r = move(b, a)
        if after == b:
            continue
        v = value(W, after, stage_exp)
        if best_a < 0 or r + v > best_q:
            best_a, best_q, best_after, best_r, best_v = a, r + v, after, r, v
    return best_a, best_after, best_r, best_v


@njit(cache=False)
def _learn(W, E, A, b, delta, alpha, use_tc, stage_exp):
    if use_tc:
        update_tc(W, E, A, b, delta, alpha, stage_exp)
    else:
        update(W, b, alpha * delta, stage_exp)


@njit(cache=False)
def train_games(W, E, A, n_games, alpha, use_tc, backward, path, rew, out_score, out_exp, out_steps,
                stage_exp):
    for g in range(n_games):
        b = spawn(spawn(U(0)))
        score, steps = 0, 0
        if backward:
            T = 0
            while T < path.shape[0]:
                a, after, r, v = best_move(W, b, stage_exp)
                if a < 0:
                    break
                path[T] = after
                rew[T] = r
                T += 1
                score += r
                b = spawn(after)
            steps = T
            target = 0.0
            for t in range(T - 1, -1, -1):
                delta = target - value(W, path[t], stage_exp)
                _learn(W, E, A, path[t], delta, alpha, use_tc, stage_exp)
                target = rew[t] + value(W, path[t], stage_exp)
        else:
            has_prev, prev = False, U(0)
            while True:
                a, after, r, v = best_move(W, b, stage_exp)
                if a < 0:
                    if has_prev:
                        _learn(W, E, A, prev, 0.0 - value(W, prev, stage_exp), alpha, use_tc, stage_exp)
                    break
                if has_prev:
                    _learn(W, E, A, prev, r + v - value(W, prev, stage_exp), alpha, use_tc, stage_exp)
                prev, has_prev = after, True
                score += r
                steps += 1
                b = spawn(after)
        out_score[g], out_exp[g], out_steps[g] = score, max_exp(b), steps


@njit(cache=False, nogil=True)
def train_games_nogil(W, E, A, n_games, alpha, use_tc, backward, path, rew, out_score, out_exp, out_steps,
                      stage_exp):
    """Same as train_games, but releases the GIL so several Python threads can train the SAME W/E/A at
    once (lock-free shared weights, 'Hogwild' style). The numba RNG state is per OS thread."""
    train_games(W, E, A, n_games, alpha, use_tc, backward, path, rew, out_score, out_exp, out_steps,
                stage_exp)




def run_bench(threads, games=100_000, alpha=0.01, seed=1, chunk=100):
    """From scratch, 1 stage, backward TD + TC, like the local test run T910 (6 threads) / T911 (12)."""
    W = np.zeros((NP_, TABLE), np.float32)
    E = np.zeros_like(W)
    A = np.zeros_like(W)
    lock = threading.Lock()
    state = {"claimed": 0, "steps": 0}

    def worker(tid):
        seed_rng(seed if tid == 0 else seed + 1_000_003 * tid)
        path = np.zeros(400_000, np.uint64)
        rew = np.zeros(400_000, np.int64)
        while True:
            with lock:
                if state["claimed"] >= games:
                    return
                n = min(chunk, games - state["claimed"])
                state["claimed"] += n
            sc, ex, st = (np.zeros(n, np.int64) for _ in range(3))
            train_games_nogil(W, E, A, n, alpha, True, True, path, rew, sc, ex, st, 13)
            with lock:
                state["steps"] += int(st.sum())

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker, args=(t,)) for t in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    el = time.perf_counter() - t0
    return state["steps"] / el, el, state["steps"]

# compile once (small run)
run_bench(1, games=50)
print("컴파일 완료\n")

LOCAL = {6: 4.39e6, 12: 6.17e6}  # local Ryzen 5 7500F, same benchmark (T910 / T911, 100k games)
ncpu = os.cpu_count() or 1
plan = sorted({t for t in (6, ncpu) if t <= max(ncpu, 1)} | ({ncpu} if ncpu < 6 else set()))
print("=== 학습 속도 (처음부터 10만 판, TD + TC) ===")
for th in plan:
    sps, el, st = run_bench(th)
    ref = LOCAL.get(th)
    cmp = f" | 로컬 같은 스레드 수 대비 {sps / ref:.0%}" if ref else ""
    print(f"스레드 {th:>2}: 초당 {sps / 1e6:.2f}M 스텝 ({st / 1e6:.0f}M 스텝, {el:.0f}초){cmp}")
print("\n참고: 로컬 PC 기준값 6스레드 4.39M, 12스레드 6.17M 스텝/초 (실제 본 학습은 6스레드 약 3.8~4.3M).")
print("이 출력 전체를 복사해서 알려 주세요.")
