import os
import time
import math
import matplotlib.pyplot as plt

from lab1.solvers import (
    count_naive,
    count_fastpow,
    count_iter,
    count_sp_naive,
    count_sp_fastpow,
    count_sp_iter,
)

os.makedirs("lab1/plots", exist_ok=True)


def linear_slope(xs, ys):
    # Коэффициент наклона прямой методом наименьших квадратов (чистый Python)
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return num / den


def neighbors(a, b, c):
    pts = [
        ("a+1", ((a + 1) % b, b, c)),
        ("a-1", ((a - 1) % b, b, c)),
        ("c+1", (a, b, (c + 1) % b)),
        ("c-1", (a, b, (c - 1) % b)),
    ]
    if b + 1 >= 2:
        pts.append(("b+1", (a % (b + 1), b + 1, c % (b + 1))))
    if b - 1 >= 2:
        pts.append(("b-1", (a % (b - 1), b - 1, c % (b - 1))))
    return pts


def calc_sensitivity(p, p_new, solver):
    denom = max(abs(p_new[i] - p[i]) / max(abs(p[i]), 1) for i in range(3))
    if denom == 0:
        return 0.0
    n1 = solver(*p)
    n2 = solver(*p_new)
    return (abs(n2 - n1) / max(n1, 1)) / denom


def calc_kappa(p, solver):
    vals = [calc_sensitivity(p, p_new, solver) for _, p_new in neighbors(*p)]
    return max(vals) if vals else 0.0


# 1. Проверочная таблица (п. 6.1)
print("--- 6.1 Проверочная таблица ---")
check_pts = [(2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1)]
for a, b, c in check_pts:
    r1, r2, r3 = count_naive(a, b, c), count_fastpow(a, b, c), count_iter(a, b, c)
    assert r1 == r2 == r3
    print(f"a={a}, b={b}, c={c} -> N={r1}")


# 2. Замеры времени на полном диапазоне (п. 6.2)
print("\n--- 6.2 Замеры времени (a=2, c=1) ---")
b_list = [100, 300, 1000, 3000, 10000]
times_naive, times_fast, times_iter = [], [], []

for b in b_list:
    t0 = time.perf_counter()
    count_naive(2, b, 1)
    times_naive.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    for _ in range(20):
        count_fastpow(2, b, 1)
    times_fast.append((time.perf_counter() - t0) / 20)

    t0 = time.perf_counter()
    for _ in range(20):
        count_iter(2, b, 1)
    times_iter.append((time.perf_counter() - t0) / 20)

print(f"{'b':>8} | {'naive, с':>12} | {'fastpow, с':>12} | {'iter, с':>12}")
print("-" * 52)
for i in range(len(b_list)):
    print(f"{b_list[i]:>8} | {times_naive[i]:>12.6f} | {times_fast[i]:>12.6f} | {times_iter[i]:>12.6f}")

log_b = [math.log10(b) for b in b_list[-3:]]
k_naive = linear_slope(log_b, [math.log10(t) for t in times_naive[-3:]])
k_fast = linear_slope(log_b, [math.log10(t) for t in times_fast[-3:]])
k_iter = linear_slope(log_b, [math.log10(t) for t in times_iter[-3:]])

print(f"\nНаклоны в log-log: naive={k_naive:.2f}, fastpow={k_fast:.2f}, iter={k_iter:.2f}")
print(f"При b=10^4 naive медленнее iter в {times_naive[-1] / times_iter[-1]:.1f} раз")
print(f"Оценка времени naive для b=10^5: ~{times_naive[-1] * (10 ** k_naive):.1f} с")

# График строится через matplotlib
plt.figure(figsize=(7, 5))
plt.loglog(b_list, times_naive, "o-", label=f"naive (наклон ~ {k_naive:.2f})")
plt.loglog(b_list, times_fast, "s-", label=f"fastpow (наклон ~ {k_fast:.2f})")
plt.loglog(b_list, times_iter, "^-", label=f"iter (наклон ~ {k_iter:.2f})")
plt.xlabel("b")
plt.ylabel("Время, с")
plt.title("Время работы на полном диапазоне (a=2, c=1)")
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig("lab1/plots/timing_full.png", dpi=150)
plt.close()


# 3. Чувствительность и число обусловленности (п. 7.2)
print("\n--- 7.2 Чувствительность ---")
jumps_c = []
for b in [7, 11, 13, 17]:
    for a in [2, 3, 5]:
        for c in range(b):
            n_cur = count_iter(a, b, c)
            n_next = count_iter(a, b, (c + 1) % b)
            if abs(n_cur - n_next) >= 2:
                jumps_c.append((a, b, c, n_cur, n_next))
print("Примеры скачков при c -> c+1 (a, b, c, N(c), N(c+1)):", jumps_c[:5])

print("\nПримеры возмущений a -> a+-1 и b -> b+-1 (при c=1):")
for b in [7, 11, 13]:
    a, c = 2, 1
    n0 = count_iter(a, b, c)
    na = count_iter((a + 1) % b, b, c)
    nb = count_iter(a % (b + 1), b + 1, c % (b + 1))
    print(f"  p=({a},{b},{c}): N={n0}, N(a+1)={na}, N(b+1)={nb}")

pts_10 = [
    (2, 7, 1), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1),
    (5, 13, 2), (2, 17, 1), (1, 11, 1), (4, 16, 0), (2, 16, 3),
]
print("\nkappa_lab для 10 точек:")
for p in pts_10:
    print(f"  p={p}: N={count_iter(*p)}, kappa={calc_kappa(p, count_iter):.3f}")

zero_cases = []
for b in range(5, 15):
    for a in range(2, b):
        for c in range(b):
            if count_iter(a, b, c) == 0:
                for name, p_new in neighbors(a, b, c):
                    n_new = count_iter(*p_new)
                    if n_new > 0:
                        s_reg = calc_sensitivity((a, b, c), p_new, count_iter)
                        zero_cases.append(((a, b, c), name, p_new, n_new, round(s_reg, 3)))
                        break
            if len(zero_cases) >= 4:
                break
        if len(zero_cases) >= 4:
            break
    if len(zero_cases) >= 4:
        break
print("\nПереходы N=0 -> N>0 (p, шаг, p', N(p'), S_reg):", zero_cases)

n_values = []
best_k, best_p = -1.0, None
stable_p = None
bs_50, shares = [], []

for b in range(2, 51):
    changed = 0
    for a in range(b):
        for c in range(b):
            n_val = count_iter(a, b, c)
            n_values.append(n_val)
            kv = calc_kappa((a, b, c), count_iter)
            if kv > best_k:
                best_k, best_p = kv, (a, b, c)
            if kv == 0 and stable_p is None:
                stable_p = (a, b, c)
            if kv > 0:
                changed += 1
    bs_50.append(b)
    shares.append(changed / (b * b))

zero_cnt = sum(1 for v in n_values if v == 0)
ge2_cnt = sum(1 for v in n_values if v >= 2)
print(f"\nПри b <= 50: всего точек = {len(n_values)}, с N=0: {zero_cnt}, с N>=2: {ge2_cnt}")
print(f"Макс. kappa_lab = {best_k:.2f} в точке {best_p}")
print(f"Устойчивая точка (kappa=0): {stable_p}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.hist([v for v in n_values if v <= 15], bins=range(0, 17), align="left", rwidth=0.8)
ax1.set_title("Распределение N(a, b, c) при b <= 50")
ax1.set_xlabel("N")
ax1.set_ylabel("Число троек")
ax1.grid(True, alpha=0.4)

ax2.plot(bs_50, shares, "o-", markersize=4)
ax2.set_title("Доля точек с изменением N от модуля b")
ax2.set_xlabel("b")
ax2.set_ylabel("Доля точек (ΔN != 0)")
ax2.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("lab1/plots/b50_stats.png", dpi=150)
plt.close()


# 4. Разреженная модель (п. 8.3)
print("\n--- 8.3 Разреженная модель (k=500) ---")
for b in [500, 2000, 10000]:
    assert count_sp_naive(2, b, 1) == count_sp_fastpow(2, b, 1) == count_sp_iter(2, b, 1)

sp_bs = [10**3, 10**5, 10**7, 10**9, 10**12, 10**15]
base_naive = 0.0
base_iter = 0.0

print(f"{'b':<10} | {'count_sp_naive':<26} | {'count_sp_fastpow':<16} | {'count_sp_iter':<26}")
print("-" * 86)

for b in sp_bs:
    if b <= 10**5:
        t0 = time.perf_counter()
        count_sp_naive(2, b, 1)
        dt = time.perf_counter() - t0
        if b == 10**5:
            base_naive = dt
        col_naive = f"{dt:.5f} с"
    else:
        col_naive = f"не выполнять (~{base_naive * (b / 10**5):.1f} с)"

    t0 = time.perf_counter()
    for _ in range(50):
        count_sp_fastpow(2, b, 1)
    col_fast = f"{(time.perf_counter() - t0) / 50:.6f} с"

    if b <= 10**7:
        t0 = time.perf_counter()
        count_sp_iter(2, b, 1)
        dt = time.perf_counter() - t0
        if b == 10**7:
            base_iter = dt
        col_iter = f"{dt:.5f} с"
    else:
        col_iter = f"не выполнять (~{base_iter * (b / 10**7):.1f} с)"

    print(f"{b:<10.0e} | {col_naive:<26} | {col_fast:<16} | {col_iter:<26}")

print("\nkappa_lab для разреженной модели (a=2, c=1):")
for b in [10**6, 10**9, 10**12]:
    print(f"  b={b:.0e}: kappa={calc_kappa((2, b, 1), count_sp_fastpow):.2e}")
