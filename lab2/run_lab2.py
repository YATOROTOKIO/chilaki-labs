import os
import math
from decimal import Decimal, getcontext
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lab2.optimizers import (
    uniform_search,
    dichotomy_search,
    golden_section_search,
    fibonacci_search,
    brent_search,
)

os.makedirs("lab2/results", exist_ok=True)


def run_task_3():
    print("\n=== ЗАДАНИЕ 3: Изменение интервала неопределённости на (x - 0.37)^2 ===")
    f = lambda x: (x - 0.37) ** 2
    a, b = -2.0, 2.0
    eps = 1e-6

    res_dich = dichotomy_search(f, a, b, eps_x=eps, delta=1e-4)  # заметное delta=1e-4 для наглядности
    res_gold = golden_section_search(f, a, b, eps_x=eps)
    res_fib = fibonacci_search(f, a, b, eps_x=eps)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for res, lbl in [(res_dich, "Дихотомия (δ=1e-4)"), (res_gold, "Золотое сечение"), (res_fib, "Фибоначчи")]:
        lengths = np.array([bk - ak for ak, bk in res.history_intervals])
        ratios = lengths[1:] / lengths[:-1]
        axes[0].semilogy(range(len(lengths)), lengths, "o-", markersize=3, label=lbl)
        axes[1].plot(range(len(ratios)), ratios, "o-", markersize=3, label=lbl)

    axes[0].set_title("Длина интервала L_k (log)")
    axes[0].set_xlabel("Итерация k")
    axes[0].set_ylabel("L_k")
    axes[0].grid(True, alpha=0.4)
    axes[0].legend()

    axes[1].axhline((math.sqrt(5) - 1) / 2, color="gray", ls="--", label="τ ≈ 0.618")
    axes[1].axhline(0.5, color="black", ls=":", label="0.5")
    axes[1].set_title("Отношение соседних длин r_k = L_{k+1} / L_k")
    axes[1].set_xlabel("Итерация k")
    axes[1].set_ylabel("r_k")
    axes[1].grid(True, alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("lab2/results/fig1_interval_shrinkage.png", dpi=150)
    plt.close()
    print("График сохранён: lab2/results/fig1_interval_shrinkage.png")


def run_task_4():
    print("\n=== ЗАДАНИЕ 4: Сравнение функций, точности и бюджета ===")
    c, r = 0.37, 0.4
    funcs = {
        "f1 (x)": (lambda x: x, -2.0, lambda x: abs(x - (-2.0))),
        "f2 (-x)": (lambda x: -x, -2.0, lambda x: abs(x - 2.0)),
        "f3 ((x-c)^2)": (lambda x: (x - c) ** 2, 0.0, lambda x: abs(x - c)),
        "f4 (|x-c|)": (lambda x: abs(x - c), 0.0, lambda x: abs(x - c)),
        "f5 ((x-c)^4)": (lambda x: (x - c) ** 4, 0.0, lambda x: abs(x - c)),
        "f6 (flat)": (lambda x: (max(abs(x - c) - r, 0.0)) ** 2, 0.0, lambda x: max(0.0, abs(x - c) - r)),
    }

    # 4.1 Проверка f0(x)=1 и граничного минимума (x-2)^2 при eps=1e-4
    print("\n--- 4.1 Проверка f0(x)=1 и (x-2)^2 при eps=1e-4 ---")
    for name, fn, f_star, dist_fn in [
        ("f0(x)=1", lambda x: 1.0, 1.0, lambda x: 0.0),
        ("(x-2)^2", lambda x: (x - 2.0) ** 2, 0.0, lambda x: abs(x - 2.0)),
    ]:
        for m_fn in [uniform_search, dichotomy_search, golden_section_search, fibonacci_search]:
            res = m_fn(fn, -2.0, 2.0, eps_x=1e-4)
            print(f"{name:8s} | {res.method:9s} | Nf={res.nf:5d} | x_hat={res.x_hat:+.6f} | Ex={dist_fn(res.x_hat):.2e}")

    # 4.2 Заданная точность
    print("\n--- 4.2 Заданная точность eps_x in {1e-2, 1e-4, 1e-6} ---")
    rows_tol = []
    for fname, (fn, f_star, dist_fn) in funcs.items():
        for eps in [1e-2, 1e-4, 1e-6]:
            for m_fn in [uniform_search, dichotomy_search, golden_section_search, fibonacci_search]:
                res = m_fn(fn, -2.0, 2.0, eps_x=eps)
                L_end = res.interval[1] - res.interval[0]
                ex = dist_fn(res.x_hat) if not math.isnan(res.x_hat) else float("nan")
                ef = (res.f_hat - f_star) if not math.isnan(res.f_hat) else float("nan")
                rows_tol.append({
                    "func": fname, "method": res.method, "eps": eps, "Nf": res.nf,
                    "L": f"{L_end:.2e}", "x_hat": f"{res.x_hat:.6f}", "Ex": f"{ex:.2e}",
                    "Ef": f"{ef:.2e}", "stop": res.stop_reason,
                })
    df_tol = pd.DataFrame(rows_tol)
    df_tol.to_csv("lab2/results/table_4_2_tolerance.csv", index=False)
    print(df_tol[df_tol["func"] == "f3 ((x-c)^2)"].to_string(index=False))

    # 4.3 Заданный бюджет N in {10, 20, 40} на f3 и f6
    print("\n--- 4.3 Заданный бюджет N in {10, 20, 40} на f3 и f6 ---")
    rows_bud = []
    for fname in ["f3 ((x-c)^2)", "f6 (flat)"]:
        fn, f_star, dist_fn = funcs[fname]
        for N in [10, 20, 40]:
            for m_fn in [uniform_search, dichotomy_search, golden_section_search, fibonacci_search]:
                res = m_fn(fn, -2.0, 2.0, budget=N)
                L_end = res.interval[1] - res.interval[0]
                rows_bud.append({
                    "func": fname, "method": res.method, "N": N, "Nf": res.nf,
                    "L": f"{L_end:.3e}", "x_hat": f"{res.x_hat:.6f}",
                    "Ex": f"{dist_fn(res.x_hat):.2e}", "Ef": f"{res.f_hat - f_star:.2e}",
                    "stop": res.stop_reason,
                })
    df_bud = pd.DataFrame(rows_bud)
    df_bud.to_csv("lab2/results/table_4_3_budget.csv", index=False)
    print(df_bud.to_string(index=False))


def run_task_5():
    print("\n=== ЗАДАНИЕ 5: Нарушение унимодальности g(x) ===")
    g = lambda x: min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)
    x_star = 1.2
    g_star = 0.0

    for seg in [(-2.0, 2.0), (0.5, 2.0)]:
        print(f"\nОтрезок {seg}:")
        for m_fn in [uniform_search, dichotomy_search, golden_section_search, fibonacci_search]:
            res = m_fn(g, seg[0], seg[1], eps_x=1e-4)
            lost_step = None
            for idx, (ak, bk) in enumerate(res.history_intervals):
                if not (ak <= x_star <= bk):
                    lost_step = (idx, (ak, bk), res.history_points[idx - 1] if idx > 0 else None)
                    break
            print(
                f"  {res.method:9s} | x_hat={res.x_hat:+.5f} | Ex={abs(res.x_hat - x_star):.2e} | "
                f"Ef={res.f_hat - g_star:.2e} | потеря x* на шаге: {lost_step}"
            )


def run_task_6():
    print("\n=== ЗАДАНИЕ 6: Масштабирование f_tilde(x) = A * f(x) + B ===")
    c = 0.37
    for fname, base_f in [("f3", lambda x: (x - c) ** 2), ("f5", lambda x: (x - c) ** 4)]:
        print(f"\nФункция {fname}:")
        for A in [1e-12, 1.0, 1e12]:
            for B in [0.0, 1e16]:
                f_tilde = lambda x, A=A, B=B: A * base_f(x) + B
                res = golden_section_search(f_tilde, -2.0, 2.0, eps_x=1e-6)
                ex = abs(res.x_hat - c)
                ef_orig = base_f(res.x_hat)
                print(f"  A={A:.0e}, B={B:.0e} | Nf={res.nf:2d} | x_hat={res.x_hat:+.6f} | Ex={ex:.2e} | Ef_orig={ef_orig:.2e}")

    # Проверка точной арифметики через Decimal (80 знаков) для A=1e-12, B=1e16
    getcontext().prec = 80
    c_dec = Decimal("0.37")
    val1 = Decimal("1e-12") * (Decimal("-0.47213595") - c_dec) ** 2 + Decimal("1e16")
    val2 = Decimal("1e-12") * (Decimal("0.47213595") - c_dec) ** 2 + Decimal("1e16")
    print(f"Разность в 80-значной арифметике (Decimal): {val1 - val2:.3e} (в float64 она равна 0.0)")


def run_task_7():
    print("\n=== ЗАДАНИЕ 7: Сравнение метода Брента с золотым сечением ===")
    c = 0.37
    funcs = {
        "f3 ((x-c)^2)": lambda x: (x - c) ** 2,
        "f4 (|x-c|)": lambda x: abs(x - c),
        "f5 ((x-c)^4)": lambda x: (x - c) ** 4,
    }
    rows = []
    for fname, fn in funcs.items():
        for eps in [1e-4, 1e-6]:
            r_gold = golden_section_search(fn, -2.0, 2.0, eps_x=eps)
            r_brent = brent_search(fn, -2.0, 2.0, eps_x=eps)
            p_cnt = r_brent.step_types.count("parabolic")
            g_cnt = r_brent.step_types.count("golden")
            rows.append({
                "func": fname, "eps": eps,
                "gold_Nf": r_gold.nf, "gold_Ex": f"{abs(r_gold.x_hat - c):.2e}",
                "brent_Nf": r_brent.nf, "brent_Ex": f"{abs(r_brent.x_hat - c):.2e}",
                "brent_steps(P/G)": f"{p_cnt}/{g_cnt}", "brent_stop": r_brent.stop_reason,
            })
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    run_task_3()
    run_task_4()
    run_task_5()
    run_task_6()
    run_task_7()
