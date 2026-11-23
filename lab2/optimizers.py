import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


class BudgetExceeded(Exception):
    pass


class EvalTracker:
    """Кэширующий счётчик обращений к функции f(x) с контролем бюджета."""

    def __init__(self, f: Callable[[float], float], max_evals: Optional[int] = None):
        self.f = f
        self.max_evals = max_evals
        self.cache: Dict[float, float] = {}

    @property
    def nf(self) -> int:
        return len(self.cache)

    def __call__(self, x: float) -> float:
        x = float(x)
        if x in self.cache:
            return self.cache[x]
        if self.max_evals is not None and len(self.cache) >= self.max_evals:
            raise BudgetExceeded()
        val = float(self.f(x))
        self.cache[x] = val
        return val


@dataclass
class OptResult:
    method: str
    x_hat: float
    f_hat: float
    interval: Tuple[float, float]
    iterations: int
    nf: int
    stop_reason: str
    history_intervals: List[Tuple[float, float]] = field(default_factory=list)
    history_points: List[Tuple[float, ...]] = field(default_factory=list)
    step_types: List[str] = field(default_factory=list)


def _finalize(
    method: str,
    f: Callable[[float], float],
    tracker: EvalTracker,
    ak: float,
    bk: float,
    iters: int,
    reason: str,
    hist_int: List[Tuple[float, float]],
    hist_pts: List[Tuple[float, ...]],
    step_types: Optional[List[str]] = None,
    total_budget: Optional[int] = None,
) -> OptResult:
    x_hat = 0.5 * (ak + bk)
    # Финальное вычисление f(x_hat) в пределах общего бюджета (если ещё не кэшировано)
    tracker.max_evals = total_budget
    if x_hat in tracker.cache:
        f_hat = tracker.cache[x_hat]
    elif total_budget is None or tracker.nf < total_budget:
        f_hat = tracker(x_hat)
    else:
        f_hat = float(f(x_hat))  # вне бюджета, если бюджет исчерпан полностью
    return OptResult(
        method=method,
        x_hat=x_hat,
        f_hat=f_hat,
        interval=(ak, bk),
        iterations=iters,
        nf=tracker.nf,
        stop_reason=reason,
        history_intervals=hist_int,
        history_points=hist_pts,
        step_types=step_types or [],
    )


# 1. Равномерный сеточный поиск
def uniform_search(
    f: Callable[[float], float],
    a: float,
    b: float,
    eps_x: Optional[float] = None,
    budget: Optional[int] = None,
    max_grid_limit: int = 100_000,
) -> OptResult:
    if budget is not None:
        # 2 конца + не более 1 финального -> до budget - 1 узлов (включая a и b)
        m = max(2, budget - 1)
    elif eps_x is not None:
        # Интервал локализации [x_{i-1}, x_{i+1}] имеет длину <= 2h <= 2*eps_x => h <= eps_x
        m = math.ceil((b - a) / eps_x) + 1
        if m > max_grid_limit:
            return OptResult(
                method="uniform",
                x_hat=float("nan"),
                f_hat=float("nan"),
                interval=(a, b),
                iterations=0,
                nf=m,
                stop_reason="превышен лимит",
            )
    else:
        raise ValueError("Нужно задать eps_x или budget")

    tracker = EvalTracker(f, max_evals=budget)
    fa = tracker(a)
    fb = tracker(b)
    xs = [a + i * (b - a) / (m - 1) for i in range(m)]
    ys = [fa] + [tracker(xs[i]) for i in range(1, m - 1)] + [fb]

    best_i = min(range(m), key=lambda i: ys[i])
    ak = xs[max(0, best_i - 1)]
    bk = xs[min(m - 1, best_i + 1)]
    reason = "budget" if budget is not None else "tolerance"
    return _finalize(
        "uniform", f, tracker, ak, bk, m - 2, reason, [(a, b), (ak, bk)], [tuple(xs)], total_budget=budget
    )


# 2. Метод дихотомии
def dichotomy_search(
    f: Callable[[float], float],
    a: float,
    b: float,
    eps_x: Optional[float] = None,
    budget: Optional[int] = None,
    delta: Optional[float] = None,
) -> OptResult:
    inner_limit = (budget - 1) if budget is not None else None
    tracker = EvalTracker(f, max_evals=inner_limit)
    tracker(a)
    tracker(b)

    if delta is None:
        delta = (eps_x * 0.5) if eps_x is not None else 1e-7 * (b - a)

    ak, bk = a, b
    hist_int = [(ak, bk)]
    hist_pts = []
    iters = 0
    reason = "tolerance"

    while True:
        if eps_x is not None and (bk - ak) <= 2.0 * eps_x:
            reason = "tolerance"
            break
        mid = 0.5 * (ak + bk)
        c, d = mid - delta, mid + delta
        if c <= ak or d >= bk or c >= d:
            reason = "precision_limit"
            break
        try:
            fc = tracker(c)
            fd = tracker(d)
        except BudgetExceeded:
            reason = "budget"
            break

        iters += 1
        hist_pts.append((c, d))
        if fc <= fd:
            bk = d
        else:
            ak = c
        hist_int.append((ak, bk))

    return _finalize("dichotomy", f, tracker, ak, bk, iters, reason, hist_int, hist_pts, total_budget=budget)


# 3. Метод золотого сечения
def golden_section_search(
    f: Callable[[float], float],
    a: float,
    b: float,
    eps_x: Optional[float] = None,
    budget: Optional[int] = None,
) -> OptResult:
    tau = (math.sqrt(5.0) - 1.0) / 2.0
    inner_limit = (budget - 1) if budget is not None else None
    tracker = EvalTracker(f, max_evals=inner_limit)
    tracker(a)
    tracker(b)

    ak, bk = a, b
    hist_int = [(ak, bk)]
    hist_pts = []
    iters = 0
    reason = "tolerance"

    c = bk - tau * (bk - ak)
    d = ak + tau * (bk - ak)
    fc = None
    fd = None

    while True:
        if eps_x is not None and (bk - ak) <= 2.0 * eps_x:
            reason = "tolerance"
            break
        if c <= ak or d >= bk or c >= d:
            reason = "precision_limit"
            break
        try:
            if fc is None:
                fc = tracker(c)
            if fd is None:
                fd = tracker(d)
        except BudgetExceeded:
            reason = "budget"
            break

        iters += 1
        hist_pts.append((c, d))
        if fc <= fd:
            bk = d
            d, fd = c, fc
            c = bk - tau * (bk - ak)
            fc = None
        else:
            ak = c
            c, fc = d, fd
            d = ak + tau * (bk - ak)
            fd = None
        hist_int.append((ak, bk))

    return _finalize("golden", f, tracker, ak, bk, iters, reason, hist_int, hist_pts, total_budget=budget)


# 4. Метод Фибоначчи
def fibonacci_search(
    f: Callable[[float], float],
    a: float,
    b: float,
    eps_x: Optional[float] = None,
    budget: Optional[int] = None,
) -> OptResult:
    inner_limit = (budget - 1) if budget is not None else None
    tracker = EvalTracker(f, max_evals=inner_limit)
    tracker(a)
    tracker(b)

    fib = [1, 1]
    if budget is not None:
        # На внутренние шаги доступно не более budget - 3 новых точек => n - 1 <= budget - 3
        n = max(2, budget - 2)
        while len(fib) <= n:
            fib.append(fib[-1] + fib[-2])
    elif eps_x is not None:
        target = (b - a) / (2.0 * eps_x)
        while fib[-1] < target:
            fib.append(fib[-1] + fib[-2])
        n = len(fib) - 1
    else:
        raise ValueError("Нужно задать eps_x или budget")

    ak, bk = a, b
    hist_int = [(ak, bk)]
    hist_pts = []
    iters = 0
    reason = "tolerance"

    c = ak + (fib[n - 2] / fib[n]) * (bk - ak)
    d = ak + (fib[n - 1] / fib[n]) * (bk - ak)
    fc = None
    fd = None

    for k in range(1, n):
        if eps_x is not None and (bk - ak) <= 2.0 * eps_x:
            reason = "tolerance"
            break
        if k == n - 1:
            # Последний шаг: точки совпадают в середине, делаем малое возмущение
            d = min(bk - 1e-15, c + 1e-12 * (bk - ak))
            fd = None
        try:
            if fc is None:
                fc = tracker(c)
            if fd is None:
                fd = tracker(d)
        except BudgetExceeded:
            reason = "budget"
            break

        iters += 1
        hist_pts.append((c, d))
        if fc <= fd:
            bk = d
            d, fd = c, fc
            if k < n - 1:
                c = ak + (fib[n - k - 2] / fib[n - k]) * (bk - ak)
                fc = None
        else:
            ak = c
            c, fc = d, fd
            if k < n - 1:
                d = ak + (fib[n - k - 1] / fib[n - k]) * (bk - ak)
                fd = None
        hist_int.append((ak, bk))
    else:
        reason = "budget" if budget is not None else "tolerance"

    return _finalize("fibonacci", f, tracker, ak, bk, iters, reason, hist_int, hist_pts, total_budget=budget)


# 5. Метод Брента (комбинация параболической интерполяции и золотого сечения)
def brent_search(
    f: Callable[[float], float],
    a: float,
    b: float,
    eps_x: float = 1e-6,
    budget: Optional[int] = None,
) -> OptResult:
    golden_c = 0.5 * (3.0 - math.sqrt(5.0))  # 1 - tau ≈ 0.381966
    inner_limit = (budget - 1) if budget is not None else None
    tracker = EvalTracker(f, max_evals=inner_limit)
    tracker(a)
    tracker(b)

    ak, bk = a, b
    x = w = v = ak + golden_c * (bk - ak)
    fx = fw = fv = tracker(x)
    d_step = e_step = 0.0

    hist_int = [(ak, bk)]
    hist_pts = []
    step_types = []
    iters = 0
    reason = "tolerance"

    while True:
        xm = 0.5 * (ak + bk)
        tol1 = 1e-8 * abs(x) + eps_x / 3.0
        tol2 = 2.0 * tol1
        if abs(x - xm) <= tol2 - 0.5 * (bk - ak):
            reason = "tolerance"
            break

        p = q = r = 0.0
        if abs(e_step) > tol1:
            # Параболическая интерполяция через x, w, v (выделение полного квадрата)
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            else:
                q = -q
            r, e_step = e_step, d_step

        # Условия принятия параболического шага
        if abs(p) < abs(0.5 * q * r) and p > q * (ak - x) and p < q * (bk - x):
            d_step = p / q
            u = x + d_step
            if (u - ak) < tol2 or (bk - u) < tol2:
                d_step = tol1 if x < xm else -tol1
            stype = "parabolic"
        else:
            e_step = (bk - x) if x < xm else (ak - x)
            d_step = golden_c * e_step
            stype = "golden"

        u = x + (d_step if abs(d_step) >= tol1 else (tol1 if d_step > 0 else -tol1))
        try:
            fu = tracker(u)
        except BudgetExceeded:
            reason = "budget"
            break

        iters += 1
        step_types.append(stype)
        hist_pts.append((u,))

        if fu <= fx:
            if u < x:
                bk = x
            else:
                ak = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                ak = u
            else:
                bk = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu

        hist_int.append((ak, bk))

    return _finalize("brent", f, tracker, ak, bk, iters, reason, hist_int, hist_pts, step_types, total_budget=budget)
