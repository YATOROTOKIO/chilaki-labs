def get_sparse_y(b, k=500):
    # Множество индексов Y(b) из раздела 8.1
    return {(i * (b - 1)) // (k - 1) for i in range(k)}


# Полный диапазон y in {0, ..., b - 1}

def count_naive(a: int, b: int, c: int) -> int:
    ans = 0
    for y in range(b):
        val = 1 % b  # при y = 0 даёт 1 (по условию 0^0 = 1)
        for _ in range(y):
            val = (val * a) % b
        if val == c:
            ans += 1
    return ans


def count_fastpow(a: int, b: int, c: int) -> int:
    ans = 0
    for y in range(b):
        if pow(a, y, b) == c:
            ans += 1
    return ans


def count_iter(a: int, b: int, c: int) -> int:
    ans = 0
    cur = 1 % b
    for _ in range(b):
        if cur == c:
            ans += 1
        cur = (cur * a) % b
    return ans


# Разреженная модель y in Y(b)

def count_sp_naive(a: int, b: int, c: int) -> int:
    ys = get_sparse_y(b, 500)
    ans = 0
    for y in ys:
        val = 1 % b
        for _ in range(y):
            val = (val * a) % b
        if val == c:
            ans += 1
    return ans


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    ys = get_sparse_y(b, 500)
    ans = 0
    for y in ys:
        if pow(a, y, b) == c:
            ans += 1
    return ans


def count_sp_iter(a: int, b: int, c: int) -> int:
    ys = get_sparse_y(b, 500)
    ans = 0
    cur = 1 % b
    for y in range(b):
        if y in ys and cur == c:
            ans += 1
        cur = (cur * a) % b
    return ans
