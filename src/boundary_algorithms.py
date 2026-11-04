import cv2
import numpy as np


def build_cost_map(image):
    """Ortak Sobel tabanli piksel maliyeti."""

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    blur = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    gx = cv2.Sobel(
        blur, cv2.CV_32F, 1, 0
    )

    gy = cv2.Sobel(
        blur, cv2.CV_32F, 0, 1
    )

    gradient = cv2.magnitude(gx, gy)

    scale = max(
        np.percentile(gradient, 99),
        1e-6
    )

    normalized = np.clip(
        gradient / scale, 0, 1
    )

    return 1 + 9 * (1 - normalized)


def solve_dp(cost, A, B, ymin, ymax):
    """Saga ilerleyen dinamik programlama."""

    h, w = cost.shape

    x0, x1 = A[0], B[0]

    assert 0 <= x0 < x1 < w
    assert 0 <= ymin <= ymax < h
    assert ymin <= A[1] <= ymax
    assert ymin <= B[1] <= ymax

    width = x1 - x0 + 1
    height = ymax - ymin + 1

    dp = np.full(
        (width, height), np.inf
    )

    previous = np.full(
        (width, height), -1, dtype=int
    )

    dp[0, A[1] - ymin] = 0

    for xi in range(1, width):
        x = x0 + xi

        for yi in range(height):
            y = ymin + yi

            for dy in (-1, 0, 1):
                py = yi + dy

                if 0 <= py < height:
                    step = (
                        np.sqrt(2)
                        if dy != 0 else 1.0
                    )

                    candidate = (
                        dp[xi - 1, py]
                        + cost[y, x] * step
                    )

                    if candidate < dp[xi, yi]:
                        dp[xi, yi] = candidate
                        previous[xi, yi] = py

    yi = B[1] - ymin
    total = float(dp[-1, yi])

    assert np.isfinite(total), (
        "DP yol bulamadi!"
    )

    path = []

    for xi in range(width - 1, -1, -1):
        path.append(
            (x0 + xi, ymin + yi)
        )

        if xi > 0:
            yi = previous[xi, yi]

    path.reverse()

    return path, total


def solve_dijkstra(cost, A, B, ymin, ymax, allowed=None):
    """8 komsulu piksel grafi uzerinde Dijkstra."""

    import heapq

    h, w = cost.shape
    x0, x1 = A[0], B[0]

    assert 0 <= x0 < x1 < w
    assert 0 <= ymin <= ymax < h
    assert ymin <= A[1] <= ymax
    assert ymin <= B[1] <= ymax

    roi = cost[ymin:ymax + 1, x0:x1 + 1]
    height, width = roi.shape

    if allowed is not None:
        assert allowed.shape == roi.shape
        assert allowed.dtype == np.bool_

    start = (A[1] - ymin, 0)
    goal = (B[1] - ymin, width - 1)

    dist = np.full((height, width), np.inf)
    previous = {}
    visited = np.zeros((height, width), dtype=bool)

    dist[start] = 0.0
    queue = [(0.0, *start)]
    processed = 0

    while queue:
        current, r, c = heapq.heappop(queue)

        if visited[r, c]:
            continue

        visited[r, c] = True
        processed += 1

        if (r, c) == goal:
            break

        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue

                nr, nc = r + dr, c + dc

                if not (
                    0 <= nr < height
                    and 0 <= nc < width
                ):
                    continue

                if visited[nr, nc]:
                    continue

                if allowed is not None and not allowed[nr, nc]:
                    continue

                step = np.hypot(dr, dc)

                candidate = (
                    current + roi[nr, nc] * step
                )

                if candidate < dist[nr, nc]:
                    dist[nr, nc] = candidate
                    previous[(nr, nc)] = (r, c)

                    heapq.heappush(
                        queue, (candidate, nr, nc)
                    )

    total = float(dist[goal])
    assert np.isfinite(total), "Dijkstra yol bulamadi!"

    path_rc = [goal]
    point = goal

    while point != start:
        point = previous[point]
        path_rc.append(point)

    path_rc.reverse()

    path = [
        (c + x0, r + ymin)
        for r, c in path_rc
    ]

    return path, total, processed


def solve_hybrid(cost, A, B, ymin, ymax, radius=8):
    """DP koridoru icinde Dijkstra."""

    assert radius >= 0

    dp_path, dp_cost = solve_dp(
        cost, A, B, ymin, ymax
    )

    width = B[0] - A[0] + 1
    height = ymax - ymin + 1

    corridor = np.zeros(
        (height, width), dtype=bool
    )

    for x, y in dp_path:
        col = x - A[0]
        y1 = max(ymin, y - radius) - ymin
        y2 = min(ymax + 1, y + radius + 1) - ymin

        corridor[y1:y2, col] = True

    path, total, processed = solve_dijkstra(
        cost, A, B, ymin, ymax,
        allowed=corridor
    )

    assert total <= dp_cost + 1e-6

    return (
        path,
        total,
        processed,
        int(np.count_nonzero(corridor))
    )
