"""classic_ai.py -- shared helpers for the *Classic AI* course.

Everything here is small, pure Python / NumPy and written to be read.
The notebooks import this module as ``ca``.

Sections
--------
1. housekeeping (seeds, figure saving, slider helper)
2. generic search + grid maze + 8-puzzle
3. tic-tac-toe, minimax, alpha-beta, and a small abstract game tree
4. local search (landscape, hill climbing, annealing, 8-queens, genetic algorithm)
5. constraint satisfaction (map colouring, Sudoku)
6. propositional logic and forward chaining
7. probability (Bayes, naive Bayes)
8. early machine learning (perceptron, entropy, k-NN)
9. drawing helpers and animations
"""
from __future__ import annotations

import heapq
import itertools
import math
import os
import random
from collections import Counter, deque

import numpy as np
import matplotlib

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# ---------------------------------------------------------------------------
# 1. housekeeping
# ---------------------------------------------------------------------------
_DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "figures")


def set_docs_dir(path):
    """Where ``save_fig`` / ``save_gif`` write their files."""
    global _DOCS_DIR
    _DOCS_DIR = path
    os.makedirs(_DOCS_DIR, exist_ok=True)


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)


def set_plot_style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 120, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": False, "font.size": 10,
        "axes.titlesize": 11, "figure.autolayout": False,
    })


def save_fig(fig, name, dpi=110):
    os.makedirs(_DOCS_DIR, exist_ok=True)
    path = os.path.join(_DOCS_DIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path


def save_gif(anim, name, fps=8, dpi=80):
    """Write a FuncAnimation as a small GIF with the pillow writer."""
    from matplotlib.animation import PillowWriter
    os.makedirs(_DOCS_DIR, exist_ok=True)
    path = os.path.join(_DOCS_DIR, name)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(anim._fig)
    return path


def gif_size_kb(name):
    return os.path.getsize(os.path.join(_DOCS_DIR, name)) / 1024


def step_slider(draw, n_steps, description="step"):
    """Show an interactive slider that calls ``draw(step)`` (0 .. n_steps-1).

    Works in Jupyter and Colab.  When ``ipywidgets`` is missing (or the page is
    only being *rendered*, e.g. on GitHub, or run headless in CI) the slider is
    skipped and the last step is drawn as a normal static figure, so the cell
    never fails.
    """
    try:
        import ipywidgets as widgets
        from IPython import get_ipython
        from IPython.display import display
        ip = get_ipython()
        if ip is None or not hasattr(ip, "kernel") or os.environ.get("CLASSIC_AI_STATIC"):
            raise ImportError("no interactive kernel")
    except Exception:
        draw(n_steps - 1)
        plt.show()
        print("(Interactive slider needs Jupyter or Colab - showing the final step instead.)")
        return None
    slider = widgets.IntSlider(value=0, min=0, max=n_steps - 1, step=1,
                               description=description,
                               layout=widgets.Layout(width="60%"))
    out = widgets.Output()

    def _update(change=None):
        with out:
            out.clear_output(wait=True)
            draw(slider.value)
            plt.show()

    slider.observe(_update, names="value")
    display(widgets.VBox([slider, out]))
    _update()
    # Also leave one static picture in the notebook so it still renders on GitHub.
    draw(n_steps - 1)
    plt.show()
    return None


# ---------------------------------------------------------------------------
# 2. generic search, grid mazes, 8-puzzle
# ---------------------------------------------------------------------------
def graph_search(start, neighbors, is_goal, method="bfs", h=None):
    """One search routine for every strategy in notebooks 03 and 04.

    ``neighbors(state)`` yields ``(next_state, step_cost)``.
    ``method``: 'bfs', 'dfs', 'ucs', 'greedy', 'astar'.
    Returns a dict with ``order`` (states in the order they were *expanded*),
    ``path`` (start..goal or None), ``cost`` and ``parent``.
    """
    if method in ("greedy", "astar") and h is None:
        raise ValueError("greedy and astar need a heuristic h(state)")
    counter = itertools.count()          # tie-breaker -> deterministic
    g = {start: 0}
    parent = {start: None}
    expanded = set()
    order = []

    def priority(s):
        if method == "ucs":
            return g[s]
        if method == "greedy":
            return h(s)
        if method == "astar":
            return (g[s] + h(s), h(s))         # ties -> prefer states closer to the goal
        return 0

    if method == "bfs":
        frontier = deque([start])
        pop, push = frontier.popleft, frontier.append
    elif method == "dfs":
        frontier = [start]
        pop, push = frontier.pop, frontier.append
    else:
        frontier = [(priority(start), next(counter), start)]
        pop = lambda: heapq.heappop(frontier)[2]
        push = lambda s: heapq.heappush(frontier, (priority(s), next(counter), s))

    seen_for_queue = {start}
    while frontier:
        s = pop()
        if s in expanded:
            continue
        expanded.add(s)
        order.append(s)
        if is_goal(s):
            path, cur = [], s
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return {"order": order, "path": path[::-1], "cost": g[s], "parent": parent}
        nbrs = list(neighbors(s))
        if method == "dfs":
            nbrs = nbrs[::-1]            # so the first neighbour is tried first
        for nxt, c in nbrs:
            new_g = g[s] + c
            if method in ("ucs", "astar", "greedy"):
                if nxt not in g or (method != "greedy" and new_g < g[nxt]):
                    g[nxt] = new_g
                    parent[nxt] = s
                    push(nxt)
            elif nxt not in seen_for_queue:
                seen_for_queue.add(nxt)
                g[nxt] = new_g
                parent[nxt] = s
                push(nxt)
    return {"order": order, "path": None, "cost": math.inf, "parent": parent}


# --- grid mazes -----------------------------------------------------------
# '#' wall, '.' open (cost 1), '~' mud (cost 5), 'S' start, 'G' goal
MAZE = [
    "S.#...#.........",
    "...##.#..#.#.#..",
    "......#.........",
    ".#....##....###.",
    "...#.......##..#",
    ".#.......#....#.",
    ".#..............",
    "#.#.#..#........",
    "##......#.......",
    "...#...#...###..",
    "....#.#..#......",
    "........##.....G",
]

MUD_MAZE = [
    "S.~~###..#",
    "~.....~#.~",
    "~..#..~~##",
    ".~~..#~.~.",
    ".#...#.~~#",
    "...#.~.~~#",
    ".~......~~",
    "....~~~..G",
]

OPEN_ROOM = [
    "S...............",
    "................",
    "......####......",
    "......####......",
    "......####......",
    "......####......",
    "................",
    "..............G.",
]

_MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]      # up, right, down, left


def parse_grid(rows):
    """Return (walls, cost, start, goal) where cost[r][c] is the step cost."""
    h, w = len(rows), len(rows[0])
    wall = np.zeros((h, w), bool)
    cost = np.ones((h, w), int)
    start = goal = None
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch == "#":
                wall[r, c] = True
            elif ch == "~":
                cost[r, c] = 5
            elif ch == "S":
                start = (r, c)
            elif ch == "G":
                goal = (r, c)
    return wall, cost, start, goal


def grid_neighbors(rows):
    wall, cost, _, _ = parse_grid(rows)
    h, w = wall.shape

    def nb(s):
        r, c = s
        for dr, dc in _MOVES:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and not wall[rr, cc]:
                yield (rr, cc), int(cost[rr, cc])
    return nb


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def solve_grid(rows, method, heuristic="manhattan"):
    """Run one strategy on a maze given as a list of strings."""
    _, _, start, goal = parse_grid(rows)
    h = None
    if method in ("greedy", "astar"):
        h = (lambda s: manhattan(s, goal)) if heuristic == "manhattan" else (lambda s: 0)
    res = graph_search(start, grid_neighbors(rows), lambda s: s == goal, method, h)
    res["start"], res["goal"] = start, goal
    return res


# --- 8-puzzle ---------------------------------------------------------------
PUZZLE_GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)


def puzzle_neighbors(state):
    z = state.index(0)
    r, c = divmod(z, 3)
    for dr, dc in _MOVES:
        rr, cc = r + dr, c + dc
        if 0 <= rr < 3 and 0 <= cc < 3:
            t = rr * 3 + cc
            s = list(state)
            s[z], s[t] = s[t], s[z]
            yield tuple(s), 1


def puzzle_scramble(n_moves=12, seed=0):
    """Scramble the goal by random legal moves (always solvable)."""
    rng = random.Random(seed)
    s, prev = PUZZLE_GOAL, None
    for _ in range(n_moves):
        options = [t for t, _ in puzzle_neighbors(s) if t != prev]
        prev, s = s, rng.choice(options)
    return s


def puzzle_misplaced(state):
    return sum(1 for i, v in enumerate(state) if v and v != PUZZLE_GOAL[i])


def puzzle_manhattan(state):
    d = 0
    for i, v in enumerate(state):
        if v:
            gi = v - 1
            d += abs(i // 3 - gi // 3) + abs(i % 3 - gi % 3)
    return d


def solve_puzzle(start, method="bfs", h=None):
    return graph_search(start, puzzle_neighbors, lambda s: s == PUZZLE_GOAL, method, h)


# ---------------------------------------------------------------------------
# 3. games: tic-tac-toe, minimax, alpha-beta, abstract trees
# ---------------------------------------------------------------------------
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def ttt_winner(b):
    for a, c, d in LINES:
        if b[a] != " " and b[a] == b[c] == b[d]:
            return b[a]
    return None


def ttt_moves(b):
    return [i for i, v in enumerate(b) if v == " "]


def ttt_play(b, i, p):
    return b[:i] + p + b[i + 1:]


def ttt_other(p):
    return "O" if p == "X" else "X"


def ttt_terminal_value(b):
    """+1 if X won, -1 if O won, 0 for a draw, None if the game goes on."""
    w = ttt_winner(b)
    if w == "X":
        return 1
    if w == "O":
        return -1
    if " " not in b:
        return 0
    return None


def minimax(b, player, stats=None):
    """Value of board ``b`` with ``player`` to move (X maximises, O minimises)."""
    if stats is not None:
        stats["nodes"] = stats.get("nodes", 0) + 1
    v = ttt_terminal_value(b)
    if v is not None:
        return v
    vals = (minimax(ttt_play(b, i, player), ttt_other(player), stats) for i in ttt_moves(b))
    return max(vals) if player == "X" else min(vals)


def alphabeta(b, player, alpha=-math.inf, beta=math.inf, stats=None, order=None):
    """Same value as minimax, but skips branches that cannot matter.

    ``order(b, moves)`` may re-order the moves (good ordering prunes more).
    """
    if stats is not None:
        stats["nodes"] = stats.get("nodes", 0) + 1
    v = ttt_terminal_value(b)
    if v is not None:
        return v
    moves = ttt_moves(b)
    if order is not None:
        moves = order(b, moves)
    if player == "X":
        best = -math.inf
        for i in moves:
            best = max(best, alphabeta(ttt_play(b, i, "X"), "O", alpha, beta, stats, order))
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best
    best = math.inf
    for i in moves:
        best = min(best, alphabeta(ttt_play(b, i, "O"), "X", alpha, beta, stats, order))
        beta = min(beta, best)
        if alpha >= beta:
            break
    return best


def best_move(b, player, use_alphabeta=True):
    """Return (move, value) for ``player``. Ties go to the lowest square."""
    best_i, best_v = None, None
    for i in ttt_moves(b):
        nb = ttt_play(b, i, player)
        v = alphabeta(nb, ttt_other(player)) if use_alphabeta else minimax(nb, ttt_other(player))
        if best_v is None or (player == "X" and v > best_v) or (player == "O" and v < best_v):
            best_i, best_v = i, v
    return best_i, best_v


def center_first(b, moves):
    """Move-ordering heuristic: centre, then corners, then edges."""
    rank = {4: 0, 0: 1, 2: 1, 6: 1, 8: 1}
    return sorted(moves, key=lambda m: rank.get(m, 2))


def edges_first(b, moves):
    """A deliberately poor ordering: edges, then corners, then the centre."""
    rank = {4: 2, 0: 1, 2: 1, 6: 1, 8: 1}
    return sorted(moves, key=lambda m: rank.get(m, 0))


def play_game(x_policy, o_policy, start=" " * 9, first="X"):
    """Play a whole game; policies map (board, player) -> square."""
    b, p = start, first
    history = [b]
    while ttt_terminal_value(b) is None:
        i = (x_policy if p == "X" else o_policy)(b, p)
        b = ttt_play(b, i, p)
        history.append(b)
        p = ttt_other(p)
    return ttt_winner(b), history


def random_policy(rng):
    return lambda b, p: rng.choice(ttt_moves(b))


def minimax_policy(b, p):
    return best_move(b, p)[0]


# --- abstract game tree used for the pictures --------------------------------
# root = MAX, level 1 = MIN, level 2 = MAX, leaves.  3 x 3 x 3 = 27 leaves.
GAME_TREE = [
    [[3, 5, 6], [9, 1, 2], [0, 7, 4]],
    [[2, 1, 3], [8, 4, 5], [6, 2, 7]],
    [[1, 0, 2], [4, 3, 1], [5, 9, 6]],
]


def tree_node(tree, path):
    for i in path:
        tree = tree[i]
    return tree


def tree_is_leaf(tree, path):
    return not isinstance(tree_node(tree, path), list)


def tree_players(depth):
    return "MAX" if depth % 2 == 0 else "MIN"


def tree_trace(tree, prune=False):
    """Walk the tree and record one snapshot per event.

    Each snapshot is a dict with ``values`` (finished nodes), ``visited``
    (nodes reached), ``pruned`` (cut sub-trees), ``current`` and the final
    ``counts``.  With ``prune=True`` this is alpha-beta, otherwise minimax.
    """
    values, visited, pruned = {}, set(), set()
    snaps = []
    leaves = {"n": 0}

    def snap(cur, note="", ab=None):
        snaps.append({"values": dict(values), "visited": set(visited),
                      "pruned": set(pruned), "current": cur, "note": note, "ab": ab})

    def rec(path, alpha, beta):
        visited.add(path)
        node = tree_node(tree, path)
        if not isinstance(node, list):
            leaves["n"] += 1
            values[path] = node
            snap(path, f"leaf = {node}", (alpha, beta))
            return node
        snap(path, "visit", (alpha, beta))
        is_max = len(path) % 2 == 0
        best = -math.inf if is_max else math.inf
        for k in range(len(node)):
            v = rec(path + (k,), alpha, beta)
            if is_max:
                best = max(best, v)
                alpha = max(alpha, best)
            else:
                best = min(best, v)
                beta = min(beta, best)
            if prune and alpha >= beta and k < len(node) - 1:
                for j in range(k + 1, len(node)):
                    pruned.add(path + (j,))
                values[path] = best
                snap(path, f"prune (alpha={alpha}, beta={beta})", (alpha, beta))
                return best
        values[path] = best
        snap(path, f"value = {best}", (alpha, beta))
        return best

    root = rec((), -math.inf, math.inf)
    return {"snaps": snaps, "value": root, "leaves_visited": leaves["n"]}


def tree_best_child(tree):
    """Index of the root's best move (the child with the highest MIN-value)."""
    vals = []
    for k in range(len(tree)):
        sub = tree[k]
        vals.append(min(max(g) for g in sub))
    return int(np.argmax(vals)), vals


# ---------------------------------------------------------------------------
# 4. local search
# ---------------------------------------------------------------------------
def landscape(x):
    """A bumpy 1-D function with several hills; the tallest is near x = 8."""
    x = np.asarray(x, float)
    return (np.sin(1.2 * x) + 0.7 * np.sin(3.1 * x + 1.0) + 0.25 * x
            + 1.1 * np.exp(-((x - 8.2) ** 2) / 0.6))


def hill_climb_1d(x0, step=0.05, lo=0.0, hi=10.0, max_iter=200):
    xs = [x0]
    x = x0
    for _ in range(max_iter):
        cands = [min(hi, max(lo, x - step)), min(hi, max(lo, x + step))]
        best = max(cands, key=landscape)
        if landscape(best) <= landscape(x):
            break
        x = best
        xs.append(x)
    return np.array(xs)


def anneal_1d(x0, T0=2.0, cooling=0.985, n_iter=450, step=0.8, lo=0.0, hi=10.0, seed=0):
    rng = np.random.default_rng(seed)
    x, T = x0, T0
    xs, Ts = [x], [T]
    for _ in range(n_iter):
        cand = float(np.clip(x + rng.normal(0, step), lo, hi))
        d = float(landscape(cand) - landscape(x))
        if d > 0 or rng.random() < math.exp(d / max(T, 1e-9)):
            x = cand
        xs.append(x)
        Ts.append(T)
        T *= cooling
    return np.array(xs), np.array(Ts)


# --- 8 queens -----------------------------------------------------------------
def queens_conflicts(state):
    """Number of attacking pairs.  ``state[row] = column`` (one queen per row)."""
    n, c = len(state), 0
    for i in range(n):
        for j in range(i + 1, n):
            if state[i] == state[j] or abs(state[i] - state[j]) == j - i:
                c += 1
    return c


def queens_random(n=8, rng=None):
    rng = rng or random
    return [rng.randrange(n) for _ in range(n)]


def queens_hill_climb(state, rng=None, max_steps=100):
    """Steepest-descent hill climbing; returns (final_state, trace_of_conflicts)."""
    rng = rng or random
    state = list(state)
    trace = [queens_conflicts(state)]
    n = len(state)
    for _ in range(max_steps):
        cur = queens_conflicts(state)
        if cur == 0:
            break
        best, moves = cur, []
        for r in range(n):
            for c in range(n):
                if c == state[r]:
                    continue
                old = state[r]
                state[r] = c
                v = queens_conflicts(state)
                state[r] = old
                if v < best:
                    best, moves = v, [(r, c)]
                elif v == best and moves:
                    moves.append((r, c))
        if not moves:
            break                         # stuck on a local minimum / plateau
        r, c = rng.choice(moves)
        state[r] = c
        trace.append(queens_conflicts(state))
    return state, trace


def queens_anneal(state, rng=None, T0=3.0, cooling=0.995, max_steps=6000):
    rng = rng or random
    state = list(state)
    n, T = len(state), T0
    trace = [queens_conflicts(state)]
    for _ in range(max_steps):
        cur = queens_conflicts(state)
        if cur == 0:
            break
        r, c = rng.randrange(n), rng.randrange(n)
        old = state[r]
        state[r] = c
        d = queens_conflicts(state) - cur
        if d > 0 and rng.random() >= math.exp(-d / max(T, 1e-9)):
            state[r] = old
        T *= cooling
        trace.append(queens_conflicts(state))
    return state, trace


def queens_ga(rng=None, pop_size=100, generations=200, mutation=0.1, n=8, keep_history=True):
    """Simple genetic algorithm.  Fitness = 28 - conflicts (28 = solved)."""
    rng = rng or random
    max_pairs = n * (n - 1) // 2
    pop = [queens_random(n, rng) for _ in range(pop_size)]
    fit = lambda s: max_pairs - queens_conflicts(s)
    hist = []
    for g in range(generations):
        pop.sort(key=fit, reverse=True)
        hist.append({"gen": g, "best": list(pop[0]), "best_fit": fit(pop[0]),
                     "mean_fit": float(np.mean([fit(s) for s in pop]))})
        if fit(pop[0]) == max_pairs:
            break
        weights = [fit(s) ** 2 for s in pop]
        nxt = [list(pop[0]), list(pop[1])]                      # elitism
        while len(nxt) < pop_size:
            a, b = rng.choices(pop, weights=weights, k=2)
            cut = rng.randrange(1, n)
            child = a[:cut] + b[cut:]
            if rng.random() < mutation:
                child[rng.randrange(n)] = rng.randrange(n)
            nxt.append(child)
        pop = nxt
    return hist


# ---------------------------------------------------------------------------
# 5. constraint satisfaction
# ---------------------------------------------------------------------------
AUSTRALIA = {
    "WA": ["NT", "SA"], "NT": ["WA", "SA", "Q"], "SA": ["WA", "NT", "Q", "NSW", "V"],
    "Q": ["NT", "SA", "NSW"], "NSW": ["Q", "SA", "V"], "V": ["SA", "NSW"], "T": [],
}
AUSTRALIA_POS = {"WA": (0.5, 2.2), "NT": (1.9, 3.2), "SA": (2.2, 1.8), "Q": (3.5, 3.0),
                 "NSW": (3.6, 1.6), "V": (3.0, 0.7), "T": (3.3, -0.4)}


def color_map_backtracking(graph, colors, forward_checking=False, order=None):
    """Backtracking colouring.  Returns (assignment or None, number_of_assignments)."""
    variables = order or list(graph)
    domains = {v: list(colors) for v in variables}
    count = {"n": 0}

    def ok(v, c, asg):
        return all(asg.get(u) != c for u in graph[v])

    def rec(i, asg, doms):
        if i == len(variables):
            return asg
        v = variables[i]
        for c in doms[v]:
            if not ok(v, c, asg):
                continue
            count["n"] += 1
            asg[v] = c
            new_doms = doms
            if forward_checking:
                new_doms = {u: list(d) for u, d in doms.items()}
                dead = False
                for u in graph[v]:
                    if u not in asg and c in new_doms[u]:
                        new_doms[u].remove(c)
                        if not new_doms[u]:
                            dead = True
                if dead:
                    del asg[v]
                    continue
            res = rec(i + 1, asg, new_doms)
            if res is not None:
                return res
            del asg[v]
        return None

    return rec(0, {}, domains), count["n"]


SUDOKU_EASY = (
    "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
)
SUDOKU_HARD = (
    "000000907000420180000705026100904000050000040000507009920108000034059000507000000"
)


def sudoku_grid(s):
    return [[int(s[9 * r + c]) for c in range(9)] for r in range(9)]


def sudoku_candidates(g, r, c):
    used = set(g[r]) | {g[i][c] for i in range(9)}
    br, bc = 3 * (r // 3), 3 * (c // 3)
    used |= {g[i][j] for i in range(br, br + 3) for j in range(bc, bc + 3)}
    return [v for v in range(1, 10) if v not in used]


def sudoku_solve(puzzle, forward_checking=False, record=False, max_events=10**6):
    """Backtracking Sudoku solver.

    Plain: fill the first empty cell in reading order.
    With ``forward_checking=True`` we always pick the empty cell with the fewest
    legal values (the MRV rule) and give up early when a cell has none left.
    Returns (solution or None, assignments_tried, events).
    """
    g = sudoku_grid(puzzle) if isinstance(puzzle, str) else [row[:] for row in puzzle]
    stats = {"n": 0}
    events = []

    def rec():
        best, cands = None, None
        for r in range(9):
            for c in range(9):
                if g[r][c] == 0:
                    cs = sudoku_candidates(g, r, c)
                    if forward_checking:
                        if not cs:
                            return False
                        if cands is None or len(cs) < len(cands):
                            best, cands = (r, c), cs
                    else:
                        best, cands = (r, c), cs
                        break
            if best is not None and not forward_checking:
                break
        if best is None:
            return True
        r, c = best
        for v in cands:
            g[r][c] = v
            stats["n"] += 1
            if record and len(events) < max_events:
                events.append(("place", r, c, v))
            if rec():
                return True
            g[r][c] = 0
            if record and len(events) < max_events:
                events.append(("erase", r, c, 0))
        return False

    ok = rec()
    return (g if ok else None), stats["n"], events


# ---------------------------------------------------------------------------
# 6. propositional logic and forward chaining
# ---------------------------------------------------------------------------
def truth_table(symbols, *formulas):
    """Return a list of rows: (assignment dict, [value of each formula])."""
    rows = []
    for vals in itertools.product([False, True], repeat=len(symbols)):
        env = dict(zip(symbols, vals))
        rows.append((env, [bool(f(**env)) for f in formulas]))
    return rows


def entails(symbols, kb, query):
    """KB |= query  iff  query is true in every model where KB is true."""
    for vals in itertools.product([False, True], repeat=len(symbols)):
        env = dict(zip(symbols, vals))
        if kb(**env) and not query(**env):
            return False
    return True


def forward_chain(rules, facts, verbose=False):
    """Forward chaining over Horn rules.

    ``rules`` is a list of (name, [premises], conclusion).
    Returns (all_facts, trace) where trace lists each rule firing.
    """
    known = set(facts)
    trace = []
    changed = True
    while changed:
        changed = False
        for name, premises, concl in rules:
            if concl not in known and all(p in known for p in premises):
                known.add(concl)
                trace.append((name, list(premises), concl))
                changed = True
                if verbose:
                    print(f"{name}: IF {' AND '.join(premises)} THEN {concl}")
    return known, trace


def explain(fact, trace, base_facts):
    """Say *why* a fact is believed, by walking the rule firings backwards."""
    if fact in base_facts:
        return [f"{fact}  (given)"]
    for name, premises, concl in trace:
        if concl == fact:
            lines = [f"{fact}  because {name}: {' AND '.join(premises)}"]
            for p in premises:
                lines += ["    " + l for l in explain(p, trace, base_facts)]
            return lines
    return [f"{fact}  (unknown)"]


def combine_cf(a, b):
    """MYCIN-style combination of two positive certainty factors."""
    return a + b * (1 - a)


# ---------------------------------------------------------------------------
# 7. probability
# ---------------------------------------------------------------------------
def bayes(prior, likelihood, false_positive_rate):
    """P(H | E) from P(H), P(E|H) and P(E|not H)."""
    evidence = likelihood * prior + false_positive_rate * (1 - prior)
    return likelihood * prior / evidence


SPAM_DATA = [
    ("win free money now", 1), ("free prize click now", 1), ("urgent win cash prize", 1),
    ("free cash offer", 1), ("click free offer now", 1),
    ("meeting at noon today", 0), ("lunch today at noon", 0), ("project meeting notes", 0),
    ("see you at lunch", 0), ("notes from the project", 0),
]


class NaiveBayes:
    """A multinomial naive Bayes written out in a dozen lines."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, docs):
        self.counts = {0: Counter(), 1: Counter()}
        self.n_docs = Counter()
        for text, y in docs:
            self.n_docs[y] += 1
            self.counts[y].update(text.split())
        self.vocab = set(self.counts[0]) | set(self.counts[1])
        self.total = {y: sum(self.counts[y].values()) for y in (0, 1)}
        return self

    def prior(self, y):
        return self.n_docs[y] / sum(self.n_docs.values())

    def word_prob(self, w, y):
        return (self.counts[y][w] + self.alpha) / (self.total[y] + self.alpha * len(self.vocab))

    def log_scores(self, text):
        words = [w for w in text.split() if w in self.vocab]
        return {y: math.log(self.prior(y)) + sum(math.log(self.word_prob(w, y)) for w in words)
                for y in (0, 1)}

    def predict_proba_spam(self, text):
        s = self.log_scores(text)
        m = max(s.values())
        e = {y: math.exp(v - m) for y, v in s.items()}
        return e[1] / (e[0] + e[1])


# ---------------------------------------------------------------------------
# 8. early machine learning
# ---------------------------------------------------------------------------
class Perceptron:
    """Rosenblatt's perceptron: w.x + b > 0 -> class 1."""

    def __init__(self, lr=1.0):
        self.lr = lr
        self.w = np.zeros(2)
        self.b = 0.0
        self.history = []

    def predict(self, X):
        return (np.asarray(X) @ self.w + self.b > 0).astype(int)

    def fit(self, X, y, epochs=20, seed=0):
        X, y = np.asarray(X, float), np.asarray(y)
        rng = np.random.default_rng(seed)
        self.history = [(self.w.copy(), self.b, int((self.predict(X) != y).sum()))]
        for _ in range(epochs):
            errors = 0
            for i in rng.permutation(len(X)):
                err = y[i] - int(X[i] @ self.w + self.b > 0)
                if err:
                    self.w = self.w + self.lr * err * X[i]
                    self.b += self.lr * err
                    errors += 1
                    self.history.append((self.w.copy(), self.b, int((self.predict(X) != y).sum())))
            if errors == 0:
                break
        return self


def entropy(labels):
    n = len(labels)
    return max(0.0, -sum((c / n) * math.log2(c / n) for c in Counter(labels).values() if c))


def info_gain(rows, labels, feature):
    """Information gain of splitting ``rows`` (list of dicts) on ``feature``."""
    base = entropy(labels)
    n = len(rows)
    rem = 0.0
    for v in set(r[feature] for r in rows):
        sub = [l for r, l in zip(rows, labels) if r[feature] == v]
        rem += len(sub) / n * entropy(sub)
    return base - rem


def knn_predict(Xtr, ytr, Xte, k=3):
    Xtr, Xte = np.asarray(Xtr, float), np.asarray(Xte, float)
    out = []
    for x in Xte:
        d = np.linalg.norm(Xtr - x, axis=1)
        idx = np.argsort(d, kind="stable")[:k]
        out.append(Counter(np.asarray(ytr)[idx]).most_common(1)[0][0])
    return np.array(out)


def sudoku_anim_puzzle():
    """The easy Sudoku with a few extra digits revealed, so plain backtracking
    finishes in a couple of hundred steps (a good length for a GIF)."""
    g = sudoku_grid(SUDOKU_EASY)
    sol, _, _ = sudoku_solve(SUDOKU_EASY, True)
    empties = [(r, c) for r in range(9) for c in range(9) if g[r][c] == 0]
    for i, (r, c) in enumerate(empties):
        if i % 4 == 1:
            g[r][c] = sol[r][c]
    return g


# ---------------------------------------------------------------------------
# 9. drawing helpers
# ---------------------------------------------------------------------------
C_WALL, C_FREE, C_MUD = "#2b2f36", "#ffffff", "#d9b382"
C_START, C_GOAL, C_PATH, C_CUR = "#2ca02c", "#d62728", "#f2b705", "#ff7f0e"


def _hex(c):
    return np.array(matplotlib.colors.to_rgb(c))


def maze_image(rows, order=None, upto=0, path=None):
    """RGB picture of a maze: expanded cells shaded by expansion order."""
    wall, cost, start, goal = parse_grid(rows)
    img = np.ones(wall.shape + (3,))
    img[cost > 1] = _hex(C_MUD)
    img[wall] = _hex(C_WALL)
    if order is not None and upto > 0:
        n = max(len(order), 1)
        cm = plt.cm.Blues
        for i, (r, c) in enumerate(order[:upto]):
            img[r, c] = cm(0.25 + 0.6 * i / n)[:3]
        r, c = order[upto - 1]
        img[r, c] = _hex(C_CUR)
    if path is not None:
        for r, c in path:
            img[r, c] = _hex(C_PATH)
    img[start] = _hex(C_START)
    img[goal] = _hex(C_GOAL)
    return img


def draw_maze(ax, rows, order=None, upto=None, path=None, title=""):
    upto = len(order) if (order is not None and upto is None) else (upto or 0)
    ax.imshow(maze_image(rows, order, upto, path), interpolation="nearest")
    h, w = len(rows), len(rows[0])
    ax.set_xticks(np.arange(-.5, w, 1), minor=True)
    ax.set_yticks(np.arange(-.5, h, 1), minor=True)
    ax.grid(which="minor", color="#d0d0d0", linewidth=0.5)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title)


def draw_search_summary(rows, methods, results, names=None):
    """One panel per method: explored cells + final path."""
    n = len(methods)
    fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.4))
    axs = np.atleast_1d(axs)
    cost = parse_grid(rows)[1]
    for ax, m in zip(axs, methods):
        r = results[m]
        pc = sum(cost[p] for p in r["path"][1:])
        draw_maze(ax, rows, r["order"], len(r["order"]), r["path"],
                  f"{(names or {}).get(m, m)}\nexpanded {len(r['order'])}, path cost {pc}")
    fig.tight_layout()
    return fig


# --- 8-puzzle ---------------------------------------------------------------
def draw_puzzle(ax, state, title="", size=1.0):
    ax.set_xlim(0, 3)
    ax.set_ylim(3, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for i, v in enumerate(state):
        r, c = divmod(i, 3)
        face = "#f4f4f4" if v == 0 else "#a9cce3"
        ax.add_patch(plt.Rectangle((c + .04, r + .04), .92, .92, fc=face, ec="#34495e", lw=1.2))
        if v:
            ax.text(c + .5, r + .52, str(v), ha="center", va="center", fontsize=15, weight="bold")
    ax.set_title(title, fontsize=9)


def draw_puzzle_path(states, per_row=6, max_states=12):
    states = list(states)
    if len(states) > max_states:
        idx = np.linspace(0, len(states) - 1, max_states).round().astype(int)
        states = [states[i] for i in idx]
    n = len(states)
    rows = math.ceil(n / per_row)
    fig, axs = plt.subplots(rows, per_row, figsize=(1.6 * per_row, 1.7 * rows))
    axs = np.atleast_2d(axs)
    for k, ax in enumerate(axs.ravel()):
        if k < n:
            draw_puzzle(ax, states[k], f"step {k}")
        else:
            ax.axis("off")
    fig.tight_layout()
    return fig


# --- tic-tac-toe ----------------------------------------------------------------
def draw_board(ax, b, title="", cx=None, cy=None, size=1.0, label=None, label_color="black",
               fontsize=11, lw=1.2):
    """Draw a 3x3 board either as a whole axes or at (cx, cy) in data units."""
    if cx is None:
        ax.set_xlim(-.1, 3.1)
        ax.set_ylim(3.1, -.1)
        ax.set_aspect("equal")
        ax.axis("off")
        x0, y0, s = 0, 0, 1.0
        ax.set_title(title, fontsize=9)
    else:
        s = size / 3.0
        x0, y0 = cx - size / 2, cy - size / 2
    for k in (1, 2):
        ax.plot([x0 + k * s, x0 + k * s], [y0, y0 + 3 * s], color="#34495e", lw=lw)
        ax.plot([x0, x0 + 3 * s], [y0 + k * s, y0 + k * s], color="#34495e", lw=lw)
    for i, v in enumerate(b):
        if v != " ":
            r, c = divmod(i, 3)
            yy = y0 + (r + .55) * s if cx is None else y0 + (2 - r + .42) * s   # y grows upward in tree plots
            ax.text(x0 + (c + .5) * s, yy, v, ha="center", va="center",
                    fontsize=26 if cx is None else fontsize,
                    color="#c0392b" if v == "X" else "#1f77b4", weight="bold")
    if label is not None:
        ax.text(cx if cx is not None else 1.5, (y0 + 3 * s + 0.18 * size) if cx is not None else 3.0,
                label, ha="center", va="top", fontsize=9, weight="bold", color=label_color)


def draw_boards(boards, titles=None, per_row=6, size=1.5):
    n = len(boards)
    rows = math.ceil(n / per_row)
    fig, axs = plt.subplots(rows, per_row, figsize=(size * per_row, size * rows + .3))
    axs = np.atleast_2d(axs)
    for k, ax in enumerate(axs.ravel()):
        if k < n:
            draw_board(ax, boards[k], titles[k] if titles else "")
        else:
            ax.axis("off")
    fig.tight_layout()
    return fig


def ttt_tree(board, player, alpha_beta=False):
    """Build a full game tree (a nested dict) for a small position."""
    def rec(b, p):
        v = ttt_terminal_value(b)
        node = {"board": b, "player": p, "kids": [], "value": v}
        if v is None:
            vals = []
            for i in ttt_moves(b):
                k = rec(ttt_play(b, i, p), ttt_other(p))
                node["kids"].append(k)
                vals.append(k["value"])
            node["value"] = max(vals) if p == "X" else min(vals)
        return node
    return rec(board, player)


def draw_ttt_tree(root, figsize=(11, 5.5)):
    """Draw a small tic-tac-toe game tree with the minimax value under each board."""
    pos = {}
    nxt = {"x": 0}

    def layout(node, depth):
        if not node["kids"]:
            x = nxt["x"]
            nxt["x"] += 1
        else:
            xs = [layout(k, depth + 1) for k in node["kids"]]
            x = float(np.mean(xs))
        pos[id(node)] = (x, -depth * 1.55)
        return x
    layout(root, 0)
    fig, ax = plt.subplots(figsize=figsize)

    def edges(node):
        x, y = pos[id(node)]
        for k in node["kids"]:
            kx, ky = pos[id(k)]
            ax.plot([x, kx], [y - .5, ky + .5], color="#95a5a6", lw=.9, zorder=1)
            edges(k)
    edges(root)

    def boards(node):
        x, y = pos[id(node)]
        col = {1: "#c0392b", -1: "#1f77b4", 0: "#555555"}[node["value"]]
        who = "X moves" if node["player"] == "X" else "O moves"
        ax.add_patch(plt.Rectangle((x - .5, y - .5), 1.0, 1.0, fc="white", ec="none", zorder=2))
        draw_board(ax, node["board"], cx=x, cy=y, size=.95, lw=.8, fontsize=13)
        terminal = not node["kids"]
        lab = f"{node['value']:+d}" if node["value"] else "0"
        ax.text(x, y - .6, lab + ("  (end)" if terminal else ""), ha="center", va="top",
                fontsize=8, weight="bold", color=col)
        for k in node["kids"]:
            boards(k)
    boards(root)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - .8, max(xs) + .8)
    ax.set_ylim(min(ys) - 1.1, max(ys) + .8)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


# --- abstract MAX/MIN tree ------------------------------------------------------
def tree_layout(tree):
    pos, nxt = {}, {"x": 0}

    def rec(path, depth):
        node = tree_node(tree, path)
        if not isinstance(node, list):
            x = nxt["x"]
            nxt["x"] += 1
        else:
            x = float(np.mean([rec(path + (k,), depth + 1) for k in range(len(node))]))
        pos[path] = (x, -float(depth))
        return x
    rec((), 0)
    return pos


def draw_game_tree(ax, tree, snap=None, best_child=None, show_all=False, title=""):
    """Draw the MAX/MIN tree.  ``snap`` is one snapshot from ``tree_trace``."""
    pos = tree_layout(tree)
    snap = snap or {"values": {}, "visited": set(), "pruned": set(), "current": None, "ab": None}
    vis, vals, pr, cur = snap["visited"], snap["values"], snap["pruned"], snap["current"]

    def under_pruned(p):
        return any(p[:i] in pr for i in range(1, len(p) + 1))

    for p, (x, y) in pos.items():
        if len(p) == 0:
            continue
        px, py = pos[p[:-1]]
        pruned = under_pruned(p)
        on_best = best_child is not None and p[0] == best_child and len(p) == 1
        ax.plot([px, x], [py, y], color="#e74c3c" if pruned else ("#f2b705" if on_best else
                "#34495e" if (p in vis or show_all) else "#cfd8dc"),
                lw=2.6 if on_best else 1.2, ls="--" if pruned else "-", zorder=1,
                alpha=.8 if pruned else 1)
    for p, (x, y) in pos.items():
        leaf = tree_is_leaf(tree, p)
        depth = len(p)
        marker = "s" if leaf else ("^" if depth % 2 == 0 else "v")
        seen = p in vis or show_all
        pruned = under_pruned(p)
        if pruned:
            fc, ec = "#eceff1", "#e74c3c"
        elif p == cur:
            fc, ec = "#ffcc80", "#e67e22"
        elif p in vals:
            fc, ec = "#aed6f1", "#1f618d"
        elif seen:
            fc, ec = "#fdfefe", "#1f618d"
        else:
            fc, ec = "#eceff1", "#b0bec5"
        ax.scatter([x], [y], s=330 if not leaf else 110, marker=marker, fc=fc, ec=ec, lw=1.6, zorder=3)
        if pruned:
            ax.text(x, y, "✕", ha="center", va="center", color="#e74c3c", fontsize=9, zorder=4)
        elif p in vals:
            ax.text(x, y - (0.05 if marker == "^" else (-0.05 if marker == "v" else 0)),
                    str(vals[p]), ha="center", va="center", fontsize=7.5 if leaf else 8.5,
                    weight="bold", zorder=4)
        elif seen and not leaf:
            ax.text(x, y, "?", ha="center", va="center", fontsize=9, color="#7f8c8d", zorder=4)
        if p == () and best_child is not None:
            ax.annotate("best move", (x, y), (x + 3.2, y + .05), fontsize=9, weight="bold",
                        color="#b9770e", arrowprops=dict(arrowstyle="->", color="#b9770e"))
    xs = [p[0] for p in pos.values()]
    ax.set_xlim(min(xs) - .8, max(xs) + 1.2)
    ax.set_ylim(-3.6, .55)
    ax.axis("off")
    for d, lab in enumerate(["MAX", "MIN", "MAX", "leaves"]):
        ax.text(min(xs) - .75, -d, lab, ha="left", va="center", fontsize=8, color="#7f8c8d")
    ax.set_title(title, fontsize=10)


# --- 8 queens, Sudoku, map ------------------------------------------------------
def draw_queens(ax, state, title=""):
    n = len(state)
    board = np.add.outer(np.arange(n), np.arange(n)) % 2
    ax.imshow(board, cmap=ListedColormap(["#f0d9b5", "#b58863"]), interpolation="nearest")
    attacked = set()
    for i in range(n):
        for j in range(i + 1, n):
            if state[i] == state[j] or abs(state[i] - state[j]) == j - i:
                attacked.update([i, j])
    for r, c in enumerate(state):
        ax.text(c, r, "♛", ha="center", va="center", fontsize=19,
                color="#c0392b" if r in attacked else "#145a32")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def draw_sudoku(ax, grid, given=None, highlight=None, hl_color="#f5b7b1", title=""):
    ax.set_xlim(0, 9)
    ax.set_ylim(9, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    if highlight:
        r, c = highlight
        ax.add_patch(plt.Rectangle((c, r), 1, 1, fc=hl_color, ec="none"))
    for i in range(10):
        lw = 2.2 if i % 3 == 0 else .6
        ax.plot([0, 9], [i, i], color="black", lw=lw)
        ax.plot([i, i], [0, 9], color="black", lw=lw)
    for r in range(9):
        for c in range(9):
            v = grid[r][c]
            if v:
                is_given = given is not None and given[r][c] != 0
                ax.text(c + .5, r + .55, str(v), ha="center", va="center", fontsize=12,
                        weight="bold" if is_given else "normal",
                        color="black" if is_given else "#1f618d")
    ax.set_title(title, fontsize=10)


MAP_PALETTE = {"red": "#e57373", "green": "#81c784", "blue": "#64b5f6", None: "#eceff1"}


def draw_map(ax, graph, assignment=None, title=""):
    assignment = assignment or {}
    for a in graph:
        for b in graph[a]:
            if a < b:
                (x1, y1), (x2, y2) = AUSTRALIA_POS[a], AUSTRALIA_POS[b]
                ax.plot([x1, x2], [y1, y2], color="#7f8c8d", lw=1.5, zorder=1)
    for v, (x, y) in AUSTRALIA_POS.items():
        ax.scatter([x], [y], s=1400, fc=MAP_PALETTE[assignment.get(v)], ec="#34495e", lw=1.5, zorder=2)
        ax.text(x, y, v, ha="center", va="center", weight="bold", zorder=3)
    ax.set_xlim(-.2, 4.4)
    ax.set_ylim(-1, 3.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)


# --- timeline ---------------------------------------------------------------------
def draw_timeline():
    events = [
        (1943, "McCulloch & Pitts:\nartificial neuron", 1.0),
        (1950, "Turing: 'Can machines\nthink?' (Turing test)", -1.15),
        (1956, "Dartmouth workshop:\nthe name 'AI'", 1.9),
        (1958, "Rosenblatt's\nperceptron", -2.3),
        (1966, "ELIZA\nchatbot", 1.0),
        (1969, "'Perceptrons'\nbook", -1.15),
        (1972, "MYCIN\n(expert system)", 1.9),
        (1980, "XCON: expert systems\nenter business", 1.0),
        (1986, "Backpropagation\npopularised", -1.15),
        (1997, "Deep Blue beats\nKasparov at chess", 1.0),
        (2012, "Deep learning\nrises (AlexNet)", -1.15),
    ]
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.axhline(0, color="#34495e", lw=3, zorder=1)
    for a, b, lab in [(1974, 1980, "1st AI winter"), (1987, 1993, "2nd AI winter")]:
        ax.axvspan(a, b, ymin=.1, ymax=.9, color="#aed6f1", alpha=.55, zorder=0)
        ax.text((a + b) / 2, -2.85, lab, ha="center", va="center", fontsize=9, color="#1f618d",
                weight="bold")
    ax.axvspan(2012, 2018, ymin=.1, ymax=.9, color="#f5cba7", alpha=.7, zorder=0)
    for yr, text, h in events:
        col = "#c0392b" if yr == 2012 else "#1f618d"
        ax.plot([yr, yr], [0, h * .85], color=col, lw=1.2, zorder=2)
        ax.scatter([yr], [0], s=60, color=col, zorder=3)
        ax.text(yr, h, f"{yr}\n{text}", ha="center", va="bottom" if h > 0 else "top",
                fontsize=8.5, color="black")
    ax.text(2015, -2.85, "this course\nstops here  →", ha="center", va="center", fontsize=9,
            weight="bold", color="#a04000")
    ax.set_xlim(1938, 2019)
    ax.set_ylim(-3.2, 3.2)
    ax.axis("off")
    ax.set_title("A short history of AI, from the first ideas to the rise of deep learning",
                 fontsize=12, weight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# animations (each returns a FuncAnimation; save with ``save_gif``)
# ---------------------------------------------------------------------------
def _hold(frames, n=6):
    return list(frames) + [frames[-1]] * n


def anim_maze_race(rows, method_a, method_b, name_a, name_b, n_frames=45):
    """Two strategies explore the same maze side by side."""
    ra, rb = solve_grid(rows, method_a), solve_grid(rows, method_b)
    total = max(len(ra["order"]), len(rb["order"]))
    steps = np.unique(np.linspace(0, total, n_frames).round().astype(int))
    frames = _hold(list(steps), 8)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.5))
    cost = parse_grid(rows)[1]

    def draw(k):
        for ax, r, nm in zip(axs, (ra, rb), (name_a, name_b)):
            ax.clear()
            up = min(k, len(r["order"]))
            done = k >= len(r["order"])
            pc = sum(cost[p] for p in r["path"][1:])
            sub = f"explored {up}" + (f"  -  DONE, path cost {pc}" if done else "")
            draw_maze(ax, rows, r["order"], up, r["path"] if done else None, f"{nm}\n{sub}")
        fig.tight_layout()
    anim = matplotlib.animation.FuncAnimation(fig, draw, frames=frames, interval=120)
    return anim


def anim_game_tree(tree, prune, n_hold=8):
    """Scores bubble up the tree; with ``prune`` the cut branches turn grey."""
    tr = tree_trace(tree, prune)
    snaps = tr["snaps"]
    bc, _ = tree_best_child(tree)
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    frames = list(range(len(snaps))) + [len(snaps) - 1] * n_hold

    def draw(i):
        ax.clear()
        final = i >= len(snaps) - 1 and i != frames[0] and frames.index(i) < len(snaps) - 1 + 0
        last = (i == len(snaps) - 1)
        s = snaps[i]
        name = "Alpha-beta pruning" if prune else "Minimax"
        extra = ""
        if prune and s["ab"] is not None:
            a, b = s["ab"]
            extra = f"   alpha={'-inf' if a == -math.inf else a}, beta={'+inf' if b == math.inf else b}"
        draw_game_tree(ax, tree, s, best_child=bc if last else None,
                       title=f"{name}: {s['note']}{extra}" if not last else
                       f"{name}: root value = {tr['value']}, best move = branch {bc + 1}"
                       + (f"  ({tr['leaves_visited']} of 27 leaves looked at)" if prune else
                          "  (all 27 leaves looked at)"))
    anim = matplotlib.animation.FuncAnimation(fig, draw, frames=frames, interval=300)
    return anim


def anim_hill_vs_anneal(x0=2.0, seed=0, n_frames=55):
    xs_h = hill_climb_1d(x0)
    xs_s, Ts = anneal_1d(x0, seed=seed)
    grid = np.linspace(0, 10, 400)
    fig, axs = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True)
    idx_s = np.unique(np.linspace(0, len(xs_s) - 1, n_frames).round().astype(int))
    frames = _hold(list(range(len(idx_s))), 8)
    idx_h = np.round(np.linspace(0, len(xs_h) - 1, max(len(idx_s) // 2, 2))).astype(int)

    def draw(k):
        for ax, xs, nm, kk in ((axs[0], xs_h, "Hill climbing", idx_h[min(k, len(idx_h) - 1)]),
                               (axs[1], xs_s, "Simulated annealing", idx_s[min(k, len(idx_s) - 1)])):
            ax.clear()
            ax.plot(grid, landscape(grid), color="#34495e")
            trail = xs[:kk + 1]
            ax.plot(trail, landscape(trail), ".", color="#aed6f1", ms=3)
            ax.scatter([xs[kk]], [landscape(xs[kk])], s=90, color="#e74c3c", zorder=5)
            ax.set_ylim(-1.2, 4.2)
            msg = f"{nm}: x = {xs[kk]:.2f}, height = {float(landscape(xs[kk])):.2f}"
            if nm.startswith("Hill") and kk == len(xs_h) - 1:
                msg += "   <- stuck on a small hill"
            if nm.startswith("Sim"):
                msg += f"   (temperature {Ts[kk]:.2f})"
            ax.set_title(msg, fontsize=9.5)
        fig.tight_layout()
    anim = matplotlib.animation.FuncAnimation(fig, draw, frames=frames, interval=120)
    return anim


def anim_queens_ga(hist, n_hold=8, max_frames=60):
    idx = np.unique(np.linspace(0, len(hist) - 1, min(len(hist), max_frames)).round().astype(int))
    frames = _hold(list(idx), n_hold)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1, 1.25]})
    gens = [h["gen"] for h in hist]
    best = [h["best_fit"] for h in hist]
    mean = [h["mean_fit"] for h in hist]

    def draw(k):
        for ax in axs:
            ax.clear()
        h = hist[k]
        solved = h["best_fit"] == 28
        draw_queens(axs[0], h["best"], f"generation {h['gen']}: best board\n"
                    f"{28 - h['best_fit']} attacking pairs" + ("  - SOLVED" if solved else ""))
        axs[1].plot(gens[:k + 1], best[:k + 1], color="#27ae60", label="best")
        axs[1].plot(gens[:k + 1], mean[:k + 1], color="#7f8c8d", label="average")
        axs[1].set_xlim(0, max(gens[-1], 5))
        axs[1].set_ylim(10, 28.8)
        axs[1].axhline(28, color="#c0392b", ls=":", lw=1)
        axs[1].set_xlabel("generation")
        axs[1].set_ylabel("fitness (28 = solved)")
        axs[1].legend(loc="lower right", fontsize=8)
        fig.tight_layout()
    return matplotlib.animation.FuncAnimation(fig, draw, frames=frames, interval=140)


def anim_sudoku(n_hold=10, stride=4):
    puzzle = sudoku_anim_puzzle()
    sol, n, events = sudoku_solve(puzzle, False, True)
    g = [row[:] for row in puzzle]
    states = [([row[:] for row in g], None, None)]
    for kind, r, c, v in events:
        g[r][c] = v
        states.append(([row[:] for row in g], (r, c), kind))
    idx = list(range(0, len(states), stride))
    if idx[-1] != len(states) - 1:
        idx.append(len(states) - 1)
    frames = _hold(idx, n_hold)
    fig, ax = plt.subplots(figsize=(4.2, 4.4))

    def draw(k):
        ax.clear()
        grid, cell, kind = states[k]
        col = "#a9dfbf" if kind == "place" else "#f5b7b1"
        if k == len(states) - 1:
            title = f"Solved!  ({n} digits tried)"
        else:
            tries = sum(1 for e in events[:k] if e[0] == "place")
            title = f"Backtracking: {tries} tries" + ("   (erasing - dead end)" if kind == "erase" else "")
        draw_sudoku(ax, grid, puzzle, cell, col, title)
        fig.tight_layout()
    return matplotlib.animation.FuncAnimation(fig, draw, frames=frames, interval=110), n, len(events)


def perceptron_datasets(seed=0):
    rng = np.random.default_rng(seed)
    Xa = np.vstack([rng.normal([-1.2, -1.0], .5, (12, 2)), rng.normal([1.3, 1.1], .5, (12, 2))])
    ya = np.array([0] * 12 + [1] * 12)
    centers = np.array([[-1, -1], [1, 1], [-1, 1], [1, -1]], float)
    labels = np.array([0, 0, 1, 1])
    Xb = np.vstack([rng.normal(c, .22, (6, 2)) for c in centers])
    yb = np.repeat(labels, 6)
    return (Xa, ya), (Xb, yb)


def draw_decision_line(ax, w, b, lim=2.2, **kw):
    xs = np.array([-lim, lim])
    if abs(w[1]) > 1e-9:
        ax.plot(xs, -(w[0] * xs + b) / w[1], **kw)
    elif abs(w[0]) > 1e-9:
        ax.plot([-b / w[0]] * 2, [-lim, lim], **kw)


def anim_perceptron(n_frames=40):
    (Xa, ya), (Xb, yb) = perceptron_datasets()
    pa = Perceptron().fit(Xa, ya, epochs=30)
    pb = Perceptron().fit(Xb, yb, epochs=8)
    ha, hb = pa.history, pb.history
    n = min(max(len(ha), len(hb)), n_frames)
    idx_b = np.unique(np.linspace(0, len(hb) - 1, n).round().astype(int))
    frames = _hold(list(range(max(len(ha), len(idx_b)))), 8)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.6))

    def draw(k):
        for ax, X, y, hist, nm in ((axs[0], Xa, ya, ha, "Separable data"),
                                   (axs[1], Xb, yb, [hb[i] for i in idx_b], "XOR data")):
            ax.clear()
            kk = min(k, len(hist) - 1)
            w, b, err = hist[kk]
            ax.scatter(X[y == 0, 0], X[y == 0, 1], c="#e74c3c", s=22)
            ax.scatter(X[y == 1, 0], X[y == 1, 1], c="#2980b9", s=22, marker="s")
            draw_decision_line(ax, w, b, color="black", lw=2)
            ax.set_xlim(-2.2, 2.2)
            ax.set_ylim(-2.2, 2.2)
            ax.set_xticks([])
            ax.set_yticks([])
            verdict = "  - learned it!" if err == 0 else ""
            ax.set_title(f"{nm}\nmistakes: {err}{verdict}", fontsize=10)
        fig.tight_layout()
    return matplotlib.animation.FuncAnimation(fig, draw, frames=frames, interval=150)


# make sure the animation submodule is available as ``matplotlib.animation``
import matplotlib.animation  # noqa: E402,F401
