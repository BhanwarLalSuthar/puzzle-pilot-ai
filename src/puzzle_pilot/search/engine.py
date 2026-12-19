"""Search a single oriented layout with private state, counters and optional traces."""

from dataclasses import dataclass
from math import inf, log
from time import perf_counter

import numpy as np

from puzzle_pilot.data.encoding import FeatureChannel, encode_state
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.solvers import BacktrackingSolver

from .policy import Policy
from .types import Event, Path, Ranking, SearchConfig, SearchResult, Stats, Status, Strategy


@dataclass(slots=True)
class _Node:
    board: PuzzleBoard
    path: Path
    key: int
    score: float = 0.0

    def child(self, action: int, score: float = 0.0) -> _Node:
        board = self.board.copy()
        board.place_queen(*divmod(action, board.size))
        return _Node(board, self.path + (action,), self.key | (1 << action), score)


@dataclass(slots=True)
class NodeTiming:
    """Optional single-state MRV profiling. Keys are paths from the search root."""

    encoding_ms: float = 0.0
    inference_ms: float = 0.0
    selection_ms: float = 0.0


class _Stop(Exception):
    """Unwind immediately without marking any pending DFS node as exhausted."""


class _Search:
    def __init__(self, board: PuzzleBoard, config: SearchConfig, policy: Policy | None):
        self.start = perf_counter()
        self.config = config
        self.policy = policy
        self.stats = Stats()
        self.events: list[Event] = []
        self.timings: dict[Path, NodeTiming] | None = None
        self.current: Path = ()
        self.regions = board.regions
        self.solver = BacktrackingSolver()
        # The entire namespace belongs to this call. No layout or model can alias it.
        key = sum(1 << a for a in np.flatnonzero(board.queens).tolist())
        self.root = _Node(board.copy(), (), key)
        self.seen = {key}
        self.evaluated: set[int] = set()
        self.exhausted: set[int] = set()
        self.cache: dict[int, Ranking] = {}

    def event(self, kind: str, path: Path, reason: str = "", ranking: Ranking = ()) -> None:
        if self.config.trace:
            self.events.append(Event(kind, path, reason, ranking))

    def check_time(self) -> None:
        seconds = self.config.limits.seconds
        if seconds is not None and perf_counter() - self.start >= seconds:
            raise _Stop("seconds")

    def charge(self, name: str, count: int = 1) -> None:
        self.check_time()
        value = getattr(self.stats, name) + count
        limit = getattr(self.config.limits, name)
        if limit is not None and value > limit:
            raise _Stop(name)
        setattr(self.stats, name, value)

    def expand(self, node: _Node) -> None:
        self.current = node.path
        self.charge("expanded")
        self.event("expand", node.path)

    def generate(self, node: _Node, action: int) -> int:
        self.current = node.path
        self.charge("generated")
        key = node.key | (1 << action)
        self.seen.add(key)
        self.stats.max_depth = max(self.stats.max_depth, len(node.path) + 1)
        return key

    def rankings(self, nodes: list[_Node]) -> dict[int, Ranking]:
        """Encode once per miss. Skip empty masks and charge live rows as one batch."""
        assert self.policy is not None
        result: dict[int, Ranking] = {}
        pending = []
        features = []
        for node in nodes:
            self.current = node.path
            self.check_time()
            if self.config.cache:
                self.stats.cache_lookups += 1
                if node.key in self.cache:
                    self.stats.cache_hits += 1
                    result[node.key] = self.cache[node.key]
                    continue
                self.stats.cache_misses += 1
            if self.timings is not None:
                started = perf_counter()
            obs = encode_state(node.board)
            if self.timings is not None:
                self.timings[node.path].encoding_ms = (perf_counter() - started) * 1000
            if obs[FeatureChannel.LEGAL_PLACEMENTS].any():
                pending.append(node.key)
                features.append(obs)
            else:
                result[node.key] = ()
        if features:
            self.charge("evaluations", len(features))
            self.stats.forward_calls += 1
            self.evaluated.update(pending)
            if self.timings is not None:
                started = perf_counter()
            result.update(zip(pending, self.policy.rank_batch(features), strict=True))
            if self.timings is not None:
                self.timings[nodes[0].path].inference_ms = (perf_counter() - started) * 1000
            self.check_time()
        if self.config.cache:
            self.cache.update(result)
        for node in nodes:
            self.event("rank", node.path, ranking=result[node.key])
        return result

    def candidates(self, node: _Node) -> list[int]:
        strategy = self.config.strategy
        row = None
        size = node.board.size
        if strategy in (Strategy.CLASSICAL, Strategy.HYBRID):
            if self.timings is not None:
                self.timings[node.path] = NodeTiming()
                started = perf_counter()
            chosen = self.solver.choose_row(node.board, self.regions)
            if self.timings is not None:
                self.timings[node.path].selection_ms = (perf_counter() - started) * 1000
            if chosen is None:
                return []
            row, columns = chosen
            if strategy == Strategy.CLASSICAL:
                return [row * size + col for col in columns]

        ranked = self.rankings([node])[node.key]
        if self.timings is not None:
            started = perf_counter()
        actions = [c.action for c in ranked if row is None or c.action // size == row]
        if self.timings is not None:
            self.timings[node.path].selection_ms += (perf_counter() - started) * 1000
        k = 1 if strategy == Strategy.GREEDY else self.config.k
        if k is not None and len(actions) > k:
            self.stats.pruned += len(actions) - k
            if self.config.trace:
                for a in actions[k:]:
                    self.event("reject", node.path + (a,), "rank cutoff")
            return actions[:k]
        return actions

    def dfs(self, node: _Node) -> Path | None:
        self.check_time()
        if node.board.is_solved():
            return node.path
        self.expand(node)
        actions = self.candidates(node)
        if not actions:
            self.stats.pruned += 1
            self.event("reject", node.path, "dead end or forward check")
        for action in actions:
            key = self.generate(node, action)
            if key in self.exhausted:
                self.stats.duplicates += 1
                self.event("duplicate", node.path + (action,))
                continue
            child = node.child(action)
            self.event("place", child.path)
            self.stats.max_frontier = max(self.stats.max_frontier, len(child.path) + 1)
            solution = self.dfs(child)
            if solution is not None:
                return solution
            if self.config.strategy == Strategy.GREEDY:
                return None
            self.current = child.path
            self.charge("backtracks")
            self.event("backtrack", child.path)
        # Only fully explored states enter this call's table, under this candidate rule.
        capacity = self.config.limits.table_capacity
        if capacity is None or len(self.exhausted) < capacity:
            self.exhausted.add(node.key)
        return None

    def beam(self) -> Path | None:
        frontier = [self.root]
        while frontier:
            self.check_time()
            if frontier[0].board.is_solved():
                return frontier[0].path
            for node in frontier:
                self.expand(node)
            rankings = self.rankings(frontier)
            # Compare lightweight proposals first. Only survivors need a board copy.
            parents = {node.path: node for node in frontier}
            best: dict[int, tuple[float, Path]] = {}
            for node in frontier:
                if not rankings[node.key]:
                    self.stats.pruned += 1
                    self.event("reject", node.path, "dead end")
                for candidate in rankings[node.key]:
                    action = candidate.action
                    key = self.generate(node, action)
                    p = candidate.probability
                    score = node.score + (log(p) if p > 0 else -inf)
                    proposal = (-score, node.path + (action,))
                    old = best.get(key)
                    if old is not None:
                        self.stats.duplicates += 1
                        if old <= proposal:
                            self.event("duplicate", proposal[1])
                            continue
                        self.event("duplicate", old[1])
                    best[key] = proposal
            ordered = sorted(best.values())
            frontier = [
                parents[path[:-1]].child(path[-1], -cost)
                for cost, path in ordered[: self.config.width]
            ]
            self.stats.max_frontier = max(self.stats.max_frontier, len(frontier))
            self.stats.pruned += len(ordered) - len(frontier)
            if self.config.trace:
                for _, path in ordered[len(frontier) :]:
                    self.event("reject", path, "width cutoff")
                for child in frontier:
                    self.event("place", child.path)
        return None

    def run(self) -> SearchResult:
        budget = None
        actions = ()
        try:
            path = self.beam() if self.config.strategy == Strategy.BEAM else self.dfs(self.root)
            if path is not None:
                replay = self.root.board.copy()
                for action in path:
                    replay.place_queen(*divmod(action, replay.size))
                if not replay.is_solved():
                    raise RuntimeError("Search solution failed engine replay")
            self.check_time()
            if path is not None:
                status = Status.SOLVED
                actions = path
                self.event("solved", actions)
            elif self.config.restricted:
                status = Status.RESTRICTED_SEARCH_EXHAUSTED
            else:
                status = Status.PROVEN_UNSOLVABLE
        except _Stop as exc:
            budget = str(exc)
            status = Status.BUDGET_EXHAUSTED
            self.event("budget", self.current, budget)
        self.stats.unique_states = len(self.seen)
        self.stats.unique_evaluations = len(self.evaluated)
        self.stats.elapsed_seconds = perf_counter() - self.start
        return SearchResult(
            self.config,
            self.policy.name if self.policy else None,
            self.root.board.size,
            status,
            actions,
            self.stats,
            budget,
            tuple(self.events),
        )


def search(
    board: PuzzleBoard,
    config: SearchConfig,
    policy: Policy | None = None,
    *,
    timings: dict[Path, NodeTiming] | None = None,
) -> SearchResult:
    """Extend an independent board copy. Supply one resident policy for neural strategies."""
    if (policy is None) != (config.strategy == Strategy.CLASSICAL):
        raise ValueError("Supply a policy exactly for neural strategies")
    if timings is not None and config.strategy != Strategy.HYBRID:
        raise ValueError("Per-node profiling requires single-state hybrid MRV")
    engine = _Search(board, config, policy)
    engine.timings = timings
    return engine.run()
