"""Gymnasium's episode interface around the deterministic PuzzleBoard engine."""

from pathlib import Path
from typing import TypedDict

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from puzzle_pilot.data.encoding import FeatureChannel, encode_state
from puzzle_pilot.environment import GameStatus, PuzzleBoard, decode_action, render_board
from puzzle_pilot.environment.rules import is_integer

from .puzzle_source import DEVELOPMENT_DATASET, SIZES, PuzzleSource
from .rewards import EndReason, RewardConfig

DEFAULT_REWARDS = RewardConfig()

type Observation = NDArray[np.float32]


class StepInfo(TypedDict):
    """Observable board diagnostics and the environment's episode bookkeeping."""

    board_size: int
    queen_count: int
    episode_step: int
    legal_action_count: int
    action_mask: NDArray[np.bool_]
    board_status: str
    end_reason: str | None
    last_action_legal: bool | None
    solved: bool


class PuzzlePilotEnv(gym.Env[Observation, int]):
    """Fixed-size placement-only episodes with sparse observable rewards.

    Reset with an optional eligible `options={"puzzle_index": index}`. Malformed
    actions raise ValueError. Step before reset or after an episode ends raises
    RuntimeError. The mask describes the board even after failure or truncation.
    A dedicated puzzle seed keeps layout draws independent of Gymnasium reset seeds.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(
        self,
        board_size: int,
        *,
        source: str | PuzzleSource = "train",
        dataset_root: Path = DEVELOPMENT_DATASET,
        max_episode_steps: int | None = None,
        rewards: RewardConfig = DEFAULT_REWARDS,
        render_mode: str | None = None,
        puzzle_seed: int | None = None,
    ) -> None:
        if not is_integer(board_size) or board_size not in SIZES:
            raise ValueError("Board size must be an integer from 4 through 8")
        if max_episode_steps is not None and (
            not is_integer(max_episode_steps) or max_episode_steps < 1
        ):
            raise ValueError("The optional step limit must be a positive integer")
        if render_mode not in (None, "ansi"):
            raise ValueError("PuzzlePilot supports only ANSI text rendering")
        if not isinstance(rewards, RewardConfig):
            raise TypeError("Rewards must be a RewardConfig")
        self._board_size = int(board_size)
        self._source = (
            source
            if isinstance(source, PuzzleSource)
            else PuzzleSource.from_dataset(self.board_size, source, root=dataset_root)
        )
        if self._source.size != self.board_size:
            raise ValueError("Puzzle source and environment must have the same board size")
        self._step_limit = max_episode_steps
        self._rewards = rewards
        self._puzzle_rng = None if puzzle_seed is None else np.random.default_rng(puzzle_seed)
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(self.board_size**2)
        self.observation_space = spaces.Box(
            0.0, 1.0, (len(FeatureChannel), self.board_size, self.board_size), dtype=np.float32
        )
        self._board: PuzzleBoard | None = None
        self._episode_step = 0
        self._end_reason: EndReason | None = None

    @property
    def board_size(self) -> int:
        """Return the fixed board size for this environment instance."""
        return self._board_size

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[Observation, StepInfo]:
        """Select an empty puzzle. An explicit index does not consume a random draw."""
        if options is not None and (
            not isinstance(options, dict) or options.keys() - {"puzzle_index"}
        ):
            raise ValueError("Reset accepts only the puzzle_index option")
        explicit = options and "puzzle_index" in options
        board = self._source.empty_board(options["puzzle_index"]) if explicit else None
        super().reset(seed=seed)
        if board is None:
            indices = self._source.puzzle_indices
            rng = self.np_random if self._puzzle_rng is None else self._puzzle_rng
            board = self._source.empty_board(indices[int(rng.integers(len(indices)))])
        self._board = board
        self._episode_step = 0
        self._end_reason = None
        return self._snapshot(board, board.status, last_action_legal=None)

    def step(self, action: int) -> tuple[Observation, float, bool, bool, StepInfo]:
        """Apply one placement attempt and prioritize natural terminal outcomes."""
        board = self._require_board()
        if self._end_reason is not None:
            raise RuntimeError("Reset is required after an episode ends")
        row, col = decode_action(action, self.board_size)
        # The engine validates before mutation, including duplicate placements.
        try:
            board.place_queen(row, col)
        except ValueError:
            legal = False
        else:
            legal = True
        self._episode_step += 1
        status = board.status
        if not legal:
            self._end_reason = EndReason.ILLEGAL_ACTION
        elif status is GameStatus.SOLVED:
            self._end_reason = EndReason.SOLVED
        elif status is GameStatus.DEAD_END:
            self._end_reason = EndReason.DEAD_END
        elif self._step_limit is not None and self._episode_step >= self._step_limit:
            self._end_reason = EndReason.TIME_LIMIT

        truncated = self._end_reason is EndReason.TIME_LIMIT
        terminated = self._end_reason is not None and not truncated
        observation, info = self._snapshot(board, status, last_action_legal=legal)
        return observation, self._rewards.for_outcome(self._end_reason), terminated, truncated, info

    def action_masks(self) -> NDArray[np.bool_]:
        """Return an independent row-major mask of the current board's legal placements."""
        return self._require_board().get_action_mask()

    def render(self) -> str | None:
        """Return a text snapshot in ANSI mode, or None when rendering is disabled."""
        if self.render_mode == "ansi":
            return render_board(self._require_board(), show_legal_moves=True)
        return None

    def close(self) -> None:
        """Release resources. Text-only environments have no resources to close."""

    def _require_board(self) -> PuzzleBoard:
        if self._board is None:
            raise RuntimeError("Reset is required before accessing the board")
        return self._board

    def _snapshot(
        self, board: PuzzleBoard, status: GameStatus, *, last_action_legal: bool | None
    ) -> tuple[Observation, StepInfo]:
        observation = encode_state(board)
        mask = observation[FeatureChannel.LEGAL_PLACEMENTS].flatten().astype(bool)
        return observation, {
            "board_size": self.board_size,
            "queen_count": int(board.queen_count),
            "episode_step": self._episode_step,
            "legal_action_count": int(mask.sum()),
            "action_mask": mask,
            "board_status": status.value,
            "end_reason": self._end_reason.value if self._end_reason is not None else None,
            "last_action_legal": last_action_legal,
            "solved": status is GameStatus.SOLVED,
        }
