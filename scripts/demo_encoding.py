"""Display the observable feature planes and supervised labels of real samples."""

import sys
from collections import Counter
from pathlib import Path

from demo_solver import CORRECTED_LAYOUT


def main() -> None:
    """Show a verified fixture and a larger generated sample."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data import (
        FeatureChannel,
        TrainingSample,
        VerifiedSolution,
        random_subset_samples,
        stratified_samples,
        trajectory_samples,
        validate_sample,
    )
    from puzzle_pilot.environment import PuzzleBoard, decode_action, render_board
    from puzzle_pilot.generation import PuzzleGenerator

    def describe_targets(sample: TrainingSample) -> None:
        print(f"Legal mask:   {sample.legal_action_mask.astype(int).tolist()}")
        print(f"Correct mask: {sample.correct_action_mask.astype(int).tolist()}")
        print(f"Distribution: {[round(p, 6) for p in sample.target_distribution.tolist()]}")

    board = PuzzleBoard(CORRECTED_LAYOUT)
    solution = VerifiedSolution(board, (1, 7, 8, 14))
    trajectory = trajectory_samples(solution)
    print(f"Verified 4x4 layout, initial state\n{render_board(board)}")
    describe_targets(trajectory[0])
    board.place_queen(0, 1)
    partial = trajectory[1]
    print(f"After placing (0, 1)\n{render_board(board)}")
    print(f"Inputs: {partial.features.shape}, {partial.features.dtype}")
    describe_targets(partial)
    validate_sample(partial, board)
    for channel in FeatureChannel:
        print(f"Channel {channel.value}: {channel.name.lower().replace('_', ' ')}")
        for row in partial.features[channel]:
            print("  " + " ".join(str(int(value)) for value in row))

    complete = solution.empty_board()
    for action in solution.action_ids:
        complete.place_queen(*decode_action(action, 4))
    print(f"Verified complete solution, shown separately\n{render_board(complete)}")
    print(f"Trajectory expert actions: {[sample.expert_action_id for sample in trajectory]}")
    random = random_subset_samples(solution, 5, seed=42)
    strata = stratified_samples(solution, 8, seed=42)
    print(f"Random subsets: {[s.state_id.placed_action_ids for s in random]}")
    print(f"Stratified subsets: {[s.state_id.placed_action_ids for s in strata]}")
    print(f"Stratified depth counts: {dict(Counter(s.placed_queen_count for s in strata))}")
    all_subsets = stratified_samples(solution, 15, seed=42)
    print(f"Full subset depth counts: {dict(Counter(s.placed_queen_count for s in all_subsets))}")
    print("Validation passed for the fixture samples and the displayed observation.")

    generated = PuzzleGenerator(seed=50).generate(size=8, max_attempts=300)
    larger = trajectory_samples(VerifiedSolution.from_generated(generated))[0]
    validate_sample(larger, generated.board)
    print(
        f"Verified 8x8 sample: features {larger.features.shape} {larger.features.dtype}, "
        f"legal/correct {larger.legal_action_mask.shape} {larger.legal_action_mask.dtype}, "
        f"distribution {larger.target_distribution.shape} {larger.target_distribution.dtype}"
    )
    print(f"8x8 raw NumPy payload: {larger.payload_bytes:,} bytes")


if __name__ == "__main__":
    main()
