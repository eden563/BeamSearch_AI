import math
from typing import List, Dict, Tuple


def beam_search(
    step_probabilities: List[Dict[str, float]],
    beam_width: int
) -> Tuple[List[str], float]:
    # Each element in the beam is a tuple: (sequence, log_score)
    beam = [([], 0.0)]

    for step_index, token_probs in enumerate(step_probabilities):
        all_candidates = []

        # Expand each sequence currently in the beam
        for sequence, log_score in beam:
            for token, probability in token_probs.items():
                # Skip invalid probabilities to avoid math errors
                if probability <= 0:
                    continue

                new_sequence = sequence + [token]
                new_log_score = log_score + math.log(probability)

                all_candidates.append((new_sequence, new_log_score))

        # If no candidates were generated stop early
        if not all_candidates:
            break

        # Rank all candidates by score (highest first)
        all_candidates.sort(key=lambda x: x[1], reverse=True)

        # Keep only the top k sequences
        beam = all_candidates[:beam_width]

    # Return the best sequence found
    best_sequence, best_score = beam[0]
    return best_sequence, best_score
