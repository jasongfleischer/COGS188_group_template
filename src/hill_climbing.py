import numpy as np

def hill_climb(predictors, score, seed, max_restarts, max_fits, max_steps):
    rng = np.random.default_rng(seed)
    scores = {}
    steps = 0

    for _ in range(max_restarts + 1):
        current = frozenset(p for p in predictors if rng.random() < 0.5)

        if current not in scores:
            scores[current] = score(current)

        while steps < max_steps and len(scores) < max_fits:
            steps += 1
            best_neighbor = current

            for predictor in rng.permutation(predictors):
                neighbor = current ^ {str(predictor)}

                #fit sets we haven't tried
                if neighbor not in scores:
                    if len(scores) >= max_fits:
                        break
                    scores[neighbor] = score(neighbor)

                if scores[neighbor] < scores[best_neighbor]:
                    best_neighbor = neighbor

            #restart if no improvement
            if best_neighbor == current:
                break

            current = best_neighbor

        if steps >= max_steps or len(scores) >= max_fits:
            break

    #lowest score across all starts
    best_set = min(scores, key=scores.get)
    return best_set, scores[best_set], len(scores)
