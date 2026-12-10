import numpy as np

def simulated_annealing(predictors, score, seed, max_fits, max_steps,
                        t_start, t_end):
    rng = np.random.default_rng(seed)

    current = frozenset(p for p in predictors if rng.random() < 0.5)
    scores = {current: score(current)}
    best_set = current

    for step in range(max_steps):
        if len(scores) >= max_fits:
            break

        #cool according to whichever budget is further along
        progress = max(len(scores) / max_fits, step / max_steps)
        temperature = t_start * (t_end / t_start) ** progress

        #add or remove one random predictor
        predictor = str(rng.choice(predictors))
        neighbor = current ^ {predictor}

        if neighbor not in scores:
            scores[neighbor] = score(neighbor)

        change = scores[neighbor] - scores[current]

        #accept a better score, or sometimes a worse one
        if change <= 0 or rng.random() < np.exp(-change / temperature):
            current = neighbor

        if scores[current] < scores[best_set]:
            best_set = current

    return best_set, scores[best_set], len(scores)
