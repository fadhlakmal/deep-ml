import numpy as np

def steps(slopes_seen, step_size):
    # slopes_seen: one list per direction, every slope felt so far
    # step_size: the biggest step you'd ever take
    # return the step to take now in each direction
    slopes_seen = np.array(slopes_seen)
    dist = np.sqrt(np.mean(np.square(slopes_seen), axis=1))
    step = step_size / dist
    return -step * np.mean(slopes_seen, axis=1)
