def big_batch_slope(batch_slopes, batch_sizes):
    # batch_slopes: each small batch's AVERAGE slope over its photos
    # batch_sizes: how many photos were in each small batch
    # return the slope one big batch of all those photos would give
    return sum([batch_slope * batch_size for batch_slope, batch_size in zip(batch_slopes, batch_sizes)]) / sum(batch_sizes)
