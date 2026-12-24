class EarlyStopping:
    def __init__(self, patience: int, mode: str = 'min'):
        # TODO: store patience, mode, best (initialized to +/-inf), and a bad-step counter
        self.patience = patience
        self.mode = mode
        self.best = float('inf') if self.mode == 'min' else float('-inf')
        self.counter = 0

    def step(self, metric: float) -> bool:
        # TODO: update best/counter, return True iff should stop
        if (self.mode == 'min' and self.best > metric) or (self.mode == 'max' and self.best < metric):
            self.best = metric
            self.counter = 0
            return False
        else:
            self.counter += 1
            return True if self.counter >= self.patience else False
            
