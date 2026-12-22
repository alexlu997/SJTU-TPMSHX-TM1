class PausedRun(InterruptedError):

    def __init__(self, checkpoint_file):
        self.checkpoint_file = str(checkpoint_file)
        super().__init__(f'Calculation paused: {self.checkpoint_file}')
