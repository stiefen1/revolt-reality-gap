import numpy as np


class Fifo:
    
    def __init__(self, width, height):
        self.history = np.zeros((height, width))
        self.width = width
        self.height = height
        
    def add(self, array):
        self.history[1:, :] = self.history[0:self.height-1, :]
        self.history[0, :] = array

    def get(self):
        return self.history
    
    def get_last(self):
        return self.history[-1, :]