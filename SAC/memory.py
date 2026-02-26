import numpy as np
import torch

# class to store transitions
class Memory():
    def __init__(self, max_size=1e5):
        self.transitions = np.asarray([])
        self.size = 0
        self.current_idx = 0
        self.max_size=int(max_size)

    def __len__(self):
        return self.size
        
    def add_transition(self, transitions_new):
        if self.size == 0:
            blank_buffer = [np.asarray(transitions_new, dtype=object)] * self.max_size
            self.transitions = np.asarray(blank_buffer)

        self.transitions[self.current_idx,:] = np.asarray(transitions_new, dtype=object)
        self.size = min(self.size + 1, self.max_size)
        self.current_idx = (self.current_idx + 1) % self.max_size

    def sample(self, device, batch=1):
        if batch > self.size:
            batch = self.size
        self.inds=np.random.choice(range(self.size), size=batch, replace=False)
        data = self.move_to_device(device, self.transitions[self.inds,:])
        return data

    def move_to_device(self, device, data):
        stack_and_convert = lambda x: torch.from_numpy(np.stack(x).astype(np.float32))
        data = map(stack_and_convert, zip(*data))
        data = (d.to(device) for d in data)
        return data
        

    def get_all_transitions(self):
        return self.transitions[0:self.size]
