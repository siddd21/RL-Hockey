from collections import deque

class NStepAdder:
    def __init__(self, n, gamma, replay_buffer):
        assert n >= 1
        self.n = int(n)
        self.gamma = float(gamma)
        self.rb = replay_buffer
        self.q = deque(maxlen=self.n)  

    def reset(self):
        self.q.clear()

    def _return(self):
        R = 0.0
        for i, (_, _, r, _, _) in enumerate(self.q):
            R += (self.gamma ** i) * float(r)
        return R

    def push(self, s, a, r, s_next, done):
        self.q.append((s, int(a), float(r), s_next, bool(done)))

        if len(self.q) < self.n and not done:
            return

        if len(self.q) == self.n:
            s0, a0, *_ = self.q[0]
            sN = self.q[-1][3]
            doneN = self.q[-1][4]
            Rn = self._return()
            self.rb.store_transition(s0, a0, Rn, sN, doneN)

        if done:
            while len(self.q) > 1:
                self.q.popleft()
                s0, a0, *_ = self.q[0]
                sN = self.q[-1][3]
                doneN = self.q[-1][4]
                Rn = self._return()
                self.rb.store_transition(s0, a0, Rn, sN, doneN)
            self.q.clear()