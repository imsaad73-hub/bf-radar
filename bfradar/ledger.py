"""Permissioned ledger: ECDSA P-256 signatures, hash chain, endorsement rule and PBFT message timing."""
import hashlib, json, time, numpy as np
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes
from cryptography.exceptions import InvalidSignature
ALG = ec.ECDSA(hashes.SHA256())

class Ledger:
    def __init__(self, N):
        self.N, self.f = N, (N - 1) // 3
        self.q = (N + self.f) // 2 + 1                       # quorum; equals 2f+1 when N = 3f+1
        self.sk = [ec.generate_private_key(ec.SECP256R1()) for _ in range(N)]
        self.pk = [s.public_key() for s in self.sk]; self.chain = [dict(h="0" * 64)]
    def sign(self, i, body): return self.sk[i].sign(body, ALG)
    def ok(self, i, body, s):
        try: self.pk[i].verify(s, body, ALG); return True
        except InvalidSignature: return False
    @staticmethod
    def body(tx): return json.dumps(tx, sort_keys=True).encode()
    def endorsed(self, tx, sigs):                            # contract rule: f+1 distinct valid endorsers
        b = self.body(tx); return len({i for i, s in sigs if self.ok(i, b, s)}) >= self.f + 1
    def append(self, txs, votes):
        prev = self.chain[-1]["h"]; body = self.body(dict(prev=prev, txs=txs))
        h = hashlib.sha256(body).hexdigest()
        assert len({i for i, s in votes(h) if self.ok(i, h.encode(), s)}) >= self.q
        self.chain.append(dict(prev=prev, txs=txs, h=h)); return h
    def verify(self):
        return all(b["prev"] == a["h"] and hashlib.sha256(self.body(dict(prev=b["prev"], txs=b["txs"]))).hexdigest() == b["h"]
                   for a, b in zip(self.chain, self.chain[1:]))

def crypto_cost(n=400):
    L = Ledger(4); b = b"x" * 400
    t = time.perf_counter(); S = [L.sign(0, b) for _ in range(n)]; a = (time.perf_counter() - t) / n
    t = time.perf_counter(); [L.ok(0, b, s) for s in S]; return a, (time.perf_counter() - t) / n

def pbft(owd, rng, t0, primary, crashed=(), sv=2e-4, timeout=1.0):
    """Commit time at each replica for a proposal ready at the primary at t0. Returns (times, messages)."""
    N = len(owd); f = (N - 1) // 3; q = (N + f) // 2 + 1; msgs = 0
    J = lambda: owd * rng.lognormal(0, .1, owd.shape) + sv
    while primary in crashed: t0 += timeout + np.max(owd); primary = (primary + 1) % N; msgs += N * (N - 1)
    live = np.array([i not in crashed for i in range(N)])
    pp = t0 + J()[primary]; pp[primary] = t0
    def phase(send):
        A = send[:, None] + J(); A[np.arange(N), np.arange(N)] = send; A[~live] = np.inf
        return np.sort(A, 0)[q - 1]
    pr = np.maximum(phase(pp), pp); cm = np.maximum(phase(pr), pr)
    n = live.sum(); return np.where(live, cm, np.inf), msgs + (N - 1) + 2 * n * (N - 1)
