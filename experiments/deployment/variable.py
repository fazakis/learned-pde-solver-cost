"""Variable-conductivity training trajectories, long-stream settings unchanged."""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
N = 1024
K = np.pi * np.arange(1, 17)
STEPS = (1024, 10240, 102400)
GEN_SEED = 31801
CLOCK = time.perf_counter


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rule(n):
    from numpy.polynomial.legendre import leggauss
    z, w = leggauss(n)
    return (1 + z) / 2, w / 2


def forcing_matrix(x):
    return np.sin(np.asarray(x)[..., None] * K)


def conductivity(x):
    return np.cos(np.asarray(x)[..., None] * np.array([2 * np.pi, 4 * np.pi]))


def panels(seed=82301):
    rng = np.random.default_rng(seed)
    c = rng.uniform(-1, 1, (N, 16))
    c /= np.linalg.norm(c, axis=1)[:, None]
    bank = rng.uniform(-.3, .3, (8, 2))
    unique = rng.uniform(-.3, .3, (N, 2))
    return {
        'fixed': (c, np.tile(bank[0], (N, 1))),
        'bank': (c, bank[np.arange(N) % 8]),
        'new': (c, unique),
    }


def validation_panel(seed=202611198231, count=256):
    rng = np.random.default_rng(seed)
    c = rng.uniform(-1, 1, (count, 16))
    c /= np.linalg.norm(c, axis=1)[:, None]
    b = rng.uniform(-.3, .3, (count, 2))
    return c, b


class Reference:
    def __init__(self, x, order=64):
        nodes, weights = rule(order)
        ends = np.r_[1., x]
        points = ends[:, None] * nodes
        self.weights = ends[:, None] * weights
        a = conductivity(points)
        F = (1 - np.cos(points[..., None] * K)) / K
        self.F = F
        self.a = a

    def solve(self, c, b):
        # Same integrated-flux reference as long-stream.
        w = self.weights / (1 + self.a @ b)
        g = (self.F @ c * w).sum(axis=1)
        v = w.sum(axis=1)
        return (g[0] / v[0]) * v[1:] - g[1:]


def relative(x, y, w):
    return float(np.sqrt(((x - y) ** 2) @ w / max((y ** 2) @ w, 1e-300)))


def mlp(n, width, d):
    return nn.Sequential(nn.Linear(n, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, d))


class Operator(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        width = 64 if method == 'modal' else 32
        self.branch = mlp(35, width, 32)
        if method == 'deeponet':
            self.trunk = mlp(1, 32, 32)
        self.register_buffer('ks', torch.arange(1, 17) * torch.pi)
        self.register_buffer('kout', torch.arange(1, 33) * torch.pi)
        self.register_buffer('sf', torch.tensor(forcing_matrix(np.arange(1, 33) / 33).T.copy(), dtype=torch.float32))
        self.register_buffer('sa', torch.tensor(conductivity(np.array([.125, .25, .5])).T.copy(), dtype=torch.float32))

    def coeff(self, c, b):
        return self.branch(torch.cat((c @ self.sf, b @ self.sa), dim=1))

    def forward(self, coef, x):
        if self.method == 'modal':
            return ((coef / self.kout.square()) * torch.sin(x * self.kout)).sum(dim=1, keepdim=True)
        return x * (1 - x) * (coef * self.trunk(2 * x - 1)).sum(dim=1, keepdim=True)

    def state_hash(self):
        h = hashlib.sha256()
        for name, value in self.state_dict().items():
            h.update(name.encode())
            h.update(value.detach().numpy().tobytes())
        return h.hexdigest()

    def fit_trajectory(self, checkpoints, out, initialization_seconds):
        setup_start = CLOCK()
        gen = torch.Generator().manual_seed(GEN_SEED)
        c = torch.rand((512, 16), generator=gen) * 2 - 1
        b = .6 * torch.rand((512, 2), generator=gen) - .3
        c[:128, 4:] = 0
        b[:128] = 0
        c = c / torch.linalg.vector_norm(c, dim=1, keepdim=True)
        opt = torch.optim.Adam(self.parameters(), lr=.001)
        k = torch.tensor([2., 4.]) * torch.pi
        done = 0
        clock = initialization_seconds + CLOCK() - setup_start
        marks = []
        for boundary in checkpoints:
            while done < boundary:
                t = CLOCK()
                ix = torch.randint(512, (96,), generator=gen)
                ci, bi = c[ix], b[ix]
                x = torch.rand((96, 1), generator=gen).requires_grad_()
                a = 1 + (bi * torch.cos(x * k)).sum(1, keepdim=True)
                ap = (-bi * k * torch.sin(x * k)).sum(1, keepdim=True)
                coef = self.coeff(ci, bi)
                if self.method == 'modal':
                    d = ((coef / self.kout) * torch.cos(x * self.kout)).sum(1, keepdim=True)
                    dd = (-coef * torch.sin(x * self.kout)).sum(1, keepdim=True)
                else:
                    u = self.forward(coef, x)
                    d = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
                    dd = torch.autograd.grad(d.sum(), x, create_graph=True)[0]
                f = (ci * torch.sin(x * self.ks)).sum(1, keepdim=True)
                loss = (-a * dd - ap * d - f).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                done += 1
                clock += CLOCK() - t
            path = out / f'weights-{boundary}.pt'
            torch.save(self.state_dict(), path)
            marks.append(dict(step=done, training_seconds=clock, file_sha256=sha(path),
                              state_sha256=self.state_hash(), file_bytes=path.stat().st_size))
        return marks

    @torch.no_grad()
    def predict(self, c, b, x):
        coef = self.coeff(torch.tensor(c[None], dtype=torch.float32),
                          torch.tensor(b[None], dtype=torch.float32))
        return self.forward(coef, x).flatten().numpy().astype(float)


def metrics(errors):
    e = np.asarray(errors, dtype=float)
    return dict(requests=len(e), median=float(np.median(e)), mean=float(e.mean()),
                p95=float(np.percentile(e, 95)), max=float(e.max()),
                fraction_le_1pct=float(np.mean(e <= .01)),
                fraction_le_5pct=float(np.mean(e <= .05)),
                fraction_le_10pct=float(np.mean(e <= .1)))


def evaluate(model, out, checkpoints, ref):
    c, b = validation_panel()
    x, w = rule(128)
    tx = torch.tensor(x[:, None], dtype=torch.float32)
    validation_truth = np.stack([ref.solve(c[i], b[i]) for i in range(len(c))])
    test = panels()
    result = {}
    for mark in checkpoints:
        loaded = Operator(model.method)
        loaded.load_state_dict(torch.load(out / f"weights-{mark['step']}.pt", map_location='cpu', weights_only=True))
        assert loaded.state_hash() == mark['state_sha256']
        snapshot = {}
        for name, (cs, bs) in test.items():
            t = CLOCK()
            pred = np.stack([loaded.predict(cs[i], bs[i], tx) for i in range(N)])
            query = CLOCK() - t
            truth = np.stack([ref.solve(cs[i], bs[i]) for i in range(len(cs))])
            np.savez_compressed(out / f"predictions-{mark['step']}-{name}.npz", prediction=pred)
            snapshot[name] = dict(metrics=metrics([relative(pred[i], truth[i], w) for i in range(N)]),
                                  query_seconds=query,
                                  prediction_sha256=sha(out / f"predictions-{mark['step']}-{name}.npz"))
        t = CLOCK()
        vp = np.stack([loaded.predict(c[i], b[i], tx) for i in range(len(c))])
        vq = CLOCK() - t
        np.savez_compressed(out / f"predictions-{mark['step']}-validation.npz", prediction=vp)
        snapshot['validation'] = dict(metrics=metrics([relative(vp[i], validation_truth[i], w) for i in range(len(c))]),
                                      query_seconds=vq,
                                      prediction_sha256=sha(out / f"predictions-{mark['step']}-validation.npz"))
        result[str(mark['step'])] = snapshot
    return result


def run( method, seed, out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    init_start = CLOCK()
    torch.manual_seed(seed)
    model = Operator(method)
    initialization_seconds = CLOCK() - init_start
    x, w = rule(128)
    ref = Reference(x, 64)
    t = CLOCK()
    marks = model.fit_trajectory(STEPS, out, initialization_seconds)
    training_clock = marks[-1]["training_seconds"]
    snapshots = evaluate(model, out, marks, ref)
    result = dict( method=method, seed=seed, steps=STEPS[-1], completed_updates=STEPS[-1],
                  training_seconds=training_clock, checkpoints=marks, snapshots=snapshots,
                  validation_split='separate independent generator, never used for selection',
                  test_split='frozen long-stream Fixed/Bank/New panels', reference_order=64,
                  peak_rss_bytes=__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss * 1024,
                  job_wall_s=CLOCK() - t)
    (out / 'result.json').write_text(json.dumps(result, allow_nan=False) + '\n')
    return result
