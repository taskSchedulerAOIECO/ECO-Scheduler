"""
sched_core.py — inti simulator & algoritma Projek Akhir Kecerdasan Komputasional 2026
"Penjadwalan Tugas Hemat Energi Menggunakan ECO dengan OBL Adaptif pada Beban Kerja Nyata"

Satu file ini dipakai bersama oleh eksperimen DAN aplikasi demonstrasi, sehingga angka
di demo identik dengan angka di artikel (seed yang sama -> hasil yang sama).

Isi:
  - Model sistem: ET, B(j), makespan, energi aktif-idle, DI, throughput, utilisasi, fitness
  - Decoder: 'floor' (v = floor(x)) dan 'rk' (random key + earliest-finish, untuk ablasi)
  - Heuristik acuan: Min-Min
  - Metaheuristik: GA, PSO, ABC, MPA, ECO, IECO, AO-IECO
  - Statistik: Wilcoxon rank-sum, Friedman + post-hoc Holm

Semua algoritma diberi anggaran evaluasi fungsi (FE) yang sama: N x T.
Parameter yang bergantung waktu memakai tau = FE_terpakai / anggaran, agar adil bila
suatu algoritma memakai >1 evaluasi per iterasi (MPA, AO-IECO).
"""
import math
import time
import numpy as np

# ----------------------------------------------------------------------------------
# 1. Model sistem
# ----------------------------------------------------------------------------------
# Tipe VM (Tabel II artikel). Nilai daya adalah ASUMSI karena trace publik tidak memuat daya.
VM_TYPES = {
    "Small":   (500.0,  72.0, 120.0),   # (MIPS, P_idle W, P_max W)
    "Medium":  (1000.0, 108.0, 180.0),
    "Large":   (2000.0, 150.0, 250.0),
    "X-Large": (4000.0, 210.0, 350.0),
}


def make_vms(m, order="interleaved"):
    """
    m VM heterogen, tipe diulang bergiliran Small, Medium, Large, X-Large.
    order="interleaved": urutan indeks S, M, L, XL, S, M, ... (bawaan, dipakai di eksperimen utama)
    order="sorted"     : jenis VM yang sama, indeks diurutkan dari MIPS terkecil ke terbesar
                         (uji hipotesis: indeks VM yang bermakna membuat operator kontinu & OBL efektif)
    """
    names = list(VM_TYPES)
    types = [names[i % len(names)] for i in range(m)]
    if order == "sorted":
        types = sorted(types, key=lambda t: VM_TYPES[t][0])
    mips = np.array([VM_TYPES[t][0] for t in types])
    pidle = np.array([VM_TYPES[t][1] for t in types])
    pmax = np.array([VM_TYPES[t][2] for t in types])
    return {"types": types, "mips": mips, "pidle": pidle, "pmax": pmax}


def custom_vms(mips, pidle, pmax):
    mips, pidle, pmax = (np.asarray(v, float) for v in (mips, pidle, pmax))
    return {"types": [f"VM{j+1}" for j in range(len(mips))], "mips": mips, "pidle": pidle, "pmax": pmax}


class Problem:
    """Instans penjadwalan: n tugas independen non-preemptive ke m VM heterogen."""

    def __init__(self, lengths_mi, vms, weights=(0.45, 0.45, 0.10), ref=None, decoder="floor"):
        self.L = np.asarray(lengths_mi, dtype=float)
        self.n = len(self.L)
        self.vms = vms
        self.mips, self.pidle, self.pmax = vms["mips"], vms["pidle"], vms["pmax"]
        self.m = len(self.mips)
        self.lb, self.ub = 0.0, float(self.m)          # ruang kontinu x in [0, m) -> VM 0..m-1
        self.weights = tuple(weights)
        self.decoder = decoder
        self.ET = self.L[:, None] / self.mips[None, :]  # ET(i,j) = L(i)/MIPS(j)   (1)
        self.fe = 0
        if ref is None:
            ms, e, _ = self.metrics(minmin(self))
            ref = (ms, e)
        self.ref = ref                                  # MS_ref, E_ref dari Min-Min

    # ---------- decoding ----------
    def decode(self, X):
        X = np.atleast_2d(X)
        if self.decoder == "floor":                     # v(i) = floor(x_i)   (7)
            return np.clip(np.floor(X), 0, self.m - 1).astype(np.int64)
        if self.decoder == "rk":
            return np.vstack([self._decode_rk(x) for x in X])
        raise ValueError(self.decoder)

    def _decode_rk(self, x):
        """Random key: urutan prioritas = argsort(x); tiap tugas ke VM yang selesai paling awal."""
        finish = np.zeros(self.m)
        a = np.empty(self.n, dtype=np.int64)
        for i in np.argsort(x, kind="stable"):
            ct = finish + self.ET[i]
            j = int(np.argmin(ct))
            a[i] = j
            finish[j] = ct[j]
        return a

    @staticmethod
    def encode(assign):
        """Jadwal diskret -> titik kontinu di tengah sel VM (untuk decoder 'floor')."""
        return np.asarray(assign, float) + 0.5

    # ---------- model ----------
    def busy(self, A):
        """B(j) = jumlah ET tugas yang dipetakan ke VM j   (2).  A: (P, n) int -> (P, m)."""
        A = np.atleast_2d(A)
        P = A.shape[0]
        et = self.ET[np.arange(self.n)[None, :], A]
        idx = A + self.m * np.arange(P)[:, None]
        return np.bincount(idx.ravel(), weights=et.ravel(), minlength=P * self.m).reshape(P, self.m)

    def metrics_batch(self, A):
        B = self.busy(A)
        ms = B.max(axis=1)                                                    # (3)
        e = (self.pmax * B + self.pidle * (ms[:, None] - B)).sum(axis=1)     # (4) Joule
        di = (B.max(axis=1) - B.min(axis=1)) / B.mean(axis=1)                 # (5)
        return ms, e, di, B

    def metrics(self, assign):
        ms, e, di, _ = self.metrics_batch(np.asarray(assign)[None, :])
        return float(ms[0]), float(e[0]), float(di[0])

    def full_metrics(self, assign):
        ms, e, di, B = self.metrics_batch(np.asarray(assign)[None, :])
        ms, e, di, B = float(ms[0]), float(e[0]), float(di[0]), B[0]
        return {
            "makespan_s": ms,
            "energy_kWh": e / 3.6e6,
            "DI": di,
            "throughput_task_per_s": self.n / ms,
            "utilization": float(B.sum() / (self.m * ms)),
            "fitness": self.fitness_of(ms, e, di),
            "valid": bool(np.all((assign >= 0) & (assign < self.m)) and len(assign) == self.n),
        }

    def fitness_of(self, ms, e, di):
        w1, w2, w3 = self.weights
        return w1 * ms / self.ref[0] + w2 * e / self.ref[1] + w3 * di        # (6)

    def fitness_assign(self, A, count=True):
        ms, e, di, _ = self.metrics_batch(A)
        if count:
            self.fe += len(ms)
        return self.fitness_of(ms, e, di)

    def evaluate(self, X):
        return self.fitness_assign(self.decode(X))


# ----------------------------------------------------------------------------------
# 2. Heuristik Min-Min
# ----------------------------------------------------------------------------------
def minmin(prob):
    n, m = prob.n, prob.m
    ready = np.zeros(m)
    left = np.ones(n, bool)
    a = np.empty(n, dtype=np.int64)
    for _ in range(n):
        idx = np.flatnonzero(left)
        ct = ready[None, :] + prob.ET[idx]
        best_vm = ct.argmin(axis=1)
        best_ct = ct[np.arange(len(idx)), best_vm]
        k = int(best_ct.argmin())
        i, j = idx[k], best_vm[k]
        a[i] = j
        ready[j] = best_ct[k]
        left[i] = False
    return a


# ----------------------------------------------------------------------------------
# 3. Utilitas umum
# ----------------------------------------------------------------------------------
class Tracker:
    """Mencatat solusi terbaik global dan kurva konvergensi terhadap FE."""

    def __init__(self, prob):
        self.prob = prob
        self.best_f = np.inf
        self.best_assign = None
        self.curve_fe, self.curve_f = [], []
        self.obl_fe = []                       # FE saat OBL adaptif dipicu (penanda di grafik)

    def update(self, F, A):
        k = int(np.argmin(F))
        improved = F[k] < self.best_f - 1e-12
        if improved:
            self.best_f = float(F[k])
            self.best_assign = np.array(A[k], copy=True)
        return improved

    def log(self):
        self.curve_fe.append(self.prob.fe)
        self.curve_f.append(self.best_f)


def _result(name, prob, tr, t0, extra=None):
    out = {
        "algorithm": name,
        "best_f": tr.best_f,
        "best_assign": tr.best_assign,
        "curve_fe": np.array(tr.curve_fe),
        "curve_f": np.array(tr.curve_f),
        "obl_fe": list(tr.obl_fe),
        "fe": prob.fe,
        "time_s": time.perf_counter() - t0,
    }
    out.update(prob.full_metrics(tr.best_assign))
    if extra:
        out.update(extra)
    return out


def levy(rng, d, beta=1.5):
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
             / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.standard_normal(d) * sigma
    v = rng.standard_normal(d)
    return u / np.abs(v) ** (1 / beta)


def logistic_init(rng, N, d, lb, ub):
    """Inisialisasi chaos logistik seperti kode resmi ECO (satu langkah peta logistik a=4)."""
    x0 = rng.random((N, d))
    x = 4.0 * x0 * (1.0 - x0)
    return lb + (ub - lb) * x


def _clip(prob, X):
    return np.clip(X, prob.lb, prob.ub - 1e-9)


def _budget(prob, N, T):
    prob.fe = 0
    return N * T


# ----------------------------------------------------------------------------------
# 4. Pembanding: GA, PSO, ABC, MPA
# ----------------------------------------------------------------------------------
def run_ga(prob, N=40, T=300, seed=0, pc=0.9, pm=None, tour=3, elite=2, pm_mult=1.0, minmin_seed=False):
    """GA kromosom integer: turnamen, crossover uniform, mutasi random-reset, elitisme.
    minmin_seed=True: 10% populasi awal = Min-Min + gangguan 5% (sama persis dengan AO-IECO), untuk kontrol keadilan."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    budget = _budget(prob, N, T)
    pm = pm_mult / prob.n if pm is None else pm
    tr = Tracker(prob)
    pop = rng.integers(0, prob.m, size=(N, prob.n))
    if minmin_seed:
        base = minmin(prob)
        pop[0] = base
        for r in range(1, max(1, round(0.1 * N))):
            y = base.copy()
            idx = rng.random(prob.n) < 0.05
            y[idx] = rng.integers(0, prob.m, idx.sum())
            pop[r] = y
    f = prob.fitness_assign(pop)
    tr.update(f, pop); tr.log()
    while prob.fe < budget:
        order = np.argsort(f)
        kids = [pop[order[i]].copy() for i in range(elite)]
        n_child = min(N - elite, budget - prob.fe)
        if n_child <= 0:
            break
        children = np.empty((n_child, prob.n), dtype=np.int64)
        for c in range(n_child):
            p1 = pop[min(rng.integers(0, N, tour), key=lambda i: f[i])]
            p2 = pop[min(rng.integers(0, N, tour), key=lambda i: f[i])]
            child = np.where(rng.random(prob.n) < 0.5, p1, p2) if rng.random() < pc else p1.copy()
            mut = rng.random(prob.n) < pm
            child[mut] = rng.integers(0, prob.m, mut.sum())
            children[c] = child
        fc = prob.fitness_assign(children)
        pop = np.vstack([np.array(kids), children])
        f = np.concatenate([f[order[:elite]], fc])
        if len(pop) < N:   # sisa anggaran habis di tengah generasi
            pop = np.vstack([pop, pop[: N - len(pop)]]); f = np.concatenate([f, f[: N - len(f)]])
        tr.update(fc, children); tr.log()
    return _result("GA", prob, tr, t0)


def run_pso(prob, N=40, T=300, seed=0, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, vmax_frac=0.2):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    budget = _budget(prob, N, T)
    tr = Tracker(prob)
    lb, ub = prob.lb, prob.ub
    vmax = vmax_frac * (ub - lb)
    X = rng.uniform(lb, ub, (N, prob.n))
    V = rng.uniform(-vmax, vmax, (N, prob.n))
    A = prob.decode(X); f = prob.fitness_assign(A)
    pbest, pf = X.copy(), f.copy()
    g = np.argmin(pf)
    tr.update(f, A); tr.log()
    while prob.fe < budget:
        tau = prob.fe / budget
        w = w_max - (w_max - w_min) * tau
        r1, r2 = rng.random((N, prob.n)), rng.random((N, prob.n))
        V = np.clip(w * V + c1 * r1 * (pbest - X) + c2 * r2 * (pbest[g] - X), -vmax, vmax)
        X = _clip(prob, X + V)
        A = prob.decode(X); f = prob.fitness_assign(A)
        imp = f < pf
        pbest[imp], pf[imp] = X[imp], f[imp]
        g = np.argmin(pf)
        tr.update(f, A); tr.log()
    return _result("PSO", prob, tr, t0)


def run_abc(prob, N=40, T=300, seed=0, limit=100):
    """ABC (Karaboga): SN = N/2 sumber makanan; employed, onlooker, scout."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    budget = _budget(prob, N, T)
    tr = Tracker(prob)
    SN, D = max(2, N // 2), prob.n
    X = rng.uniform(prob.lb, prob.ub, (SN, D))
    A = prob.decode(X); f = prob.fitness_assign(A)
    trial = np.zeros(SN, int)
    tr.update(f, A); tr.log()

    def neighbour(i):
        k = rng.choice([s for s in range(SN) if s != i])
        j = rng.integers(D)
        v = X[i].copy()
        v[j] = v[j] + rng.uniform(-1, 1) * (X[i, j] - X[k, j])
        return _clip(prob, v)

    while prob.fe < budget:
        # employed bees
        V = np.array([neighbour(i) for i in range(SN)])
        Av = prob.decode(V); fv = prob.fitness_assign(Av)
        imp = fv < f
        X[imp], f[imp] = V[imp], fv[imp]; trial[imp] = 0; trial[~imp] += 1
        tr.update(fv, Av)
        if prob.fe >= budget:
            tr.log(); break
        # onlooker bees
        fit = 1.0 / (1.0 + f)
        sel = rng.choice(SN, size=SN, p=fit / fit.sum())
        V = np.array([neighbour(i) for i in sel])
        Av = prob.decode(V); fv = prob.fitness_assign(Av)
        for c, i in enumerate(sel):
            if fv[c] < f[i]:
                X[i], f[i], trial[i] = V[c], fv[c], 0
            else:
                trial[i] += 1
        tr.update(fv, Av)
        # scout bee
        s = int(np.argmax(trial))
        if trial[s] > limit and prob.fe < budget:
            X[s] = rng.uniform(prob.lb, prob.ub, D)
            a = prob.decode(X[s]); f[s] = prob.fitness_assign(a)[0]; trial[s] = 0
            tr.update(f[s:s + 1], a)
        tr.log()
    return _result("ABC", prob, tr, t0)


def run_mpa(prob, N=40, T=300, seed=0, FADs=0.2, P=0.5):
    """Marine Predators Algorithm (Faramarzi dkk., 2020); 2 evaluasi per iterasi."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    budget = _budget(prob, N, T)
    tr = Tracker(prob)
    D, lb, ub = prob.n, prob.lb, prob.ub
    Prey = rng.uniform(lb, ub, (N, D))
    A = prob.decode(Prey); f = prob.fitness_assign(A)
    tr.update(f, A); tr.log()
    top_x, top_f = Prey[np.argmin(f)].copy(), f.min()
    old_prey, old_f = Prey.copy(), f.copy()
    while prob.fe < budget:
        tau = prob.fe / budget
        CF = (1 - tau) ** (2 * tau)
        Elite = np.tile(top_x, (N, 1))
        RB = rng.standard_normal((N, D))
        RL = 0.05 * np.vstack([levy(rng, D) for _ in range(N)])
        R = rng.random((N, D))
        if tau < 1 / 3:
            step = RB * (Elite - RB * Prey)
            Prey = Prey + P * R * step
        elif tau < 2 / 3:
            h = N // 2
            step1 = RL[:h] * (Elite[:h] - RL[:h] * Prey[:h])
            Prey[:h] = Prey[:h] + P * R[:h] * step1
            step2 = RB[h:] * (RB[h:] * Elite[h:] - Prey[h:])
            Prey[h:] = Elite[h:] + P * CF * step2
        else:
            step = RL * (RL * Elite - Prey)
            Prey = Elite + P * CF * step
        Prey = _clip(prob, Prey)
        A = prob.decode(Prey); f = prob.fitness_assign(A)
        tr.update(f, A)
        # memory saving
        worse = f > old_f
        Prey[worse], f[worse] = old_prey[worse], old_f[worse]
        if f.min() < top_f:
            top_f, top_x = f.min(), Prey[np.argmin(f)].copy()
        old_prey, old_f = Prey.copy(), f.copy()
        if prob.fe >= budget:
            tr.log(); break
        # FADs effect
        if rng.random() < FADs:
            U = rng.random((N, D)) < FADs
            Prey = Prey + CF * (lb + rng.random((N, D)) * (ub - lb)) * U
        else:
            r = rng.random()
            i1, i2 = rng.permutation(N), rng.permutation(N)
            Prey = Prey + (FADs * (1 - r) + r) * (Prey[i1] - Prey[i2])
        Prey = _clip(prob, Prey)
        A = prob.decode(Prey); f = prob.fitness_assign(A)
        tr.update(f, A)
        worse = f > old_f
        Prey[worse], f[worse] = old_prey[worse], old_f[worse]
        if f.min() < top_f:
            top_f, top_x = f.min(), Prey[np.argmin(f)].copy()
        old_prey, old_f = Prey.copy(), f.copy()
        tr.log()
    return _result("MPA", prob, tr, t0)


# ----------------------------------------------------------------------------------
# 5. Keluarga ECO: ECO, IECO, AO-IECO
# ----------------------------------------------------------------------------------
def _close(x, schools):
    """Sekolah terdekat (jarak Manhattan) — fungsi close() pada kode resmi ECO."""
    d = np.abs(schools - x).sum(axis=1)
    return schools[int(np.argmin(d))]


def _local_search(prob, assign):
    """Pindahkan tugas terbesar dari VM tersibuk ke VM lain bila fitness turun (m-1 evaluasi)."""
    B = prob.busy(assign)[0]
    j_star = int(np.argmax(B))
    on = np.flatnonzero(assign == j_star)
    if len(on) == 0:
        return assign, None
    i = on[int(np.argmax(prob.ET[on, j_star]))]
    cands = np.repeat(assign[None, :], prob.m, axis=0)
    cands[:, i] = np.arange(prob.m)
    cands = np.delete(cands, j_star, axis=0)
    fc = prob.fitness_assign(cands)
    k = int(np.argmin(fc))
    return cands[k], float(fc[k])


def run_eco_family(prob, N=40, T=300, seed=0, variant="ECO",
                   jump=None, adaptive_params=None, restart=None,
                   minmin_seed=None, obl_init=None, obl_adaptive=None, local_search=None,
                   k_stag=10, obl_frac=0.3, ls_every=10, restart_frac=2 / 3, H=0.5, decoder=None, g1=0.2, g2=0.1):
    """
    variant: 'ECO'     -> kode resmi Lian dkk. (2024)
             'IECO'    -> + jumping strategy, adaptasi eksponensial-logaritmik (w, P, JF),
                          early stopping = restart populasi pada 2/3 anggaran (Tang dkk., 2025)
             'AO-IECO' -> IECO + 10% Min-Min + OBL awal + OBL adaptif saat stagnan + local search
    Setiap komponen bisa dinyalakan/dimatikan lewat argumen (dipakai untuk studi ablasi).
    Tahap dipilih bergiliran tiap iterasi: t mod 3 = 1 SD, 2 SMP, 0 SMA (kode resmi ECO).
    """
    is_ieco = variant in ("IECO", "AO-IECO")
    is_ao = variant == "AO-IECO"
    jump = is_ieco if jump is None else jump
    adaptive_params = is_ieco if adaptive_params is None else adaptive_params
    restart = is_ieco if restart is None else restart
    minmin_seed = is_ao if minmin_seed is None else minmin_seed
    obl_init = is_ao if obl_init is None else obl_init
    obl_adaptive = is_ao if obl_adaptive is None else obl_adaptive
    local_search = is_ao if local_search is None else local_search

    if decoder is not None and decoder != prob.decoder:   # untuk ablasi decoder
        old = prob.decoder
        prob.decoder = decoder
        try:
            return run_eco_family(prob, N, T, seed, variant, jump, adaptive_params, restart, minmin_seed,
                                  obl_init, obl_adaptive, local_search, k_stag, obl_frac, ls_every,
                                  restart_frac, H, None, g1, g2)
        finally:
            prob.decoder = old
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    budget = _budget(prob, N, T)
    tr = Tracker(prob)
    D, lb, ub = prob.n, prob.lb, prob.ub
    G1n, G2n = max(1, round(g1 * N)), max(1, round(g2 * N))   # rasio sekolah SD / SMP-SMA

    def init_pop():
        X = logistic_init(rng, N, D, lb, ub)
        if minmin_seed:
            k = max(1, round(0.1 * N))
            base = prob.encode(minmin(prob))
            X[0] = base
            for r in range(1, k):                  # salinan Min-Min dengan sedikit gangguan
                y = base.copy()
                idx = rng.random(D) < 0.05
                y[idx] = rng.uniform(lb, ub, idx.sum())
                X[r] = y
        X = _clip(prob, X)
        A = prob.decode(X); f = prob.fitness_assign(A); tr.update(f, A)
        if obl_init:                               # OBL pada populasi awal: ambil N terbaik dari X u X'
            Xo = _clip(prob, lb + ub - X)
            Ao = prob.decode(Xo); fo = prob.fitness_assign(Ao); tr.update(fo, Ao)
            allX, allf = np.vstack([X, Xo]), np.concatenate([f, fo])
            keep = np.argsort(allf)[:N]
            X, f = allX[keep], allf[keep]
        return X, f

    X, f = init_pop()
    tr.log()
    run_best_f, run_best_x = f.min(), X[np.argmin(f)].copy()   # pemandu pencarian (direset saat restart)
    stag, t, restarted = 0, 0, False
    obl_count = ls_count = 0

    while prob.fe < budget:
        t += 1
        tau = prob.fe / budget
        # urutkan: indeks awal = sekolah (elite)
        order = np.argsort(f); X, f = X[order], f[order]
        R1, R2 = rng.random(), rng.random()
        if adaptive_params:                       # Tang dkk. (2025) Eq. 18-21
            Tp = 1.0 / (1.0 + math.exp(-2.0 * (tau - 0.5)))
            w = 0.1 * math.log(2.0 - Tp)
            P = 4.0 * rng.standard_normal() * (1.0 - Tp)
            JF = 0.1 * math.exp(-10.0 * tau)
        else:                                     # ECO asli
            w = 0.1 * math.log(2.0 - tau)
            P = 4.0 * rng.standard_normal() * (1.0 - tau)
            JF = None
        E = math.pi * tau / P if abs(P) > 1e-12 else 0.0

        def J(a):                                  # jumping strategy: floor(A/JF)*JF
            return np.floor(a / JF) * JF if (jump and JF and JF > 1e-12) else a

        mean_pop = X.mean(axis=0)
        Xn = X.copy()
        stage = t % 3                              # 1 = SD, 2 = SMP, 0 = SMA
        for j in range(N):
            x = X[j]
            if stage == 1:                         # Sekolah dasar
                if j < G1n:
                    Xn[j] = x + w * (mean_pop - x) * levy(rng, D)
                else:
                    c = _close(x, X[:G1n])
                    Xn[j] = x + (J(w * (c - x)) if jump else w * (c - x) * rng.standard_normal())
            elif stage == 2:                       # Sekolah menengah pertama
                if j < G2n:
                    Xn[j] = x + (run_best_x - mean_pop) * math.exp(tau - 1.0) * levy(rng, D)
                else:
                    c = _close(x, X[:G2n])
                    if jump:
                        a = P * (E * w * (c - x)) if R1 < H else P * (w * (c - x))
                        Xn[j] = x - w * c - J(a)
                    else:
                        Xn[j] = (x - w * c - P * (E * w * c - x)) if R1 < H else (x - w * c - P * (w * c - x))
            else:                                  # Sekolah menengah atas
                if j < G2n:
                    Xn[j] = x + (run_best_x - x) * rng.standard_normal() - (run_best_x - x) * rng.standard_normal()
                else:
                    if jump:
                        a = P * E * (run_best_x - x) if R2 < H else P * (run_best_x - x)
                        Xn[j] = run_best_x - J(a)
                    else:
                        Xn[j] = (run_best_x - P * (E * run_best_x - x)) if R2 < H else (run_best_x - P * (run_best_x - x))
        Xn = _clip(prob, Xn)
        n_eval = min(N, budget - prob.fe)
        An = prob.decode(Xn[:n_eval]); fn = prob.fitness_assign(An)
        better = fn < f[:n_eval]                   # seleksi greedy
        X[:n_eval][better], f[:n_eval][better] = Xn[:n_eval][better], fn[better]
        improved = tr.update(fn, An)
        if f.min() < run_best_f:
            run_best_f, run_best_x = f.min(), X[np.argmin(f)].copy()

        # ---- komponen AO ----
        stag = 0 if improved else stag + 1
        if obl_adaptive and stag >= k_stag and prob.fe < budget:
            k = min(max(1, math.ceil(obl_frac * N)), budget - prob.fe)
            worst = np.argsort(f)[-k:]
            Xo = _clip(prob, lb + ub - X[worst])   # x' = lb + ub - x   (8)
            Ao = prob.decode(Xo); fo = prob.fitness_assign(Ao)
            acc = fo < f[worst]
            X[worst[acc]], f[worst[acc]] = Xo[acc], fo[acc]
            tr.obl_fe.append(prob.fe); obl_count += 1
            if tr.update(fo, Ao):
                stag = 0
            stag = 0
        if local_search and t % ls_every == 0 and prob.fe + prob.m <= budget:
            b = int(np.argmin(f))
            a_new, f_new = _local_search(prob, prob.decode(X[b])[0])
            ls_count += 1
            if f_new is not None and f_new < f[b]:
                frac = X[b] - np.floor(X[b])
                X[b] = _clip(prob, a_new + frac)
                f[b] = f_new
                tr.update(np.array([f_new]), a_new[None, :])
        if f.min() < run_best_f:
            run_best_f, run_best_x = f.min(), X[np.argmin(f)].copy()

        # ---- early stopping IECO: restart populasi pada 2/3 anggaran, simpan terbaik ----
        if restart and not restarted and prob.fe >= restart_frac * budget and prob.fe + N <= budget:
            restarted = True
            X, f = init_pop()
            run_best_f, run_best_x = f.min(), X[np.argmin(f)].copy()
            stag = 0
        tr.log()

    return _result(variant, prob, tr, t0, {"obl_triggers": obl_count, "local_search_calls": ls_count})


def run_eco(prob, **kw):
    return run_eco_family(prob, variant="ECO", **kw)


def run_ieco(prob, **kw):
    return run_eco_family(prob, variant="IECO", **kw)


def run_aoieco(prob, **kw):
    return run_eco_family(prob, variant="AO-IECO", **kw)


def run_minmin(prob, **kw):
    t0 = time.perf_counter()
    prob.fe = 0
    tr = Tracker(prob)
    a = minmin(prob)
    tr.update(prob.fitness_assign(a[None, :]), a[None, :]); tr.log()
    return _result("Min-Min", prob, tr, t0)


ALGORITHMS = {
    "Min-Min": run_minmin,
    "GA": run_ga,
    "PSO": run_pso,
    "ABC": run_abc,
    "MPA": run_mpa,
    "ECO": run_eco,
    "IECO": run_ieco,
    "AO-IECO": run_aoieco,
}

# Varian ablasi: masing-masing hanya mengubah satu hal dibanding AO-IECO lengkap
ABLATION = {
    "ECO-diskrit":         dict(variant="ECO"),
    "ECO+random-key":      dict(variant="ECO", decoder="rk"),
    "IECO":                dict(variant="IECO"),
    "IECO+OBL-selalu":     dict(variant="IECO", obl_adaptive=True, k_stag=1),
    "IECO+OBL-adaptif":    dict(variant="IECO", obl_adaptive=True),
    "AO-IECO tanpa LS":    dict(variant="AO-IECO", local_search=False),
    "AO-IECO tanpa Min-Min": dict(variant="AO-IECO", minmin_seed=False),
    "AO-IECO tanpa Min-Min & LS": dict(variant="AO-IECO", minmin_seed=False, local_search=False),
    "AO-IECO lengkap":     dict(variant="AO-IECO"),
}


# ----------------------------------------------------------------------------------
# 6. Statistik
# ----------------------------------------------------------------------------------
def holm(pvals):
    """Koreksi Holm-Bonferroni. pvals: dict nama->p. Kembalikan dict nama->p_adj."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for r, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - r) * p))
        out[k] = running
    return out


def compare_to(df, target="AO-IECO", metric="fitness", alpha=0.05):
    """Wilcoxon rank-sum (run independen) target vs tiap pembanding, p dikoreksi Holm."""
    from scipy.stats import ranksums
    import pandas as pd
    a = df.loc[df.algorithm == target, metric].values
    rows, raw = [], {}
    for alg in df.algorithm.unique():
        if alg == target:
            continue
        b = df.loc[df.algorithm == alg, metric].values
        if len(b) < 2 or len(a) < 2 or (np.ptp(np.concatenate([a, b])) == 0):
            raw[alg] = 1.0
        else:
            raw[alg] = float(ranksums(a, b).pvalue)
        rows.append((alg, np.median(a), np.median(b)))
    adj = holm(raw)
    out = []
    for alg, ma, mb in rows:
        sign = "+" if (adj[alg] < alpha and ma < mb) else ("-" if (adj[alg] < alpha and ma > mb) else "=")
        out.append({"pembanding": alg, f"median {target}": ma, "median pembanding": mb,
                    "p (rank-sum)": raw[alg], "p Holm": adj[alg], "hasil": sign})
    return pd.DataFrame(out)


def friedman_ranks(df, metric="fitness", block="run"):
    """Peringkat rata-rata Friedman. Blok = run (pilot) atau skenario (eksperimen penuh)."""
    from scipy.stats import friedmanchisquare
    import pandas as pd
    piv = df.pivot_table(index=block, columns="algorithm", values=metric, aggfunc="mean").dropna()
    ranks = piv.rank(axis=1).mean().sort_values()
    stat, p = (np.nan, np.nan)
    if piv.shape[1] >= 3 and piv.shape[0] >= 2:
        stat, p = friedmanchisquare(*[piv[c].values for c in piv.columns])
    return pd.DataFrame({"peringkat rata-rata": ranks}), stat, p


# ----------------------------------------------------------------------------------
# 7. Tuning parameter (random search dengan anggaran evaluasi tetap)
# ----------------------------------------------------------------------------------
BUDGET_FE = 12_000          # anggaran evaluasi fungsi per run, sama untuk semua algoritma

DEFAULT_PARAMS = {
    "GA":      dict(N=40, pc=0.9, pm_mult=1.0, tour=3, elite=2),
    "PSO":     dict(N=40, w_min=0.4, c1=2.0, c2=2.0, vmax_frac=0.2),
    "ABC":     dict(N=40, limit=100),
    "MPA":     dict(N=40, FADs=0.2, P=0.5),
    "ECO":     dict(N=40, H=0.5, g1=0.2, g2=0.1),
    "IECO":    dict(N=40, H=0.5, g1=0.2, g2=0.1, restart_frac=2 / 3),
    "AO-IECO": dict(N=40, H=0.5, g1=0.2, g2=0.1, restart_frac=2 / 3, k_stag=10, obl_frac=0.3, ls_every=10),
}

SEARCH_SPACE = {
    "GA":      dict(N=[20, 40, 80], pc=[0.6, 0.8, 0.9, 1.0], pm_mult=[0.5, 1.0, 2.0, 5.0], tour=[2, 3, 5], elite=[1, 2, 4]),
    "PSO":     dict(N=[20, 40, 80], w_min=[0.2, 0.4], c1=[1.5, 2.0, 2.5], c2=[1.5, 2.0, 2.5], vmax_frac=[0.1, 0.2, 0.5]),
    "ABC":     dict(N=[20, 40, 80], limit=[20, 50, 100, 200]),
    "MPA":     dict(N=[20, 40, 80], FADs=[0.1, 0.2, 0.3], P=[0.3, 0.5, 0.7]),
    "ECO":     dict(N=[20, 40, 80], H=[0.3, 0.5, 0.7], g1=[0.1, 0.2, 0.3], g2=[0.05, 0.1, 0.2]),
    "IECO":    dict(N=[20, 40, 80], H=[0.3, 0.5, 0.7], g1=[0.1, 0.2, 0.3], g2=[0.05, 0.1, 0.2], restart_frac=[0.5, 2 / 3, 0.8]),
    "AO-IECO": dict(N=[20, 40, 80], H=[0.3, 0.5, 0.7], g1=[0.1, 0.2, 0.3], g2=[0.05, 0.1, 0.2], restart_frac=[0.5, 2 / 3, 0.8],
                    k_stag=[5, 10, 20], obl_frac=[0.1, 0.3, 0.5], ls_every=[5, 10, 20]),
}


def run_with_params(alg, prob, params, seed, budget=BUDGET_FE):
    """Jalankan algoritma dengan dict parameter; T diturunkan dari anggaran: T = budget / N."""
    p = dict(params)
    N = int(p.pop("N", 40))
    T = max(1, budget // N)
    dec = p.pop("decoder", None)
    if alg == "Min-Min":
        return run_minmin(prob)
    if dec is None or dec == prob.decoder:
        return ALGORITHMS[alg](prob, N=N, T=T, seed=seed, **p)
    old = prob.decoder
    prob.decoder = dec                       # decoder alternatif (mis. random key) untuk uji representasi
    try:
        return ALGORITHMS[alg](prob, N=N, T=T, seed=seed, **p)
    finally:
        prob.decoder = old


def sample_configs(alg, n_configs, seed=0):
    """Konfigurasi bawaan + (n_configs-1) sampel acak unik dari ruang pencarian."""
    rng = np.random.default_rng(seed)
    space = SEARCH_SPACE[alg]
    keys = list(space)
    total = int(np.prod([len(space[k]) for k in keys]))
    out, seen = [dict(DEFAULT_PARAMS[alg])], {tuple(sorted(DEFAULT_PARAMS[alg].items()))}
    while len(out) < min(n_configs, total):
        c = {k: space[k][rng.integers(len(space[k]))] for k in keys}
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key); out.append(c)
    return out


def tune(alg, instances, n_configs=20, runs=5, seed=0, budget=BUDGET_FE, verbose=True):
    """
    Random search. Tiap konfigurasi dijalankan `runs` kali pada setiap instans tuning.
    Kriteria pemilihan: rata-rata fitness (sudah ternormalisasi terhadap Min-Min per instans).
    Instans tuning HARUS berbeda dari instans uji agar tidak terjadi kebocoran (overfitting).
    """
    import pandas as pd
    rows = []
    configs = sample_configs(alg, n_configs, seed)
    for ci, cfg in enumerate(configs):
        fs = []
        t0 = time.perf_counter()
        for ii, prob in enumerate(instances):
            for r in range(runs):
                fs.append(run_with_params(alg, prob, cfg, seed=50_000 + 1000 * ii + r, budget=budget)["best_f"])
        rows.append({"algorithm": alg, "config_id": ci, "is_default": ci == 0, **cfg,
                     "F_mean": float(np.mean(fs)), "F_median": float(np.median(fs)), "F_std": float(np.std(fs)),
                     "time_s": time.perf_counter() - t0})
        if verbose:
            print(f"  {alg:8s} konfigurasi {ci+1:2d}/{len(configs)}  F_mean={rows[-1]['F_mean']:.4f}"
                  + ("  (bawaan)" if ci == 0 else ""))
    df = pd.DataFrame(rows).sort_values("F_mean").reset_index(drop=True)
    best = {k: df.loc[0, k] for k in SEARCH_SPACE[alg]}
    best = {k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, np.floating) else v) for k, v in best.items()}
    return best, df



def friedman_holm(df, metric="fitness", block="blok", control=None, alpha=0.05):
    """
    Friedman antar-blok + post-hoc Holm terhadap algoritma kontrol (Demsar, 2006):
    z = (R_i - R_c) / sqrt(k(k+1) / (6N)).  Kontrol bawaan = peringkat terbaik.
    """
    import pandas as pd
    from scipy.stats import norm
    rk, stat, p = friedman_ranks(df, metric=metric, block=block)
    piv = df.pivot_table(index=block, columns="algorithm", values=metric, aggfunc="mean").dropna()
    k, Nb = piv.shape[1], piv.shape[0]
    R = rk["peringkat rata-rata"]
    control = control or R.idxmin()
    se = math.sqrt(k * (k + 1) / (6.0 * Nb))
    raw = {a: float(2 * (1 - norm.cdf(abs((R[a] - R[control]) / se)))) for a in R.index if a != control}
    adj = holm(raw)
    out = pd.DataFrame([{"algoritma": a, "peringkat": R[a], "z": (R[a] - R[control]) / se,
                         "p": raw[a], "p Holm": adj[a],
                         "berbeda dari kontrol": adj[a] < alpha} for a in raw]).sort_values("peringkat")
    return rk, stat, p, control, out


def win_tie_loss(df, target, metric="fitness", block_cols=("dataset", "scenario"), alpha=0.05):
    """Hitung menang/seri/kalah target per blok (rank-sum + Holm per blok)."""
    import pandas as pd
    res = {}
    for key, d in df.groupby(list(block_cols)):
        cmp = compare_to(d, target=target, metric=metric, alpha=alpha)
        for _, r in cmp.iterrows():
            w, t, l = res.get(r["pembanding"], (0, 0, 0))
            res[r["pembanding"]] = (w + (r["hasil"] == "+"), t + (r["hasil"] == "="), l + (r["hasil"] == "-"))
    return pd.DataFrame([{"pembanding": a, f"{target} menang": w, "seri": t, f"{target} kalah": l}
                         for a, (w, t, l) in res.items()])
