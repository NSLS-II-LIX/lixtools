import pylab as plt
import numpy as np
from sklearn.utils.extmath import randomized_svd
from sklearn.decomposition import NMF,MiniBatchNMF

from .common import make_map_from_overall_attr


def estimate_Nc(x, mm, Ni=20, offset=0.1, cutoff=0.01):
    """ use SVD to estimate the number of eigen vectors needed to describe the dataset
        cutoff specifies the relative value of the lowest eigen value to be included (default 1% of the first)
    """
    V,S,U = randomized_svd(mm.T, Ni)
    print("SVD diagonal elements: ", S)
    eig_vectors = V*S
    coefs = U

    N = len(S[S>=cutoff*S[0]])
    
    fig, axs = plt.subplots(1,2,figsize=(9,5), gridspec_kw={'width_ratios': [2, 1]})
    for i in range(N):
        axs[0].plot(x, eig_vectors[:,i]-i*offset)
    axs[1].semilogy(S, "ko")
    axs[1].semilogy(N-1, S[N-1], "r.")
    
    return eig_vectors[:N]


def get_evs(x, mms, N=5, max_iter=5000, offset=0.1, use_minibatch=False, **kwargs):
    """ can be for multiple samples/datasets
        mms contains the background-subtracted data
    """
    if use_minibatch:
        model = MiniBatchNMF(n_components=N, max_iter=max_iter, **kwargs)
    else:
        model = NMF(n_components=N, max_iter=max_iter, **kwargs)
    W = model.fit_transform(np.vstack(mms).T)
    eig_vectors = W
    coefs = model.components_
    N = model.n_components_
    print(f"NMF stopped after {model.n_iter_} iterations, err = {model.reconstruction_err_}")

    plt.figure(figsize=(6,5))
    for i in range(eig_vectors.shape[1]):
        plt.plot(x, eig_vectors[:,i]-i*offset)    
    
    return eig_vectors,coefs,model

def make_ev_maps(dts, x, eig_vectors, coefs, res=None, name='q', abs_cor=False, template_grp="int_saxs"):    
    """ create maps f'ev{j}_{name}' based on decomposition of data into the given eigen vectors 
        decomposition results already given as coefs 
        residue could be included be saved in the data file, as f'res_{name}'
    """
    sl = 0
    N = eig_vectors.shape[-1]
    maps = [f'ev{i}_{name}' for i in range(N)]
    if res is not None:
        maps += [f'res_{name}']
    
    for i in range(len(dts)):
        dt = dts[i]        
        dt.load_data(read_data_keys=["attrs"], quiet=True)
        
        """
        for sn in dt.samples:
            ll = len(dt.proc_data[sn]['attrs'][template_grp])   #'transmission'
            for j in range(N):
                dt.proc_data[sn]['attrs'][f'ev{j}_{name}'] = coefs[j,sl:sl+ll]
            dt.proc_data[sn]['attrs'][f'res_{name}'] = res[sl:sl+ll]
            sl += ll

        dt.make_map_from_attr(attr_names=[f'ev{i}_{name}' for i in range(N)], correct_for_transsmission=abs_cor)
        dt.make_map_from_attr(attr_names=[f'res_{name}'], correct_for_transsmission=abs_cor)
        """
        
        ll = dt.proc_data['overall']['maps'][template_grp].d.size
        for j in range(N):
            make_map_from_overall_attr(dt, coefs[j,sl:sl+ll], template_grp=template_grp, 
                                       map_name=f'ev{j}_{name}', correct_for_transsmission=abs_cor)
        if res is not None:
            make_map_from_overall_attr(dt, res[sl:sl+ll], template_grp=template_grp, 
                                       map_name=f'res_{name}', correct_for_transsmission=abs_cor)
        sl += ll
        
        if not 'attrs' in dt.proc_data['overall'].keys():
            dt.proc_data['overall']['attrs'] = {}
        dt.proc_data['overall']['attrs'][f'evs_{name}'] = eig_vectors
        dt.proc_data['overall']['attrs'][f'q_{name}'] = x
        dt.save_data(save_sns='overall', save_data_keys=['attrs'], save_sub_keys=[f'evs_{name}', f'q_{name}'], quiet=True)
        dt.save_data(save_sns='overall', save_data_keys=['maps'], save_sub_keys=maps, quiet=True)
        
def recombine(dt, coef, method="nmf"):
    """ coef should have the same dimension as dt.proc_data['overall']['attrs'][f'evs_{method}'].shape[1]
    """
    N = dt.proc_data['overall']['attrs'][f'evs_{method}'].shape[1]
    if len(coef)!=N:
        raise Exception(f"shape mismatch: {len(coef)} != {N}")
        
    return np.sum(coef*dt.proc_data['overall']['attrs'][f'evs_{method}'], axis=1)
    

class ComponentSeparator:
    def __init__(self, datasets, sc=1., qmask=None, datakey="Iq", subkey="subtracted"):
        """ datasets should be of the type h5xs_an
            each dataset should have the require data present, with the same qgrid
            use qmask to control which part of the scattering profile to be included in component separation
        """
        self.dts = datasets
        self.qgrid = datasets[0].get_h5_attr(f"overall/{datakey}/{subkey}", "qgrid")
        if qmask is None:
            qmask = [True for q in self.qgrid]
        self.qmask = qmask
        self.dk = datakey
        self.sk = subkey
        self.sc = sc
        self.data1d = self.get_data()
    
    def get_data(self):
        return np.vstack([(dt.proc_data['overall'][self.dk][self.sk]*self.sc)[:,self.qmask] for dt in self.dts])

    def change_qmask(self, qmask):
        """ update the data used for component separation
        """
        self.qmask = qmask
        self.data1d = self.get_data()
    
    def estimate_N(self, Ni=20, offset=0.1, cutoff=0.01):
        estimate_Nc(self.qgrid[self.qmask], self.get_data(), Ni=Ni, offset=offset, cutoff=cutoff)

    def get_evs(self, N, max_iter=5000, offset=0.1, use_minibatch=False, **kwargs):
        """ eig_vectors,coefs,model are returned
        """
        self.data1d[self.data1d<0] = 0
        self.evs,self.coefs,self.model = get_evs(self.qgrid[self.qmask], self.data1d, N=N, max_iter=max_iter, 
                                                 offset=offset, use_minibatch=use_minibatch, **kwargs)
        self.res = np.fabs(np.dot(self.evs, self.coefs).T-self.data1d)

    def show_overall_residue(self, thresh=1e-3):
        plt.figure()
        pp = np.sum(self.data1d, axis=1)
        rr = np.sqrt(np.sum(self.res**2, axis=1))
        idx = (pp>thresh)     # only plot data with significant intensity
        pp[idx] /= rr[idx]
        pp[~idx] = np.nan
        plt.plot(pp)

    def show_single_point_residue(self, i):
        qq = self.qgrid[self.qmask]
        plt.figure()
        plt.plot(qq, self.data1d[i])
        plt.plot(qq, self.res[i])
        plt.plot(qq, np.dot(self.evs, self.coefs[:,i]))
    
    def make_ev_maps(self, label, template_grp="int_saxs"):
        """ add a label to distinguish between different eigenvectors
        """
        self.dts[0].load_data("overall", ["maps"])
        res = np.sqrt(np.average(self.res*self.res, axis=-1))
        make_ev_maps(self.dts, self.qgrid[self.qmask], self.evs, self.coefs, res=res, 
                     name=label, abs_cor=False, template_grp=template_grp)
        
    def clustering_analysis(self):
        pass


# the functions below are written by Claude/OpenCode2
"""
MCR-ALS for isotropic scattering profiles, with an asymmetric curvature penalty
that suppresses sharp dips in the resolved components while leaving peaks alone.

    X (n_curves, n_q) ~= C (n_curves, N) @ S (N, n_q),  C >= 0, S >= 0

The components S are updated one at a time (HALS). Each update is the
unconstrained least-squares estimate of the component, passed through an
asymmetric Whittaker smoother:

    (I + lam * D^T W D) s = s_ls,   then s = max(s, 0)

D is the second-difference operator. W is 1 where the component curves upwards
(D s > 0, a dip or valley) and `peak_ratio` where it curves downwards (a peak),
so sharp dips are penalized strongly and sharp peaks only weakly. Each component
is normalized to max = 1 after every iteration, so `lam` does not depend on the
intensity scale. Roughly, lam^(1/4) is the width in q points over which dips get
filled in.

The penalty of component j is lam * |C_j|^2 * s_j^T D^T W D s_j, which does not depend on how the
product C_j s_j is split into scale and shape. Both the S and the C updates minimize this same
objective (the C update gets an extra ridge term), so it decreases at every iteration.
Fixed components (fixed=[...]) are skipped in the S update; in mcr_iso_v1.py they were updated
and then reset, so the components updated after them were fitted against a wrong profile.
mcr_iso_v1.py is the earlier version without the ridge term in the C update; there the
objective was not minimized consistently and the fit could drift upward after ~1000 iterations.

Works with numpy or cupy arrays (uses the array module of X).

Typical use with lixtools.mapping.comp:

    eig_vectors, coefs, model = get_evs(x, mm, N=4, init="nndsvd", ...)
    eig_vectors, coefs, info = get_evs_mcr(x, mm, eig_vectors, coefs, lam=1e3)
    make_ev_maps(dts, x, eig_vectors, coefs, name="mcr")
"""
import numpy as np


def _xp(a):
    try:
        import cupy as cp
        return cp.get_array_module(a)
    except ImportError:
        return np


def _d2_matrix(n, xp, dtype):
    D = xp.zeros((n - 2, n), dtype=dtype)
    i = xp.arange(n - 2)
    D[i, i] = 1
    D[i, i + 1] = -2
    D[i, i + 2] = 1
    return D


def dip_depth(S, k_max=3, ignore=None):
    """ largest dip in each component, as a fraction of the component maximum:
        max over q and k<=k_max of ((s[i-k]+s[i+k])/2 - s[i]) / max(s)
        S: (N, n_q); ignore: optional boolean (n_q,), True at q points to leave out
    """
    xp = _xp(S)
    S = S / xp.maximum(S.max(axis=1, keepdims=True), 1e-30)
    n = S.shape[1]
    depth = xp.zeros(S.shape[0], dtype=S.dtype)
    for k in range(1, k_max + 1):
        d = 0.5 * (S[:, :n - 2 * k] + S[:, 2 * k:]) - S[:, k:n - k]
        if ignore is not None:
            ig = xp.asarray(ignore)
            d = d[:, ~ig[k:n - k]]
        depth = xp.maximum(depth, d.max(axis=1))
    return depth


def _update_C(X, C, S, n_inner=1, ridge=None):
    """ coordinate update of the non-negative coefficients; ridge[j] adds ridge[j]*C_j^2 to the
        objective (the penalty of component j is proportional to |C_j|^2, see mcr_als)
    """
    xp = _xp(X)
    XS = X @ S.T
    SS = S @ S.T
    for _ in range(n_inner):
        for j in range(S.shape[0]):
            rj = 0.0 if ridge is None else float(ridge[j])
            if SS[j, j] + rj <= 0:
                continue
            C[:, j] = xp.maximum((XS[:, j] - C @ SS[:, j] + SS[j, j] * C[:, j]) / (SS[j, j] + rj), 0)
    return C


def _penalties(S, D, peak_ratio, qw):
    """ s^T D^T W D s for every component, with the same weights W as the S update """
    xp = _xp(S)
    d2 = S @ D.T
    w = xp.where(d2 > 0, 1.0, peak_ratio)
    if qw is not None:
        w = w * qw[None, 1:-1]
    return (w * d2 * d2).sum(axis=1)


def window_weights(x, centers, halfwidth=0.05, taper=0.02):
    """ penalty weight along q: 1 everywhere, 0 within +-halfwidth of each center,
        rising linearly back to 1 over `taper` (so real narrow peaks are not smoothed)
    """
    x = np.asarray(x)
    w = np.ones(len(x))
    for c in np.atleast_1d(centers):
        dist = np.abs(x - c)
        w = np.minimum(w, np.clip((dist - halfwidth) / taper, 0, 1))
    return w


def _update_S(X, C, S, DtD_parts, lam, peak_ratio, qw=None, fixed=()):
    xp = _xp(X)
    D, I = DtD_parts
    XtC = X.T @ C
    CC = C.T @ C
    for j in range(S.shape[0]):
        if CC[j, j] <= 0 or j in fixed:
            continue
        s_ls = S[j] + (XtC[:, j] - S.T @ CC[:, j]) / CC[j, j]
        if lam > 0:
            w = xp.where(D @ S[j] > 0, 1.0, peak_ratio)
            if qw is not None:
                w = w * qw[1:-1]
            A = I + lam * (D.T * w) @ D
            s = xp.linalg.solve(A, s_ls)
        else:
            s = s_ls
        S[j] = xp.maximum(s, 0)
    return S


def mcr_als(X, S0, C0=None, lam=1e3, peak_ratio=0.01, max_iter=2000, tol=1e-7,
            fixed=None, q_weight=None, verbose=True):
    """
    X:   (n_curves, n_q) data, numpy or cupy
    S0:  (N, n_q) initial components, e.g. NMF eig_vectors.T
    C0:  (n_curves, N) initial coefficients (optional, else from S0)
    lam: strength of the dip penalty (0 gives plain HALS NMF)
    peak_ratio: relative penalty for downward curvature (peaks)
    fixed: list of component indices whose profile is kept as given (e.g. a
           measured background)
    q_weight: (n_q,) multiplier of the penalty along q, e.g. from window_weights(),
           to leave known sharp peaks unpenalized

    returns C (n_curves, N), S (N, n_q), info dict
    """
    xp = _xp(X)
    X = xp.asarray(X, dtype=xp.float64)
    S = xp.array(S0, dtype=xp.float64)
    N, n_q = S.shape
    fixed = set(fixed or [])

    sc = xp.maximum(S.max(axis=1, keepdims=True), 1e-30)
    S /= sc
    if C0 is None:
        C = xp.maximum(X @ xp.linalg.pinv(S), 0)
        C = _update_C(X, C, S, n_inner=20)
    else:
        C = xp.array(C0, dtype=xp.float64) * sc.T

    D = _d2_matrix(n_q, xp, xp.float64)
    I = xp.eye(n_q, dtype=xp.float64)
    xnorm2 = float((X * X).sum())
    qw = None if q_weight is None else xp.asarray(q_weight, dtype=xp.float64)

    free = xp.asarray([j not in fixed for j in range(N)], dtype=xp.float64)

    def ridge_of(S):
        return lam * free * _penalties(S, D, peak_ratio, qw)

    def objective(C, S):
        R = X - C @ S
        return float((R * R).sum() + (ridge_of(S) * (C * C).sum(axis=0)).sum())

    F_prev = np.inf
    for it in range(max_iter):
        C = _update_C(X, C, S, ridge=ridge_of(S))
        S = _update_S(X, C, S.copy(), (D, I), lam, peak_ratio, qw, fixed)
        sc = xp.maximum(S.max(axis=1, keepdims=True), 1e-30)
        S /= sc
        C *= sc.T

        if it % 10 == 0 or it == max_iter - 1:
            F = objective(C, S)
            if verbose and it % 200 == 0:
                R = X - C @ S
                print(f"iter {it:5d}  LOF = {100 * float(xp.sqrt((R * R).sum() / xnorm2)):.4f}%  "
                      f"objective/|X|^2 = {F / xnorm2:.6f}")
            if abs(F_prev - F) < tol * F:
                break
            F_prev = F

    C = _update_C(X, C, S, n_inner=20, ridge=ridge_of(S))
    R = X - C @ S
    lof = float(xp.sqrt((R * R).sum() / xnorm2))
    info = {"n_iter": it + 1, "lof": lof, "dip_depth": dip_depth(S), "objective": objective(C, S) / xnorm2}
    if verbose:
        dd = info["dip_depth"]
        dd = dd.get() if hasattr(dd, "get") else dd
        print(f"MCR stopped after {it + 1} iterations, LOF = {100 * lof:.4f}%, "
              f"dip depth = {np.round(100 * dd, 2)}%")
    return C, S, info


def mcr_coefs(X, S, n_iter=50):
    """ non-negative coefficients for new data (e.g. all rotations) given fixed components S (N, n_q) """
    xp = _xp(X)
    X = xp.asarray(X, dtype=xp.float64)
    S = xp.asarray(S, dtype=xp.float64)
    C = xp.maximum(X @ xp.linalg.pinv(S), 0)
    return _update_C(X, C, S, n_inner=n_iter)


def get_evs_mcr(x, mms, eig_vectors, coefs=None, lam=1e3, peak_ratio=0.01,
                max_iter=2000, offset=0.3, plot=True, **kwargs):
    """ drop-in follow-up to lixtools.mapping.comp.get_evs:
        takes and returns eig_vectors (n_q, N) and coefs (N, n_curves) in the same layout,
        so the result can go straight into make_ev_maps
    """
    X = np.vstack(mms)
    C0 = None if coefs is None else coefs.T
    C, S, info = mcr_als(X, eig_vectors.T, C0=C0, lam=lam, peak_ratio=peak_ratio,
                         max_iter=max_iter, **kwargs)
    if plot:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 5))
        for i in range(S.shape[0]):
            plt.plot(x, S[i] - i * offset)
    return S.T, C.T, info



"""
Endmember identification from remote sensing, applied to scattering curves.

VCA, Vertex Component Analysis (Nascimento & Bioucas-Dias, IEEE TGRS 43, 898 (2005)).
The data are projected onto the N-dimensional signal subspace (SVD), then scaled
"projectively" so every curve has unit projection on the mean direction. That removes
the overall scale of each curve (sample mass/thickness), so only the shape decides
which curves are extreme. Endmembers are found one at a time as the curve that lies
furthest along a random direction orthogonal to the endmembers found so far.
The endmembers are measured curves (pure-pixel assumption).
"""

def vca(X, N, seed=None, snr_high=True):
    """
    X: (n_curves, n_q), non-negative
    returns indices (N,) of the curves chosen as endmembers, and their profiles (N, n_q)
    """
    rng = np.random.default_rng(seed)
    R = np.asarray(X, dtype=np.float64).T            # (L, Np), remote-sensing layout
    L, Np = R.shape

    if snr_high:
        U = np.linalg.svd(R @ R.T / Np)[0][:, :N]
        x = U.T @ R                                  # (N, Np)
        u = x.mean(axis=1)
        y = x / (u @ x)[None, :]                     # projective projection
    else:
        rm = R.mean(axis=1, keepdims=True)
        U = np.linalg.svd((R - rm) @ (R - rm).T / Np)[0][:, :N - 1]
        x = U.T @ (R - rm)
        c = np.sqrt((x ** 2).sum(axis=0)).max()
        y = np.vstack([x, c * np.ones(Np)])

    A = np.zeros((N, N))
    A[-1, 0] = 1
    idx = np.zeros(N, dtype=int)
    for i in range(N):
        w = rng.standard_normal(N)
        f = w - A @ np.linalg.pinv(A) @ w
        f /= np.linalg.norm(f)
        v = f @ y
        idx[i] = np.argmax(np.abs(v))
        A[:, i] = y[:, idx[i]]
    return idx, np.asarray(X)[idx]


def vca_robust(X, N, n_runs=50, seed=0, k_avg=1):
    """ run VCA many times; return how often each curve is selected (dict index -> count)
        and the most frequent set of N curves
    """
    from collections import Counter
    rng = np.random.default_rng(seed)
    cnt = Counter()
    sets = Counter()
    for _ in range(n_runs):
        idx, _ = vca(X, N, seed=rng.integers(1 << 31))
        cnt.update(idx.tolist())
        sets[tuple(sorted(idx.tolist()))] += 1
    return cnt, sets


"""
perform NNLS with a small number (<8) of components 
faster than LinearRegression from scikit-learn
"""
def nnls_small(A, Y):
    K, n = A.shape[1], Y.shape[1]
    G, B = A.T @ A, A.T @ Y
    yy = np.einsum('ij,ij->j', Y, Y)
    best_c, best_r = np.zeros((K, n)), yy.copy()
    for m in range(1, 2**K):
        S = [k for k in range(K) if (m >> k) & 1]
        cS = np.linalg.solve(G[np.ix_(S, S)], B[S])
        r = yy - np.einsum('ij,ij->j', cS, B[S])
        upd = np.all(cS >= 0, axis=0) & (r < best_r)
        best_r[upd] = r[upd]
        best_c[:, upd] = 0
        for i, k in enumerate(S):
            best_c[k, upd] = cS[i, upd]
    return best_c, np.sqrt(np.clip(best_r, 0, None) / A.shape[0])

