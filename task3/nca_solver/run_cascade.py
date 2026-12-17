"""DMFT + xca (NCA / OCA) cascade of the THF model with optional heterostrain: Matsubara loop, continuation, A(w).

IPT_PARAMS=params/<node>.json PYTHONPATH=src:external/tbg-ipt/src python task3/nca_solver/run_cascade.py --order 1 \
    --strain 0.2 --conserved valley --T 11.6 --tol-sig 0.02 --maxit 150 --start -4 --stop 4 --step 0.1 --dir runs/<node>_s0.2

Needs the TRIQS environment (triqs_xca). One npz per filling in --dir (resumable: converged points are skipped,
each point is seeded from the nearest finished filling in the directory). ``--spectra-only`` redoes the continuation.
Slurm arrays: give each task its own [--start, --stop] chunk and the same --dir.

Sector switch (--conserved): 'flavours' = 256 scalar sectors, exact without strain, drops the intra-valley
off-diagonal hybridisation with strain; 'valley' = 81 sectors (blocks up to 4 x 4), exact with strain.
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dmft_ml.dmft import continuation as C
from dmft_ml.dmft import dmft_xca as D
from dmft_ml.dmft import thf_strain as S


def build_model(strain_percent, relax=True, velocity_mode="ha"):
    import thf

    strain = None
    if strain_percent > 0:
        strain = S.with_strain(strain_percent, relax=relax, velocity_mode=velocity_mode)
    name = f"thf-strain{strain_percent:g}-{'relax-' + velocity_mode if relax else 'norelax'}"
    return D.Model(
        S.hk,
        S.kmesh,
        lambda dm, terms=("lmf",): S.mean_field(dm, terms),
        U=float(thf.U),
        name=name if strain is not None else "thf-unstrained",
        strain=strain,
        meta={"params_file": thf.PARAMS_FILE},
    )


def continue_sigma(wn, sigma_iw, w, eta, noise):
    """Real-axis Sigma_f (nw, 4, 4). Works in the eigenbasis of the static part; if Sigma is diagonal there (always
    without strain and in 'flavours' mode) each distinct diagonal element is continued as a scalar, otherwise the
    hermitian matrix continuation by polarisation is used. Returns (sigma_real, info)."""
    s_inf = 0.5 * (sigma_iw[-1] + sigma_iw[-1].conj().T)
    _, V = np.linalg.eigh(s_inf)
    rot = np.einsum("ia,wij,jb->wab", V.conj(), sigma_iw, V)
    diag = np.einsum("wii->wi", rot)
    off = float(np.max(np.abs(rot - np.einsum("wi,ij->wij", diag, np.eye(4)))))
    info = {"offdiag_max": off}
    if off < 1e-4 * max(1.0, float(np.max(np.abs(diag.imag)))):
        out = np.zeros((len(w), 4, 4), complex)
        done = []
        for a in range(4):
            for b, pe in done:
                if np.max(np.abs(diag[:, a] - diag[:, b])) < 1e-7:
                    out[:, a, a] = out[:, b, b]
                    break
            else:
                pe = C.continue_smooth(wn, diag[:, a], noise=noise)
                out[:, a, a] = pe.real_axis(w, eta)
                done.append((a, pe))
                info[f"residual_{a}"] = float(pe.info.get("residual", np.nan))
        info["mode"] = f"diagonal ({len(done)} distinct)"
        return np.einsum("ia,wab,jb->wij", V, out, V.conj()), info
    pe = C.continue_smooth(wn, sigma_iw, noise=noise)
    info["mode"] = "matrix"
    info["min_eig"] = float(pe.info.get("min_eig", np.nan))
    return np.asarray(pe.real_axis(w, eta)), info


def spectra(res, model, w, eta, noise, nk, eta_lat, eta_g=0.25):
    # eta broadens the poles of Sigma (the pole expansion is singular at eta = 0); the lattice gets a small eta
    sig, info = continue_sigma(res["wn"], res["sigma_imp_iw"], w, eta, noise)
    m = SimpleNamespace(
        hk=lambda ks: model.hk(ks, model.strain), kmesh=lambda n: model.kmesh(n, model.strain)
    )
    import thf

    kt = 2 * S.K_GRAPHENE * np.sin(thf.THETA / 2 * np.pi / 180)
    K = np.array([[kt * np.sqrt(3) / 2, kt / 2]])
    if model.strain is not None and model.strain.map_k:
        K = S.strain_map(K, model.strain)
    pts = {"K": tuple(K[0])}
    sp = C.spectral_from_sigma(sig, m, res["mu"], res["H_mf"], w, eta_lat, n_k=nk, k_points=pts)
    # second, more robust route to the local spectra: continue the diagonal of G_loc(i w) itself (positive, smooth),
    # which avoids the poles of Sigma between the Hubbard bands. A_tot_g is the one compared with CT-HYB.
    g = res["gloc_diag"]
    ggrid = C.smooth_grid(w_in=float(np.max(np.abs(w))), h_in=0.5)  # fine nodes over the whole output window
    Ag, done = np.zeros((len(w), 12)), []
    for i in range(12):
        for j in done:
            if np.max(np.abs(g[:, i] - g[:, j])) < 1e-9:
                Ag[:, i] = Ag[:, j]
                break
        else:
            pe = C.continue_smooth_auto(res["wn"], g[:, i], static=0.0, grid=ggrid)
            Ag[:, i] = pe.spectral(w, eta_g)
            info[f"g_noise_{i}"] = pe.info["noise"]
            done.append(i)
    return dict(
        w=w,
        A_f_g=Ag[:, 8:].mean(1),
        A_c_g=Ag[:, :8].mean(1),
        A_tot_g=Ag.sum(1),
        A_f=sp["A_f"],
        A_c=sp["A_c"],
        A_tot=sp["A_tot"],
        A_G=sp["A_k"]["Gamma"]["tot"],
        A_K=sp["A_k"]["K"]["tot"],
        sigma_real=sig,
        cont_info=json.dumps(info),
    )


def nearest_seed(outdir, nu, nw):
    best = None
    for p in Path(outdir).glob("nu_*.npz"):
        if p.name.endswith(".tmp.npz"):
            continue
        try:
            d = D.load_point(p)
        except Exception:
            continue
        if not d["converged"] or d["sigma_iw"].shape[0] != nw:
            continue
        dist = abs(float(d["nu_target"]) - nu)
        if best is None or dist < best[0]:
            best = (dist, d)
    if best is None or best[0] > 0.6:
        return None
    d = best[1]
    return dict(sigma_iw=d["sigma_iw"], dm=d["dm"], mu=float(d["mu"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strain", type=float, default=0.0, help="heterostrain in percent (0.15 as in Crippa et al.)")
    ap.add_argument("--no-relax", action="store_true")
    ap.add_argument("--velocity-mode", default="ha")
    ap.add_argument("--T", type=float, default=11.6)
    ap.add_argument("--order", type=int, default=1, help="1 = NCA, 2 = OCA")
    ap.add_argument("--conserved", default="flavours")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--stop", type=float, default=4.0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--nus", default=None, help="comma separated fillings; overrides start/stop/step")
    ap.add_argument("--nk", type=int, default=6)
    ap.add_argument("--nw", type=int, default=120)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--maxit", type=int, default=60)
    ap.add_argument("--anderson", type=int, default=3, help="Anderson depth; 0 = linear mixing")
    ap.add_argument("--tol-sig", type=float, default=3e-3)
    ap.add_argument("--tol-dm", type=float, default=1e-5)
    ap.add_argument("--solver-opt", action="append", default=[], help="key=value for XcaOptions (json value)")
    ap.add_argument("--wmax", type=float, default=150.0)
    ap.add_argument("--dw", type=float, default=0.5)
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--eta-lat", type=float, default=1.0, help="broadening of the lattice k sum (meV)")
    ap.add_argument("--nk-spec", type=int, default=24, help="k mesh parameter for the spectra (24: 1801 points)")
    ap.add_argument("--eta-g", type=float, default=0.25, help="Lorentzian half width (meV) on the continued G_loc spectra")
    ap.add_argument("--noise", type=float, default=1e-6)
    ap.add_argument("--spectra-only", action="store_true")
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()

    # under mpirun every rank runs the same loop (xca parallelises its diagram loops over ranks); only rank 0 writes
    rank = 0
    try:
        from mpi4py import MPI

        rank = MPI.COMM_WORLD.Get_rank()
    except ImportError:
        pass
    log = print if rank == 0 else (lambda *x, **k: None)
    model = build_model(a.strain, not a.no_relax, a.velocity_mode)
    opts = {k: json.loads(v) for k, v in (s.split("=", 1) for s in a.solver_opt)}
    opts["conserved"] = a.conserved
    w = np.arange(-a.wmax, a.wmax + 1e-9, a.dw)
    if a.nus:
        nus = np.array([float(x) for x in a.nus.split(",")])
    else:
        nus = np.round(np.arange(a.start, a.stop + np.sign(a.step) * 1e-9, a.step), 6)
    solver = None
    for nu in nus:
        path = D.point_path(a.dir, nu)
        spath = Path(str(path).replace(".npz", ".spec.npz"))
        res = None
        if path.exists():
            try:
                res = D.load_point(path)
            except Exception:
                res = None
        ok = res is not None and res["converged"] and res["meta"]["order"] == a.order
        if not ok and not a.spectra_only:
            if solver is None:
                from dmft_ml.dmft.xca_impurity import make_solver  # needs TRIQS

                solver = make_solver(**opts)
            seed = nearest_seed(a.dir, nu, a.nw)
            log(f"nu {nu:+.3f}: solving ({'seeded' if seed else 'cold start'})", flush=True)
            t0 = time.time()
            res = D.solve_point(
                nu, model, solver, T=a.T, nk=a.nk, nw=a.nw, order=a.order, mix=a.mix, maxit=a.maxit,
                tol_sig=a.tol_sig, tol_dm=a.tol_dm, seed=seed, anderson=a.anderson, verbose=rank == 0, solver_name=f"xca-{a.conserved}",
            )  # fmt: skip
            if rank != 0:
                continue
            D.save_point(path, res)
            print(
                f"nu {nu:+.3f}: {'converged' if res['converged'] else 'NOT converged'} in {len(res['hist'])} it, "
                f"{time.time() - t0:.0f} s, nu_lat {res['nu']:.5f} mu {res['mu']:.3f}",
                flush=True,
            )
            res = D.load_point(path)
            ok = res["converged"]
        elif ok:
            print(f"nu {nu:+.3f}: finished, skipped", flush=True)
        if res is None or rank != 0:
            continue
        if not spath.exists() or a.spectra_only or not ok:
            t0 = time.time()
            sp = spectra(res, model, w, a.eta, a.noise, a.nk_spec, a.eta_lat, a.eta_g)
            np.savez_compressed(spath, nu=res["nu_target"], converged=res["converged"], **sp)
            print(f"nu {nu:+.3f}: spectra in {time.time() - t0:.0f} s, {sp['cont_info']}", flush=True)


if __name__ == "__main__":
    main()
