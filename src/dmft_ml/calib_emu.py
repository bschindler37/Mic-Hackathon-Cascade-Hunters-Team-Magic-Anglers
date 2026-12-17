"""CalibMatcher extended with emulator-based continuous (theta, eps) refinement ('refine_w').

Promoted from scripts/eval_loo.py; CalibMatcher itself is unchanged. refine_w: for each w0/w1 value take its best bank
candidate, refine (theta, eps) continuously with emulated cascades (nuisances re-fitted), and let the best refined
score win. No truth is used.
"""

import numpy as np
from cascade_hunters._pseudoexp import broaden
from scipy.ndimage import gaussian_filter1d

import dmft_ml  # noqa: F401
from dmft_ml.calib_match import NAMES, SMOOTH, CalibMatcher
from dmft_ml.emulator import AutoEmulator, load_bank


class EmuMatcher(CalibMatcher):
    """CalibMatcher that can build bank entries from emulated cascades (defaults unchanged)."""

    def variants_of(self, em):
        """Bank variants (as in CalibMatcher._build) for an EmulatedCascade with full nu range -4..4 step 0.1."""
        c = self.cfg
        sel = np.abs(em.w) <= 90
        w = em.w[sel]
        dw = float(w[1] - w[0])
        nug = np.round(np.arange(-4, 4.0001, 0.1), 3)
        near = np.abs(nug[:, None] - em.nu[None, :]).argmin(1)
        out = []
        for rc in c.r_cf:
            L = em.Af + rc * em.Ac
            Lb = broaden(L, em.w, c.T_exp, c.V_mod, c.sigma_E)[:, sel][near]
            Lb = gaussian_filter1d(Lb, SMOOTH / dw, axis=1, mode="nearest")
            out.append((np.ascontiguousarray(Lb), -4.0, 0.1, float(w[0]), dw))
        return out

    def with_candidate(self, em, row):
        """A shallow copy view: this matcher's bank plus one emulated candidate."""
        m = EmuMatcher.__new__(EmuMatcher)
        m.cfg = self.cfg
        m.index = self.index + [row]
        m.bank = self.bank + [self.variants_of(em)]
        return m

    def refine_theta_eps(
        self, emulator, out, didv, bias, gate, steps=((0.01, 0.5), (0.005, 0.25)), lim=(0.04, 2.0)
    ):
        """Pattern search in (theta, eps) with emulated candidates, nuisances re-fitted per candidate (w0/w1 fixed)."""
        Vs, g, X = self.prep_obs(didv, bias, gate)
        Xc = np.ascontiguousarray(X - X.mean())
        xn = float(np.linalg.norm(Xc))
        buf = np.empty(X.shape)
        p0 = np.array(list(out["nuisance"].values()))
        w0w1 = out["w0w1"]
        cache = {}

        def score(th, ep):
            key = (round(th, 4), round(ep, 3))
            if key not in cache:
                em = emulator.predict(th, ep, w0w1, full_nu=True)
                self.bank.append(self.variants_of(em))
                try:
                    cache[key] = self._refine(
                        len(self.bank) - 1, 0, p0, Vs, g, Xc, xn, buf, iters=3
                    )[0]
                finally:
                    self.bank.pop()
            return cache[key]

        th, ep = out["theta"], out["eps"]
        th_c, ep_c = th, ep
        best = score(th, ep)
        for dth, dep in steps:
            moved = True
            while moved:
                moved = False
                for a, b in ((dth, 0), (-dth, 0), (0, dep), (0, -dep)):
                    t2, e2 = th + a, ep + b
                    if abs(t2 - th_c) > lim[0] + 1e-9 or abs(e2 - ep_c) > lim[1] + 1e-9:
                        continue
                    s = score(t2, e2)
                    if s > best + 1e-9:
                        best, th, ep, moved = s, t2, e2, True
        return th, ep, best

    def fit_all(self, didv, bias, gate):
        """Cached wrapper so that predict() and diagnostics share one fit."""
        out = super().fit_all(didv, bias, gate)
        self.last_fit = out
        return out

    def predict_refine_w(self, emulator, didv, bias, gate):
        """Return (loo-style CalibMatcher prediction, refine_w prediction, diagnostics)."""
        base = self.predict(didv, bias, gate)
        res_fit, _ = self.last_fit
        best_w = {}
        for i, (sc, p, _v) in res_fit.items():
            w_i = self.index[i]["w0w1"]
            if w_i not in best_w or sc > best_w[w_i][0]:
                best_w[w_i] = (sc, p, self.index[i])
        cands = []
        for w_i, (sc, p, row) in best_w.items():
            st = {
                "theta": row["theta"],
                "eps": row["eps"],
                "w0w1": w_i,
                "nuisance": dict(zip(NAMES, p, strict=True)),
            }
            th, ep, s_ = self.refine_theta_eps(emulator, st, didv, bias, gate)
            cands.append((s_, th, ep, w_i))
        s_, th, ep, w_i = max(cands)
        ref = {**base, "theta": th, "eps": ep, "w0w1": w_i, "score": s_}
        return base, ref, {"bank_scores": {self.index[i]["name"]: r[0] for i, r in res_fit.items()}}


def make_emulator():
    return AutoEmulator(method="gp", combine="pixel").fit(bank=load_bank())
