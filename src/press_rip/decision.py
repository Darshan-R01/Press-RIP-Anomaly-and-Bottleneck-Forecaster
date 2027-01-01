"""Workflow decision engine: anomaly evidence -> prepress / DFE / press action."""
from __future__ import annotations

import numpy as np
import pandas as pd

from press_rip.baseline import RES_COLS

PRESS_CH = {"p_c_res": "Cyan", "p_m_res": "Magenta", "p_y_res": "Yellow", "p_k_res": "Black"}
EXPECTED_CATEGORY = {"rip_bottleneck": {"rip"}, "magenta_head_fault": {"nozzle"}, "delta_e_drift": {"icc"}}


class DecisionEngine:
    """Strength of evidence per residual channel: max(|z| / z_strong, CUSUM / h).

    A channel with strength >= 1 is a 'dominant' deviation. A strongly deviating
    channel pressure is treated as the root cause ahead of delta_e (a failing
    nozzle also raises delta_e), so it outranks delta_e_res.
    """

    def __init__(self, z_strong: float, cusum_h: float, high_ink_thr: float, heavy_pages_thr: float):
        self.zs, self.h, self.ink_thr, self.pages_thr = z_strong, cusum_h, high_ink_thr, heavy_pages_thr

    def _cat_msg(self, k, zk, r, high_ink, heavy):
        col = RES_COLS[k]
        if col in PRESS_CH:
            return "nozzle", (f"{PRESS_CH[col]} channel suspect ({col} z={zk:+.1f}, nozzle_health="
                              f"{r.nozzle_health:.2f}): nozzle check & purge; swap head if the pressure residual persists")
        if col == "delta_e_res":
            m = (f"ICC recalibration / re-profiling for {r.substrate_type} (delta_e={r.delta_e:.2f}, z={zk:+.1f})")
            return "icc", m + ("; high-ink job - review ink limit / TAC cap" if high_ink else "")
        if zk < -self.zs:
            return "none", "RIP faster than baseline - informational"
        if high_ink or heavy:
            return "rip", (f"RIP bottleneck (rip_time z={zk:+.1f}): batch splitting / pre-RIP - split the job into "
                           "smaller batches and pre-RIP heavy pages before the press slot")
        return "rip", (f"RIP bottleneck (rip_time z={zk:+.1f}): reschedule behind light jobs and cap press speed "
                       "to RIP throughput")

    def recommend(self, df, z, cs, alert, watch, q_flag, q_forecast) -> pd.DataFrame:
        n = len(df)
        cat = np.array(["none"] * n, dtype=object)
        txt = np.array(["No action - continue monitoring"] * n, dtype=object)
        dom = np.array(["-"] * n, dtype=object)
        sev = np.array(["-"] * n, dtype=object)
        cat[watch] = "watch"
        txt[watch] = "Isolated / unconfirmed deviation - watchlist, re-check on the next jobs"
        sev[watch] = "low"
        rows = df.reset_index(drop=True)
        for i in np.where(alert)[0]:
            r = rows.iloc[i]
            s = np.maximum(np.abs(z[i]) / self.zs, cs[i] / self.h)
            order = [int(k) for k in np.argsort(-s)]
            press = [k for k in order if RES_COLS[k] in PRESS_CH and s[k] >= 1]
            top = press[0] if press else order[0]
            high_ink, heavy = r.est_ink_ml >= self.ink_thr, r.pages >= self.pages_thr
            queue_msg = (f"Speed capping / rescheduling: queue_delay {r.queue_delay:.0f}s vs forecast "
                         f"{q_forecast[i]:.0f}s - cap press speed and re-sequence heavy jobs")
            if s[top] >= 1:
                c, t = self._cat_msg(top, z[i][top], r, high_ink, heavy)
                dom[i] = RES_COLS[top]
                if q_flag[i] and c not in ("rip", "queue"):
                    t += " | " + queue_msg
                for k in order:
                    if k == top or s[k] < 1:
                        continue
                    c2, t2 = self._cat_msg(k, z[i][k], r, high_ink, heavy)
                    if c2 in ("none", c):
                        continue
                    t += (" | after purge re-check delta_e; re-profile ICC only if still out of tolerance"
                          if (c == "nozzle" and c2 == "icc") else " | also: " + t2)
                    break
                cat[i], txt[i] = c, t
                sev[i] = "high" if s[top] >= 2 else "medium"
            elif q_flag[i]:
                cat[i], txt[i], dom[i], sev[i] = "queue", queue_msg, "queue_delay", "medium"
            else:
                cat[i], sev[i] = "investigate", "low"
                txt[i] = "Persistent multivariate alert without a dominant channel - inspect press and RIP logs"
        return pd.DataFrame({"action_category": cat, "dominant_signal": dom,
                             "severity": sev, "recommendation": txt})
