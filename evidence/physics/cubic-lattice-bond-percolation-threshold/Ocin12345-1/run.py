# Based on laurilehtinen, https://github.com/lefttosolve2/open-math-agents/pull/234755
import gc
import json
import sys
import time
from fractions import Fraction
import numpy as np

DX = np.array([1, -1, 0, 0, 0, 0], dtype=np.int8)

DY = np.array([0, 0, 1, -1, 0, 0], dtype=np.int8)

DZ = np.array([0, 0, 0, 0, 1, -1], dtype=np.int8)

OPP = np.array([1, 0, 3, 2, 5, 4], dtype=np.uint8)

DX_T = (1, -1, 0, 0, 0, 0)

DY_T = (0, 0, 1, -1, 0, 0)

DZ_T = (0, 0, 0, 0, 1, -1)

SCALE_SHIFT = 28

SCALE_B = 1 << SCALE_SHIFT

def log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def ceil_scale(frac):
    """Exact integer ceil(frac * SCALE_B)."""
    assert frac >= 0
    return (frac.numerator * SCALE_B + frac.denominator - 1) // frac.denominator


def exact_sqrt_ceil(q_frac, den=1000000000):
    """Return the least multiple of 1/den whose square is at least q_frac."""
    # Binary search in exact Python integers
    lo, hi = 0, den
    q_num, q_den = q_frac.numerator, q_frac.denominator
    den_sq = den ** 2
    while lo < hi:
        mid = (lo + hi) // 2
        if mid * mid * q_den >= q_num * den_sq:
            hi = mid
        else:
            lo = mid + 1
    r = Fraction(lo, den)
    assert r ** 2 >= q_frac
    return r


def star_ratio_upper_frac(p_frac, n_old, def_t_mask, adj_tuple, r_min_frac):
    if def_t_mask == 0:
        return Fraction(1)
    q_frac = Fraction(1) - p_frac
    p_pows = [p_frac ** k for k in range(n_old + 1)]
    q_pows = [q_frac ** k for k in range(n_old + 1)]
    z_all = Fraction(0)
    z_zero = Fraction(0)
    for mask in range(1 << n_old):
        ok = True
        tmp = mask
        while tmp:
            b = tmp & -tmp
            u = b.bit_length() - 1
            if adj_tuple[u] & mask:
                ok = False
                break
            tmp ^= b
        if not ok:
            continue
        k = mask.bit_count()
        w = p_pows[k] * q_pows[n_old - k]
        z_all += w
        if (mask & def_t_mask) == 0:
            z_zero += w
    val = q_frac + p_frac * (z_zero / z_all)
    return val if val >= r_min_frac else r_min_frac


def tb_scalar_full(dirs, s, d1, d2):
    """
    Exact O_h-equivariant full-prefix tie-break:
      Priority 1: destination NOT adjacent to v_{s-2} (requires s >= 2).
      Priority 2: least-recently-used axis in the full prefix from the origin
                  (any axis seen in dirs[:s] strictly precedes any axis not seen in dirs[:s]).
    Returns +1 if d2 definitely beats d1, -1 if d1 definitely beats d2, 0 if unknown.
    """
    if s < 2:
        return 0
    p2, p1 = dirs[s - 2], dirs[s - 1]
    a1 = 1 if (p2 >> 1) != (p1 >> 1) and d1 == (p2 ^ 1) else 0
    a2 = 1 if (p2 >> 1) != (p1 >> 1) and d2 == (p2 ^ 1) else 0
    if a1 != a2:
        return 1 if a2 < a1 else -1
    ax1, ax2 = d1 >> 1, d2 >> 1
    l1 = l2 = 99
    for idx in range(1, s + 1):
        ax = dirs[s - idx] >> 1
        if ax == ax1 and l1 == 99:
            l1 = idx
        if ax == ax2 and l2 == 99:
            l2 = idx
        if l1 < 99 and l2 < 99:
            break
    if l1 < 99 and l2 < 99:
        return 1 if l2 > l1 else -1
    if l1 < 99 and l2 == 99:
        return 1
    if l2 < 99 and l1 == 99:
        return -1
    return 0


def pair_scalar(dirs, s, t, M_span):
    gap = t - s
    if gap > M_span:
        return -1
    if gap >= 4:
        return 1
    if gap == 2:
        d1, d2 = dirs[s], dirs[s + 1]
        if (d1 >> 1) == (d2 >> 1):
            return -1
        return tb_scalar_full(dirs, s, d1, d2)
    return -1


def vec_canon_pack(D, L):
    N, _ = D.shape
    ax_map = np.full((N, 3), 255, dtype=np.uint8)
    sg_flip = np.zeros((N, 3), dtype=np.uint8)
    nxt_ax = np.zeros(N, dtype=np.uint8)
    codes = L.astype(np.uint64) << np.uint64(54)
    row_idx = np.arange(N, dtype=np.int32)
    maxL = int(L.max()) if N > 0 else 0
    for j in range(maxL):
        active = j < L
        dj = D[:, j]
        ax = dj >> 1
        sg = dj & 1
        cur_m = ax_map[row_idx, ax]
        is_new = active & (cur_m == 255)
        if np.any(is_new):
            ni = row_idx[is_new]
            nax = ax[is_new]
            ax_map[ni, nax] = nxt_ax[ni]
            sg_flip[ni, nax] = sg[ni]
            nxt_ax[ni] += 1
        mapped = (ax_map[row_idx, ax] << 1) | (sg ^ sg_flip[row_idx, ax])
        codes |= np.where(active, mapped.astype(np.uint64) << np.uint64(3 * j), np.uint64(0))
    return codes


def vec_trim_and_pack(ext_D, ext_L, K_base, C_max):
    N, W = ext_D.shape
    maxL = int(ext_L.max()) if N > 0 else 0
    X = np.zeros((N, maxL + 1), dtype=np.int8)
    Y = np.zeros((N, maxL + 1), dtype=np.int8)
    Z = np.zeros((N, maxL + 1), dtype=np.int8)
    for j in range(maxL):
        act = j < ext_L
        dj = np.where(act, ext_D[:, j], 0)
        X[:, j + 1] = X[:, j] + np.where(act, DX[dj], 0)
        Y[:, j + 1] = Y[:, j] + np.where(act, DY[dj], 0)
        Z[:, j + 1] = Z[:, j] + np.where(act, DZ[dj], 0)
    row_idx = np.arange(N, dtype=np.int32)
    hx = X[row_idx, ext_L]
    hy = Y[row_idx, ext_L]
    hz = Z[row_idx, ext_L]

    start = np.zeros(N, dtype=np.int32)
    for _ in range(max(0, maxL - K_base)):
        cur_L = ext_L - start
        can_trim = cur_L > K_base
        if not np.any(can_trim):
            break
        sx = X[row_idx, start]
        sy = Y[row_idx, start]
        sz = Z[row_idx, start]
        dist = (
            np.abs(hx.astype(np.int16) - sx).astype(np.int32)
            + np.abs(hy.astype(np.int16) - sy).astype(np.int32)
            + np.abs(hz.astype(np.int16) - sz).astype(np.int32)
        )
        do_trim = can_trim & ((cur_L >= C_max) | (dist > (C_max - cur_L + 1)))
        if not np.any(do_trim):
            break
        start += do_trim.astype(np.int32)

    new_L = (ext_L - start).astype(np.uint8)
    new_maxL = int(new_L.max()) if N > 0 else 0
    new_D = np.zeros((N, new_maxL), dtype=np.uint8)
    for j in range(new_maxL):
        idx = np.minimum(start + j, W - 1)
        new_D[:, j] = ext_D[row_idx, idx]
    return vec_canon_pack(new_D, new_L)


def build_compact_states_fast(K_base, C_max, chunk_size=400000):
    t0 = time.time()
    layers = {}
    cur = np.array([0], dtype=np.uint64)
    for length in range(1, C_max):
        N = len(cur)
        parts = []
        d_lim = C_max - length + 1 if length > K_base else 99
        for s0 in range(0, N, chunk_size):
            fc = cur[s0:min(N, s0 + chunk_size)]
            M = len(fc)
            D = np.empty((M, length), dtype=np.uint8)
            for j in range(length - 1):
                D[:, j] = ((fc >> np.uint64(3 * j)) & np.uint64(7)).astype(np.uint8)
            X = np.zeros((M, length), dtype=np.int8)
            Y = np.zeros((M, length), dtype=np.int8)
            Z = np.zeros((M, length), dtype=np.int8)
            for j in range(length - 1):
                dj = D[:, j]
                X[:, j + 1] = X[:, j] + DX[dj]
                Y[:, j + 1] = Y[:, j] + DY[dj]
                Z[:, j + 1] = Z[:, j] + DZ[dj]
            hx = X[:, length - 1]
            hy = Y[:, length - 1]
            hz = Z[:, length - 1]
            last_d = D[:, length - 2] if length > 1 else np.full(M, 255, dtype=np.uint8)
            for d in range(6):
                ok = (last_d != OPP[d]) if length > 1 else np.ones(M, dtype=bool)
                nx = hx + DX[d]
                ny = hy + DY[d]
                nz = hz + DZ[d]
                if length > K_base:
                    dist0 = (
                        np.abs(nx.astype(np.int16))
                        + np.abs(ny.astype(np.int16))
                        + np.abs(nz.astype(np.int16))
                    )
                    ok &= (dist0 <= d_lim)
                if not np.any(ok):
                    continue
                for j in range(length):
                    ok &= ~((X[:, j] == nx) & (Y[:, j] == ny) & (Z[:, j] == nz))
                if not np.any(ok):
                    continue
                Ds = D[ok].copy()
                Ds[:, length - 1] = d
                Ls = np.full(Ds.shape[0], length, dtype=np.uint8)
                parts.append(vec_canon_pack(Ds, Ls))
        cur = np.unique(np.concatenate(parts))
        if length >= K_base:
            layers[length] = cur
    assert len(layers[6]) == 402, f"Expected 402 length-6 O_h SAWs, got {len(layers[6])}"
    all_codes = np.concatenate([layers[L] for L in range(K_base, C_max)])
    log(f"[Lower] Built compact automaton (K_base={K_base}, C_max={C_max}): {len(all_codes):,d} states ({time.time() - t0:.2f}s)")
    return all_codes, layers


def vec_tb_full(ext_D, s_arr):
    N = len(s_arr)
    row = np.arange(N, dtype=np.int32)
    d1 = ext_D[row, s_arr]
    d2 = ext_D[row, s_arr + 1]
    ax1 = d1 >> 1
    ax2 = d2 >> 1
    res = np.zeros(N, dtype=np.int8)
    is_str = (ax1 == ax2)
    res[is_str] = -1
    has2 = (~is_str) & (s_arr >= 2)
    if np.any(has2):
        r2 = row[has2]
        s2 = s_arr[has2]
        p2 = ext_D[r2, s2 - 2]
        p1 = ext_D[r2, s2 - 1]
        perp = (p2 >> 1) != (p1 >> 1)
        opp2 = p2 ^ 1
        a1 = perp & (d1[has2] == opp2)
        a2 = perp & (d2[has2] == opp2)
        dec = a1 != a2
        rh = np.zeros(len(r2), dtype=np.int8)
        rh[a1 & ~a2] = 1
        rh[a2 & ~a1] = -1
        und = ~dec
        if np.any(und):
            ru = r2[und]
            su = s2[und]
            ax1u = ax1[has2][und]
            ax2u = ax2[has2][und]
            l1 = np.full(len(ru), 99, dtype=np.int8)
            l2 = np.full(len(ru), 99, dtype=np.int8)
            max_s = int(su.max())
            for idx in range(1, max_s + 1):
                ok_i = su >= idx
                if not np.any(ok_i):
                    break
                axi = ext_D[ru[ok_i], su[ok_i] - idx] >> 1
                m1 = (l1[ok_i] == 99) & (axi == ax1u[ok_i])
                m2 = (l2[ok_i] == 99) & (axi == ax2u[ok_i])
                if np.any(m1):
                    l1[np.nonzero(ok_i)[0][m1]] = idx
                if np.any(m2):
                    l2[np.nonzero(ok_i)[0][m2]] = idx
            rr = np.zeros(len(ru), dtype=np.int8)
            rr[(l1 < 99) & ((l2 == 99) | (l2 > l1))] = 1
            rr[(l2 < 99) & ((l1 == 99) | (l1 > l2))] = -1
            rh[und] = rr
        res[has2] = rh
    return res


def mul_ceil_i64(a, b):
    """Exact int64 ceiling multiply: ceil((a * b) / SCALE_B), upper-bounding (a/B)*(b/B)."""
    return (a * b + (SCALE_B - 1)) >> SCALE_SHIFT


def certify_lower_bound(p_frac, K_base=6, C_max=15, M_span=12, chunk_size=300000, n_iter=150):
    t0 = time.time()
    q_frac = Fraction(1) - p_frac
    r_min_frac = exact_sqrt_ceil(q_frac)
    assert r_min_frac ** 2 >= q_frac

    # Exact Fraction elementary factors -> exact int64 upper bounds scaled by SCALE_B = 2^28!
    p_hi = np.int64(ceil_scale(p_frac))
    q_pow_hi = np.array([ceil_scale(q_frac ** c) for c in range(7)], dtype=np.int64)
    f1_frac = Fraction(1) - p_frac * p_frac
    assert f1_frac >= r_min_frac
    f1_hi = np.int64(ceil_scale(f1_frac))
    inv_f1_hi = np.int64(ceil_scale(Fraction(1) / f1_frac))
    f_chain2_hi = np.int64(ceil_scale(star_ratio_upper_frac(p_frac, 2, 0b01, (0b10, 0b01), r_min_frac)))
    f_clique2_hi = np.int64(ceil_scale(star_ratio_upper_frac(p_frac, 2, 0b11, (0b10, 0b01), r_min_frac)))
    f_indep2_hi = np.int64(ceil_scale(star_ratio_upper_frac(p_frac, 2, 0b11, (0, 0), r_min_frac)))

    assert 15 <= C_max <= 16 and M_span <= 14

    sr_hi_cache = {}
    inv_rl_hi_cache = {}

    def get_sr_hi(n_old, def_t_mask, adj_tuple):
        key = (n_old, def_t_mask, adj_tuple)
        val = sr_hi_cache.get(key)
        if val is None:
            frac = star_ratio_upper_frac(p_frac, n_old, def_t_mask, adj_tuple, r_min_frac)
            val = ceil_scale(frac)
            sr_hi_cache[key] = val
        return val

    def get_inv_rl_hi(S_vis_ts, n_hid, ext_dirs):
        n_v = len(S_vis_ts)
        n_tot = min(5, n_v + n_hid)
        if n_tot == 0:
            return SCALE_B
        def_adj = [0] * n_tot
        for a in range(n_v):
            sa = S_vis_ts[a]
            for b in range(a + 1, n_v):
                if pair_scalar(ext_dirs, sa, S_vis_ts[b], M_span) == 1:
                    def_adj[a] |= (1 << b)
                    def_adj[b] |= (1 << a)
            if sa >= 3:
                for hi in range(n_v, n_tot):
                    def_adj[a] |= (1 << hi)
                    def_adj[hi] |= (1 << a)
        key = (n_tot, tuple(def_adj))
        val = inv_rl_hi_cache.get(key)
        if val is None:
            rl_frac = star_ratio_upper_frac(p_frac, n_tot, (1 << n_tot) - 1, tuple(def_adj), r_min_frac)
            val = ceil_scale(Fraction(1) / rl_frac)
            inv_rl_hi_cache[key] = val
        return val

    all_codes, layers = build_compact_states_fast(K_base, C_max)
    nS = len(all_codes)

    dst5 = np.zeros((nS, 5), dtype=np.int32)
    val5_i32 = np.zeros((nS, 5), dtype=np.int32)

    layer_offset = {}
    off = 0
    for L in range(K_base, C_max):
        layer_offset[L] = off
        off += len(layers[L])

    t_build0 = time.time()
    max_wt_seen = 0
    for L in range(K_base, C_max):
        lc = layers[L]
        NL = len(lc)
        base_off = layer_offset[L]
        t_cur = L + 1
        s_min = max(0, t_cur - M_span)
        log(f"[Lower] Building length {L}: {NL:,} states")

        for s0 in range(0, NL, chunk_size):
            s1 = min(NL, s0 + chunk_size)
            fc = lc[s0:s1]
            M = len(fc)
            D = np.empty((M, L + 1), dtype=np.uint8)
            for j in range(L):
                D[:, j] = ((fc >> np.uint64(3 * j)) & np.uint64(7)).astype(np.uint8)
            X = np.zeros((M, L + 1), dtype=np.int8)
            Y = np.zeros((M, L + 1), dtype=np.int8)
            Z = np.zeros((M, L + 1), dtype=np.int8)
            for j in range(L):
                dj = D[:, j]
                X[:, j + 1] = X[:, j] + DX[dj]
                Y[:, j + 1] = Y[:, j] + DY[dj]
                Z[:, j + 1] = Z[:, j] + DZ[dj]
            hx = X[:, L]
            hy = Y[:, L]
            hz = Z[:, L]
            last_d = D[:, L - 1]
            slot_cnt = np.zeros(M, dtype=np.uint8)

            for d in range(6):
                ok = (last_d != OPP[d])
                nx = hx + DX[d]
                ny = hy + DY[d]
                nz = hz + DZ[d]
                for j in range(L + 1):
                    ok &= ~((X[:, j] == nx) & (Y[:, j] == ny) & (Z[:, j] == nz))
                idx_ok = np.nonzero(ok)[0]
                Nok = len(idx_ok)
                if Nok == 0:
                    continue

                Xk = X[idx_ok]
                Yk = Y[idx_ok]
                Zk = Z[idx_ok]
                Dk = D[idx_ok].copy()
                Dk[:, L] = d
                nxk = nx[idx_ok]
                nyk = ny[idx_ok]
                nzk = nz[idx_ok]

                ext_Lk = np.full(Nok, t_cur, dtype=np.int32)
                nxt_codes = vec_trim_and_pack(Dk, ext_Lk, K_base, C_max)
                dst_idx = np.searchsorted(all_codes, nxt_codes).astype(np.int32)
                # Sanity guard on exact target match
                assert bool(np.all(all_codes[dst_idx] == nxt_codes)), "Target code lookup mismatch!"

                wt = np.full(Nok, p_hi, dtype=np.int64)
                dist_new = (
                    np.abs(Xk[:, :L].astype(np.int16) - nxk[:, None]).astype(np.int8)
                    + np.abs(Yk[:, :L].astype(np.int16) - nyk[:, None]).astype(np.int8)
                    + np.abs(Zk[:, :L].astype(np.int16) - nzk[:, None]).astype(np.int8)
                )
                is_chord = (dist_new == 1)
                n_chords = is_chord.sum(axis=1)
                wt = mul_ceil_i64(wt, q_pow_hi[n_chords])

                tb_end = vec_tb_full(Dk, np.full(Nok, L - 1, dtype=np.int32))

                # Off-path star charges (exact int64 ceil multiply)
                for dd in range(6):
                    wx = nxk + DX[dd]
                    wy = nyk + DY[dd]
                    wz = nzk + DZ[dd]
                    on_walk = np.any((Xk == wx[:, None]) & (Yk == wy[:, None]) & (Zk == wz[:, None]), axis=1)
                    if s_min >= L:
                        continue
                    adj_sub = (
                        (~on_walk[:, None])
                        & (
                            np.abs(Xk[:, s_min:L].astype(np.int16) - wx[:, None])
                            + np.abs(Yk[:, s_min:L].astype(np.int16) - wy[:, None])
                            + np.abs(Zk[:, s_min:L].astype(np.int16) - wz[:, None])
                            == 1
                        )
                    )
                    cnt = adj_sub.sum(axis=1)

                    one = (cnt == 1)
                    if np.any(one):
                        s0_arr = s_min + np.argmax(adj_sub[one], axis=1)
                        gap = t_cur - s0_arr
                        is_def = (gap >= 4) | ((gap == 2) & (tb_end[one] == 1))
                        if np.any(is_def):
                            oi = np.nonzero(one)[0][is_def]
                            wt[oi] = mul_ceil_i64(wt[oi], f1_hi)

                    two = (cnt == 2)
                    if np.any(two):
                        ti = np.nonzero(two)[0]
                        sub2 = adj_sub[ti]
                        s_a = s_min + np.argmax(sub2, axis=1)
                        s_b = s_min + (L - s_min - 1) - np.argmax(sub2[:, ::-1], axis=1)
                        def_b = (s_b <= L - 3) | (tb_end[ti] == 1)
                        gap_ab = s_b - s_a
                        poss_ab = (gap_ab >= 4)
                        need_tb_ab = (gap_ab == 2)
                        if np.any(need_tb_ab):
                            idx_ab = np.nonzero(need_tb_ab)[0]
                            tb_ab = vec_tb_full(Dk[ti[idx_ab]], s_a[idx_ab].astype(np.int32))
                            poss_ab[idx_ab] = (tb_ab >= 0)
                        fac = np.where(
                            def_b,
                            np.where(poss_ab, f_clique2_hi, f_indep2_hi),
                            np.where(poss_ab, f_chain2_hi, f1_hi),
                        )
                        wt[ti] = mul_ceil_i64(wt[ti], fac)

                    gt2 = np.nonzero(cnt >= 3)[0]
                    if len(gt2) > 0:
                        for mi in gt2:
                            S_vis = [s_min + int(x) for x in np.nonzero(adj_sub[mi])[0]]
                            ed = Dk[mi].tolist()
                            n_old = len(S_vis)
                            def_t_mask = 0
                            for a_i, s_a in enumerate(S_vis):
                                if t_cur - s_a >= 4 or (t_cur - s_a == 2 and tb_end[mi] == 1):
                                    def_t_mask |= (1 << a_i)
                            if def_t_mask:
                                poss_adj = [0] * n_old
                                for a_i in range(n_old):
                                    for b_i in range(a_i + 1, n_old):
                                        if pair_scalar(ed, S_vis[a_i], S_vis[b_i], M_span) >= 0:
                                            poss_adj[a_i] |= (1 << b_i)
                                            poss_adj[b_i] |= (1 << a_i)
                                sr_hi = get_sr_hi(n_old, def_t_mask, tuple(poss_adj))
                                wt[mi] = (int(wt[mi]) * sr_hi + (SCALE_B - 1)) >> SCALE_SHIFT

                # Refunds (budget of two residual charges per uncounted chord)
                c1 = np.nonzero(n_chords == 1)[0]
                if len(c1) > 0:
                    a = np.argmax(is_chord[c1], axis=1)
                    gap = L - a
                    visible = (gap <= M_span) & (gap >= 4)
                    near = np.nonzero((gap == 2) & (gap <= M_span))[0]
                    if len(near):
                        near_start = np.full(len(near), L - 2, dtype=np.int32)
                        visible[near] = vec_tb_full(Dk[c1[near]], near_start) >= 0

                    # A hidden neighbor is at least 16 steps before the
                    # predecessor, outside this certificate's shortcut span.
                    rows = c1[visible]
                    wt[rows] = mul_ceil_i64(wt[rows], inv_f1_hi)

                slow_ref = np.nonzero(n_chords >= 2)[0]

                if len(slow_ref) > 0:
                    for mi in slow_ref:
                        ed = Dk[mi].tolist()
                        S_land = np.nonzero(is_chord[mi])[0].tolist()
                        S_land.append(L)
                        early_cnt = sum(1 for ts in S_land if ts < M_span)
                        free_nbrs = None
                        if early_cnt >= 2:
                            vx = int(nxk[mi])
                            vy = int(nyk[mi])
                            vz = int(nzk[mi])
                            walk_pts = {(int(Xk[mi, j]), int(Yk[mi, j]), int(Zk[mi, j])) for j in range(L + 1)}
                            free_nbrs = [
                                (vx + DX_T[dd2], vy + DY_T[dd2], vz + DZ_T[dd2])
                                for dd2 in range(6)
                                if (vx + DX_T[dd2], vy + DY_T[dd2], vz + DZ_T[dd2]) not in walk_pts
                            ]
                            v0x, v0y, v0z = int(Xk[mi, 0]), int(Yk[mi, 0]), int(Zk[mi, 0])
                        early_skipped = False
                        cur_w = int(wt[mi])
                        for t_pos, t_s in enumerate(S_land):
                            S_vis_ts = [
                                s_p for s_p in S_land[:t_pos]
                                if t_s - s_p <= M_span and pair_scalar(ed, s_p, t_s, M_span) >= 0
                            ]
                            n_hid = 0
                            max_back = M_span - t_s
                            if max_back >= 1:
                                if not early_skipped:
                                    early_skipped = True
                                    n_hid = 0
                                else:
                                    for ux, uy, uz in free_nbrs:
                                        d0 = abs(ux - v0x) + abs(uy - v0y) + abs(uz - v0z)
                                        min_b = max(16 - L, d0)
                                        if (min_b & 1) != (d0 & 1):
                                            min_b += 1
                                        if min_b <= max_back:
                                            n_hid += 1
                                    time_slots = max(0, (max_back - (16 - L)) // 2 + 1)
                                    n_hid = min(n_hid, time_slots)
                            if S_vis_ts or n_hid:
                                inv_hi = get_inv_rl_hi(S_vis_ts, n_hid, ed)
                                cur_w = (cur_w * inv_hi + (SCALE_B - 1)) >> SCALE_SHIFT
                        wt[mi] = cur_w

                wmax = int(wt.max())
                wmin = int(wt.min())
                assert 0 <= wmin and wmax < (1 << 30), f"Weight range overflow: [{wmin}, {wmax}]"
                if wmax > max_wt_seen:
                    max_wt_seen = wmax

                g_rows = base_off + s0 + idx_ok
                sc = slot_cnt[idx_ok]
                dst5[g_rows, sc] = dst_idx
                val5_i32[g_rows, sc] = wt.astype(np.int32)
                slot_cnt[idx_ok] = sc + 1

    del all_codes, layers
    gc.collect()
    log(
        f"[Lower] Built exact int32 transfer table (max_wt={max_wt_seen}/{SCALE_B}, "
        f"sr_cache={len(sr_hi_cache)}, ref_cache={len(inv_rl_hi_cache)}, {time.time() - t_build0:.2f}s)"
    )

    # Untrusted float32 warm start to propose Perron super-eigenvector
    t_it0 = time.time()
    inv_B_f32 = np.float32(1.0 / SCALE_B)
    v = np.ones(nS, dtype=np.float32)
    nv = np.empty(nS, dtype=np.float32)
    mat_chunk = 500000
    for _ in range(n_iter):
        for s0 in range(0, nS, mat_chunk):
            s1 = min(nS, s0 + mat_chunk)
            nv[s0:s1] = (val5_i32[s0:s1].astype(np.float32) * v[dst5[s0:s1]]).sum(axis=1) * inv_B_f32
        mean_v = float(nv.mean())
        v[:] = nv / np.float32(mean_v) + np.float32(1e-7)
    del nv
    gc.collect()

    # Quantize to strictly positive int32 in [1, 2^28] + exact int64 smoothing sweeps!
    scale_v = 1e7 / float(v.max())
    vi = np.maximum(1, np.rint(v.astype(np.float64) * scale_v).astype(np.int32))
    del v
    gc.collect()

    vi_next = np.empty(nS, dtype=np.int32)
    for sw in range(6):
        max_vi = int(vi.max())
        assert 5 * max_wt_seen * max_vi < (1 << 62), "int64 matvec overflow guard triggered"
        for s0 in range(0, nS, mat_chunk):
            s1 = min(nS, s0 + mat_chunk)
            acc = (val5_i32[s0:s1].astype(np.int64) * vi[dst5[s0:s1]].astype(np.int64)).sum(axis=1)
            # Raise slightly (+1) so strict positivity and sub-1 contraction tighten cleanly
            vi_next[s0:s1] = ((acc + (SCALE_B - 1)) >> SCALE_SHIFT).astype(np.int32) + np.int32(1)
        vi[:] = vi_next
        # Keep vi nicely scaled around 1e7..2e7 to preserve integer resolution without overflow
        cur_max = int(vi.max())
        if cur_max > 250000000:
            vi[:] = np.maximum(1, vi >> 1)
    del vi_next
    gc.collect()

    # Verify the strict contraction on every row in integer arithmetic.
    min_vi = int(vi.min())
    max_vi = int(vi.max())
    assert min_vi >= 1, f"Non-positive witness entry: {min_vi}"
    assert int(val5_i32.min()) >= 0, "Negative matrix entry!"
    assert 5 * max_wt_seen * max_vi < (1 << 62), "Overflow guard failed on LHS!"
    assert SCALE_B * max_vi < (1 << 62), "Overflow guard failed on RHS!"

    worst_ratio_f = 0.0
    min_slack = SCALE_B * max_vi
    for s0 in range(0, nS, mat_chunk):
        s1 = min(nS, s0 + mat_chunk)
        lhs = (val5_i32[s0:s1].astype(np.int64) * vi[dst5[s0:s1]].astype(np.int64)).sum(axis=1)
        rhs = vi[s0:s1].astype(np.int64) << SCALE_SHIFT
        min_slack = min(min_slack, int((rhs - lhs).min()))
        r = float((lhs.astype(np.float64) / rhs.astype(np.float64)).max())
        if r > worst_ratio_f:
            worst_ratio_f = r

    if min_slack <= 0:
        raise ArithmeticError(f"No contraction at p={p_frac}; minimum integer slack {min_slack}")
    log(
        f"[Lower] BIT-EXACT CW PASSED at p_c >= {p_frac} = {float(p_frac):.6f} "
        f"(minimum integer slack={min_slack}; max ratio about {worst_ratio_f:.8f}; "
        f"iter+verify={time.time() - t_it0:.2f}s, total={time.time() - t0:.2f}s)"
    )
    del dst5, val5_i32, vi
    gc.collect()
    return p_frac


def main():
    lower = certify_lower_bound(Fraction('0.22695'), C_max=16, M_span=14, n_iter=48)
    upper = Fraction('0.3472964')
    # Yu and Wierman bound the cubic threshold by the triangular threshold.
    # That threshold is the sole root of x^3 - 3x + 1 on [0, 1/2].
    if not (0 < upper < Fraction(1, 2) and upper**3 - 3 * upper + 1 < 0):
        raise ArithmeticError("The rational upper endpoint must exceed the triangular threshold")
    print(json.dumps({"interval": [str(lower), str(upper)]}))


if __name__ == '__main__':
    main()
