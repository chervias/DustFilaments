"""Build the `bandpass` array consumed by Paint_Filament_bandpass.

The C band integral is

    sed_factor_nu[n] = sum_m W_m dnu_m S_CMB(nu_m) / sum_m W_m dnu_m

where S_CMB is the greybody SED already expressed in K_CMB and normalised to the
353 GHz pivot.  The denominator therefore has to stand in for the CMB
calibration integral int R(nu) dB/dT dnu, which means the weight column must be

    W(nu) = R_SR(nu) * dB_nu/dT|_T_CMB  ~  R_SR(nu) * nu^4 exp(x)/(exp(x)-1)^2

with x = h nu / k T_CMB and R_SR the *spectral radiance* response.  For the BK18
release files that is column 2 (column 3 is the RJ convention and is not a
drop-in replacement: in those files col3 = nu*col2, not nu^2*col2).

With this weight the C loop reproduces CosmoMC's DustScaling
(source/CMB_BK_Planck.f90) exactly, which `validate` below checks.

Usage:
    python make_bandpass.py -o bandpass.npy BK18_B95_bandpass_20210607.txt \
                                            BK18_K95_bandpass_20210607.txt \
                                            BK18_150_bandpass_20210607.txt \
                                            BK18_220_bandpass_20210607.txt

The band order here is the band order of axis 0 of the output, and it must match
the order of `freqs` in the yaml.
"""
import sys
import numpy as np

# NumPy 2.0 renamed trapz -> trapezoid. np.trapz still exists in 2.x (deprecated)
# but np.trapezoid does not exist before 2.0, so resolve it once here rather than
# pinning the script to either era of NumPy.
_trapz = getattr(np, "trapezoid", None) or np.trapz

# same constants as project/source/FilamentPaint_mod.c
H_PLANCK = 6.6260755e-34
K_BOLTZ = 1.380658e-23
T_CMB = 2.72548

# Common grid all bands are interpolated onto. A uniform grid with zero response
# outside each band makes the C code's left-rectangle rule identical to the
# centred-dnu rule BK uses, so there is no quadrature difference at all.
#
# The upper edge must clear the widest band in the set. The Planck 353 GHz band
# has half-max response out to 407 GHz and a tail beyond, so a grid stopping at
# 400 GHz silently discards 8.5% of its dB/dT-weighted integral. 600 GHz covers
# every BK band plus Planck 353 with nothing lost; use --numax for 545/857.
# Widening costs nothing at run time: samples with zero response are dropped when
# the C-side cache is built.
NU_GRID = np.arange(20.0, 600.0 + 1e-9, 0.5)

def dBdT(nu_ghz):
    """dB_nu/dT at T_CMB, up to a constant."""
    x = H_PLANCK * nu_ghz * 1e9 / (K_BOLTZ * T_CMB)
    return nu_ghz ** 4 * np.exp(x) / np.expm1(x) ** 2


def build(files, nu_grid=NU_GRID, column=1):
    """Return the (Nfreqs, len(nu_grid), 2) array to hand to Paint_Filament_bandpass."""
    out = np.zeros((len(files), len(nu_grid), 2), dtype=np.float64)
    for i, fname in enumerate(files):
        data = np.loadtxt(fname)
        nu, R = data[:, 0], data[:, column]
        if not np.all(np.diff(nu) > 0):
            order = np.argsort(nu)
            nu, R = nu[order], R[order]
        # keep the negative out-of-band values, they are FTS noise and clipping
        # them biases the normalisation
        R_grid = np.interp(nu_grid, nu, R, left=0.0, right=0.0)
        W = R_grid * dBdT(nu_grid)
        out[i, :, 0] = nu_grid
        out[i, :, 1] = W / np.abs(W).max()   # overall scale cancels in the C loop
    return np.ascontiguousarray(out)


def c_loop(bandpass, beta, Tdust, nu0=353.0):
    """Vectorised reimplementation of the loop in Paint_Filament_bandpass."""
    nu, W = bandpass[:, :, 0], bandpass[:, :, 1]
    dnu = np.diff(nu, axis=1)
    nu, W = nu[:, :-1], W[:, :-1]
    x_d = H_PLANCK * nu * 1e9 / (K_BOLTZ * Tdust)
    x_c = H_PLANCK * nu * 1e9 / (K_BOLTZ * T_CMB)
    with np.errstate(divide="ignore", invalid="ignore"):
        t2r = x_c ** 2 * np.exp(x_c) / np.expm1(x_c) ** 2
        sed = nu ** (beta + 1.0) / np.expm1(x_d) / t2r
    sed = np.where(W * dnu == 0.0, 0.0, sed)   # matches the C zero-response skip
    x_d0 = H_PLANCK * nu0 * 1e9 / (K_BOLTZ * Tdust)
    x_c0 = H_PLANCK * nu0 * 1e9 / (K_BOLTZ * T_CMB)
    sed0 = nu0 ** (beta + 1.0) / np.expm1(x_d0) / (x_c0 ** 2 * np.exp(x_c0) / np.expm1(x_c0) ** 2)
    return np.sum(sed * W * dnu, axis=1) / (np.sum(W * dnu, axis=1) * sed0)


def bk_dust_scaling(files, beta, Tdust, nu0=353.0, column=1):
    """DustScaling from CosmoMC source/CMB_BK_Planck.f90, on the native file grid."""
    out = []
    g = H_PLANCK * 1e9 / K_BOLTZ            # Ghz_Kelvin
    for fname in files:
        data = np.loadtxt(fname)
        nu, R = data[:, 0], data[:, column]
        dnu = np.empty_like(nu)
        dnu[0] = nu[1] - nu[0]
        dnu[-1] = nu[-1] - nu[-2]
        dnu[1:-1] = (nu[2:] - nu[:-2]) / 2
        th_int = np.sum(dnu * R * nu ** 4 * np.exp(g * nu / T_CMB) / (np.exp(g * nu / T_CMB) - 1) ** 2)
        th0 = nu0 ** 4 * np.exp(g * nu0 / T_CMB) / (np.exp(g * nu0 / T_CMB) - 1) ** 2
        gb_int = np.sum(dnu * R * nu ** (3 + beta) / (np.exp(g * nu / Tdust) - 1))
        gb0 = nu0 ** (3 + beta) / (np.exp(g * nu0 / Tdust) - 1)
        out.append((gb_int / gb0) / (th_int / th0))
    return np.array(out)


def validate(files, bandpass, beta=1.59, Tdust=19.6, column=1):
    """Cross-check against BK's own likelihood. Anything above ~0.1% is a red flag."""
    ours = c_loop(bandpass, beta, Tdust)
    theirs = bk_dust_scaling(files, beta, Tdust, column=column)
    # centroid of the weight column W = R*dB/dT. Note this is NOT BK's published
    # nu_bar, which is the centroid of R alone.
    nu_bar = np.sum(bandpass[:, :, 0] * bandpass[:, :, 1], axis=1) / np.sum(bandpass[:, :, 1], axis=1)
    print("beta_d = %.3f, T_d = %.2f K, pivot 353 GHz" % (beta, Tdust))
    print("%-28s %10s %12s %14s %10s" % ("file", "W-centroid", "this code", "BK DustScaling", "reldiff"))
    ok = True
    for i, f in enumerate(files):
        d = ours[i] / theirs[i] - 1.0
        ok &= abs(d) < 1e-3
        print("%-28s %10.2f %12.6f %14.6f %9.4f%%" % (f.split("/")[-1], nu_bar[i], ours[i], theirs[i], 100 * d))
    if not ok:
        print("\nWARNING: disagreement above 0.1%. Most likely the wrong response")
        print("column, or a missing dB/dT factor in the weight.")
    return ok


if __name__ == "__main__":
    import argparse
    import os

    ap = argparse.ArgumentParser(
        description="Build the bandpass array for Paint_Filament_bandpass.",
        epilog="The band order given here is the order of axis 0 of the output, "
               "and must match the order of freqs in the yaml.")
    # -o is a flag rather than a positional so that a bandpass file can never be
    # silently consumed as the output name
    ap.add_argument("-o", "--out", required=True, metavar="bandpass.npy",
                    help="output .npy file")
    ap.add_argument("bandpass_files", nargs="+", metavar="bandpass.txt",
                    help="one BK18-style bandpass file per band, in band order")
    ap.add_argument("--numin", type=float, default=20.0, help="grid start [GHz]")
    ap.add_argument("--numax", type=float, default=600.0, help="grid end [GHz]")
    ap.add_argument("--dnu", type=float, default=0.5, help="grid spacing [GHz]")
    ap.add_argument("--column", type=int, default=1,
                    help="0-based response column to read (default 1, i.e. the "
                         "second column, the spectral-radiance response)")
    args = ap.parse_args()

    files = args.bandpass_files
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        sys.exit("no such file: %s" % ", ".join(missing))
    if len(set(os.path.abspath(f) for f in files)) != len(files):
        sys.exit("the same bandpass file was given more than once")
    outfile = args.out
    if not outfile.endswith(".npy"):
        outfile += ".npy"
    if os.path.abspath(outfile) in [os.path.abspath(f) for f in files]:
        sys.exit("refusing to write the output over an input file: %s" % outfile)

    print("building %i bands from:" % len(files))
    for i, f in enumerate(files):
        print("  %i  %s" % (i, f))
    grid = np.arange(args.numin, args.numax + 1e-9, args.dnu)
    bp = build(files, nu_grid=grid, column=args.column)
    # warn if any band has response running off the edge of the grid
    for i, f in enumerate(files):
        raw = np.loadtxt(f)
        nu_f, R_f = raw[:, 0], raw[:, args.column]
        W_f = np.abs(R_f * dBdT(nu_f))
        inside = (nu_f >= grid[0]) & (nu_f <= grid[-1])
        lost = 1.0 - _trapz(W_f[inside], nu_f[inside]) / _trapz(W_f, nu_f)
        if lost > 1e-4:
            print("  WARNING: %s loses %.3f%% of its band integral outside "
                  "%.1f-%.1f GHz; widen with --numin/--numax"
                  % (f, 100 * lost, grid[0], grid[-1]))
    print()
    validate(files, bp, column=args.column)
    np.save(outfile, bp)
    print("\nwrote %s with shape %s" % (outfile, bp.shape))
    print("set freqs in the yaml to %i labels, one per band, in this order" % len(files))
