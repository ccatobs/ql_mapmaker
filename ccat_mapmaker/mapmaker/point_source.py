"""Quick-look elliptical Gaussian fit to a positive point-source candidate."""

import numpy as np
from scipy.optimize import least_squares


def fit_point_source(image, hits, ra_edges, dec_edges, radius_arcmin=3.0,
                     min_snr=5.0):
    """Fit the brightest covered pixel and return a JSON-compatible diagnostic."""
    if not np.isfinite(radius_arcmin) or radius_arcmin <= 0:
        raise ValueError("point_source.fit_radius_arcmin must be positive and finite")
    if not np.isfinite(min_snr) or min_snr <= 0:
        raise ValueError("point_source.min_snr must be positive and finite")

    def failed(reason):
        return {"status": "failed", "reason": reason}

    image = np.asarray(image)
    hits = np.asarray(hits)
    ra_edges = np.asarray(ra_edges)
    dec_edges = np.asarray(dec_edges)
    if image.ndim != 2 or hits.shape != image.shape or (
            ra_edges.size != image.shape[1] + 1 or dec_edges.size != image.shape[0] + 1):
        raise ValueError("Point-source map, weights, and edge shapes do not match")
    if (not np.all(np.isfinite(ra_edges)) or not np.all(np.diff(ra_edges) > 0)
            or not np.all(np.isfinite(dec_edges)) or not np.all(np.diff(dec_edges) > 0)):
        raise ValueError("Point-source map edges must be finite and increasing")
    valid = np.isfinite(image) & np.isfinite(hits) & (hits > 0)
    if not valid.any():
        return failed("No finite covered pixels")
    iy, ix = np.unravel_index(np.argmax(np.where(valid, image, -np.inf)), image.shape)
    ra = (ra_edges[:-1] + ra_edges[1:]) / 2
    dec = (dec_edges[:-1] + dec_edges[1:]) / 2
    cos_dec = np.cos(np.deg2rad(dec[iy]))
    if cos_dec <= 1e-3:
        return failed("Local RA coordinate is ill-conditioned near the pole")
    # Work in local angular arcminutes, not raw RA degrees.
    x = (ra - ra[ix]) * cos_dec * 60
    y = (dec - dec[iy]) * 60
    pixel = max(np.median(np.diff(ra_edges)) * cos_dec * 60,
                np.median(np.diff(dec_edges)) * 60)
    if radius_arcmin < 3 * pixel:
        return failed("Fit radius must span at least three pixels")
    if (x[0] > -radius_arcmin or x[-1] < radius_arcmin
            or y[0] > -radius_arcmin or y[-1] < radius_arcmin):
        return failed("Candidate is too close to the map edge for the fit window")
    xs = np.flatnonzero(np.abs(x) <= radius_arcmin)
    ys = np.flatnonzero(np.abs(y) <= radius_arcmin)
    xx, yy = np.meshgrid(x[xs], y[ys])
    window = image[np.ix_(ys, xs)]
    mask = valid[np.ix_(ys, xs)] & (xx * xx + yy * yy <= radius_arcmin ** 2)
    if mask.sum() < 20:
        return failed("Insufficient covered pixels in fit window")
    xx, yy, values = xx[mask], yy[mask], window[mask]
    outer = xx * xx + yy * yy > (radius_arcmin * 0.7) ** 2
    if (np.count_nonzero(outer) < 8
            or any(not np.any(outer & (sx * xx > 0) & (sy * yy > 0))
                   for sx in (-1, 1) for sy in (-1, 1))):
        return failed("Insufficient covered background around candidate")
    background = float(np.median(values))
    amplitude = float(image[iy, ix] - background)
    if amplitude <= 0:
        return failed("Candidate has no positive contrast")

    def model(p):
        amp, x0, y0, sx, sy, angle, bg = p
        dx, dy = xx - x0, yy - y0
        c, s = np.cos(angle), np.sin(angle)
        u, v = c * dx + s * dy, -s * dx + c * dy
        return bg + amp * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))

    lower = [0, -radius_arcmin / 2, -radius_arcmin / 2,
             pixel * 0.35, pixel * 0.35, -np.pi, -np.inf]
    upper = [np.inf, radius_arcmin / 2, radius_arcmin / 2,
             radius_arcmin / 2, radius_arcmin / 2, np.pi, np.inf]
    initial = [amplitude, 0, 0, pixel, pixel, 0, background]
    try:
        fit = least_squares(lambda p: model(p) - values, initial, bounds=(lower, upper),
                            max_nfev=3000, x_scale="jac")
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return failed(f"Gaussian optimization failed: {exc}")
    if not fit.success:
        return failed(f"Gaussian optimization failed: {fit.message}")
    if (np.linalg.matrix_rank(fit.jac[:, [0, 1, 2, 3, 4, 6]]) < 6
            or np.any(fit.active_mask[:5] != 0)):
        return failed("Gaussian fit is degenerate or reached a parameter limit")
    amp, x0, y0, sx, sy, angle, bg = fit.x
    if min(sx, sy) < pixel * 0.5:
        return failed("Fitted source is unresolved at this pixel size")
    residual_rms = float(np.sqrt(np.mean(fit.fun ** 2)))
    snr = float(amp / residual_rms) if residual_rms > 0 else None
    if snr is not None and snr < min_snr:
        return failed(f"Fitted amplitude / residual RMS ({snr:.2f}) is below {min_snr:g}")
    if sy > sx:
        sx, sy = sy, sx
        angle += np.pi / 2
    fwhm = np.sqrt(8 * np.log(2))
    return {
        "status": "ok",
        "model": "elliptical Gaussian plus constant background",
        "ra_deg": float(ra[ix] + x0 / (60 * cos_dec)),
        "dec_deg": float(dec[iy] + y0 / 60),
        "amplitude": float(amp),
        "background": float(bg),
        "fwhm_major_arcsec": float(fwhm * sx * 60),
        "fwhm_minor_arcsec": float(fwhm * sy * 60),
        "position_angle_deg": (float(np.degrees(angle) % 180)
                               if (sx - sy) / sx > 1e-3 else None),
        "solid_angle_sr": float(2 * np.pi * sx * sy * (np.pi / 10800) ** 2),
        "residual_rms": residual_rms,
        "amplitude_over_residual_rms": snr,
        "fit_pixels": int(mask.sum()),
        "fit_radius_arcmin": float(radius_arcmin),
    }
