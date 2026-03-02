#!/usr/bin/env python3
"""Ellipse recognition utility

Usage: python ellipse_recognition.py input_image.png --out out.png --csv out.csv

This script uses OpenCV + scikit-image + scipy to detect ellipses by
thresholding, optional watershed separation, contour extraction and
`cv2.fitEllipse` with a small algebraic validation.
"""
import argparse
import csv
import sys
import math
from typing import List, Tuple

import os
import cv2
import numpy as np
from skimage.feature import peak_local_max
from scipy import ndimage as ndi


def detect_ellipses(gray: np.ndarray,
                    min_area: int = 10,
                    max_aspect: float = 15.0,
                    morph_kernel: int = 3,
                    separation: bool = True,
                    debug_dir: str = None,
                    use_clahe: bool = False,
                    clahe_clip: float = 2.0,
                    clahe_tile: int = 8,
                    use_adaptive: bool = False,
                    adaptive_block: int = 51,
                    adaptive_C: int = 7,
                    use_tophat: bool = False,
                    tophat_kernel: int = 15,
                    invert: bool = False,
                    verbose: bool = False,
                    fit_error_threshold: float = 3.0) -> List[Tuple]:
    """Detect ellipses in a grayscale image.

    Returns a list of ellipse tuples compatible with OpenCV's `fitEllipse`:
    ((cx, cy), (major_axis, minor_axis), angle_degrees)
    """
    if gray.ndim != 2:
        raise ValueError('Input image must be grayscale')

    # Preprocess
    proc = gray.copy()

    # CLAHE (local contrast enhancement)
    if use_clahe:
        try:
            clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(int(clahe_tile), int(clahe_tile)))
            proc = clahe.apply(proc)
        except Exception:
            proc = proc

    # Top-hat to enhance bright spots on dark background
    if use_tophat:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(tophat_kernel), int(tophat_kernel)))
        try:
            proc_tophat = cv2.morphologyEx(proc, cv2.MORPH_TOPHAT, k)
            proc = proc_tophat
        except Exception:
            proc = proc

    # Blur before thresholding
    blur = cv2.GaussianBlur(proc, (5, 5), 0)

    # Threshold: adaptive or Otsu
    if use_adaptive:
        # adaptive requires uint8 src
        th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, int(adaptive_block), int(adaptive_C))
    else:
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Optionally invert binary (for dark objects on bright background)
    if invert:
        th = 255 - th

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    clean = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    # prepare debug directory
    if debug_dir:
        try:
            os.makedirs(debug_dir, exist_ok=True)
        except Exception:
            debug_dir = None

    # save debug intermediates if requested
    if debug_dir:
        if use_clahe:
            cv2.imwrite(os.path.join(debug_dir, '01_clahe.png'), proc if not use_tophat else cv2.imread(os.devnull) if proc is None else proc)
        if use_tophat:
            # top-hat already applied into proc; save tophat visualization
            cv2.imwrite(os.path.join(debug_dir, '02_tophat.png'), proc)
        cv2.imwrite(os.path.join(debug_dir, '03_blur.png'), blur)
        cv2.imwrite(os.path.join(debug_dir, '04_thresh.png'), th)
        cv2.imwrite(os.path.join(debug_dir, '05_clean.png'), clean)

    # Optional separation of touching objects using distance transform + watershed markers
    if separation:
        dist = cv2.distanceTransform(clean, cv2.DIST_L2, 5)
        if debug_dir:
            # normalize dist for visualization
            disp = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            cv2.imwrite(os.path.join(debug_dir, '04_dist.png'), disp)
        # find peaks
        local_max = peak_local_max(dist, footprint=np.ones((15, 15)), labels=clean)
        markers, _ = ndi.label(local_max)
        if debug_dir:
            # save peaks mask
            cv2.imwrite(os.path.join(debug_dir, '05_peaks.png'), (local_max.astype(np.uint8) * 255))
        # watershed expects 3-channel image
        colored = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        markers_ws = markers.astype(np.int32)
        try:
            cv2.watershed(colored, markers_ws)
            # build mask from markers (ignore background marker 0 and -1 boundaries)
            mask = np.zeros_like(clean)
            for lab in np.unique(markers_ws):
                if lab <= 0:
                    continue
                mask[markers_ws == lab] = 255
            # If watershed failed to separate, fallback to clean
            if mask.sum() > 0:
                bin_mask = mask
            else:
                bin_mask = clean
            if debug_dir:
                # visualize markers_ws as colored labels
                max_lab = int(markers_ws.max())
                col = np.zeros_like(colored)
                if max_lab > 0:
                    rng = np.random.RandomState(0)
                    colors = (rng.randint(50, 255, size=(max_lab + 1, 3))).astype(np.uint8)
                    for lab in range(1, max_lab + 1):
                        col[markers_ws == lab] = colors[lab]
                cv2.imwrite(os.path.join(debug_dir, '06_markers.png'), col)
        except Exception:
            bin_mask = clean
    else:
        bin_mask = clean

    if debug_dir:
        cv2.imwrite(os.path.join(debug_dir, '07_bin_mask.png'), (bin_mask.astype(np.uint8) * 255))

    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ellipses = []
    if verbose:
        print(f'Found {len(contours)} contours')
    for i, c in enumerate(contours):
        if len(c) < 5:
            if verbose:
                print(f'  Contour {i}: rejected (< 5 points, has {len(c)})')
            continue
        area = cv2.contourArea(c)
        if area < min_area:
            if verbose:
                print(f'  Contour {i}: rejected (area {area:.1f} < {min_area})')
            continue
        ellipse = cv2.fitEllipse(c)
        (cx, cy), (MA, ma), angle = ellipse
        # ensure MA >= ma
        if ma > MA:
            MA, ma = ma, MA
        aspect = MA / (ma + 1e-9)
        if aspect > max_aspect:
            if verbose:
                print(f'  Contour {i}: rejected (aspect {aspect:.1f} > {max_aspect})')
            continue
        # quick validation: algebraic distance metric averaged on contour
        a = MA / 2.0
        b = ma / 2.0
        theta = -math.radians(angle)

        def algebraic_err(pt):
            x, y = pt[0]
            # translate
            xp = x - cx
            yp = y - cy
            # rotate
            xr = xp * math.cos(theta) - yp * math.sin(theta)
            yr = xp * math.sin(theta) + yp * math.cos(theta)
            # normalized algebraic distance
            val = (xr * xr) / (a * a + 1e-12) + (yr * yr) / (b * b + 1e-12) - 1.0
            return abs(val)

        errs = [algebraic_err(pt) for pt in c]
        mean_err = float(np.mean(errs)) if len(errs) > 0 else float('inf')
        # reject horrible fits (use configurable threshold)
        if mean_err > fit_error_threshold:
            if verbose:
                print(f'  Contour {i}: rejected (fit error {mean_err:.3f} > {fit_error_threshold})')
            continue
        if verbose:
            print(f'  Contour {i}: accepted | center=({cx:.1f},{cy:.1f}) | major={MA:.1f} minor={ma:.1f} | angle={angle:.1f}° | error={mean_err:.3f}')
        ellipses.append((ellipse, area, mean_err))

    # return only ellipse tuples
    # optionally save contour overlay
    if debug_dir:
        cont_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(cont_img, contours, -1, (0, 0, 255), 1)
        cv2.imwrite(os.path.join(debug_dir, '08_contours.png'), cont_img)

    return [(e[0]) for e in ellipses]


def draw_and_save_results(gray: np.ndarray, ellipses: List[Tuple], out_path: str) -> None:
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for e in ellipses:
        cv2.ellipse(out, e, (0, 255, 0), 1)
    cv2.imwrite(out_path, out)


def save_csv(ellipses: List[Tuple], csv_path: str) -> None:
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['cx', 'cy', 'major', 'minor', 'angle_deg'])
        for e in ellipses:
            (cx, cy), (MA, ma), angle = e
            writer.writerow([float(cx), float(cy), float(MA), float(ma), float(angle)])


def main():
    parser = argparse.ArgumentParser(description='Detect ellipses in a grayscale image.')
    parser.add_argument('image', help='Path to input image (grayscale or color).')
    parser.add_argument('--out', help='Out image path with drawn ellipses', default='ellipses_out.png')
    parser.add_argument('--csv', help='CSV output path (ellipse params)', default='ellipses.csv')
    parser.add_argument('--min-area', type=int, default=50, help='Minimum contour area to consider')
    parser.add_argument('--no-separate', dest='separate', action='store_false', help='Disable watershed separation')
    parser.add_argument('--debug', action='store_true')
    # preprocessing options
    parser.add_argument('--clahe', dest='clahe', action='store_true', help='Apply CLAHE contrast enhancement')
    parser.add_argument('--clahe-clip', type=float, default=2.0, help='CLAHE clipLimit')
    parser.add_argument('--clahe-tile', type=int, default=8, help='CLAHE tileGridSize (square)')
    parser.add_argument('--tophat', dest='tophat', action='store_true', help='Apply morphological top-hat')
    parser.add_argument('--tophat-kernel', type=int, default=15, help='Top-hat kernel size (odd)')
    parser.add_argument('--adaptive', dest='adaptive', action='store_true', help='Use adaptive threshold instead of Otsu')
    parser.add_argument('--adaptive-block', type=int, default=51, help='Adaptive threshold blockSize (odd)')
    parser.add_argument('--adaptive-C', type=int, default=7, help='Adaptive threshold constant C')
    parser.add_argument('--invert', dest='invert', action='store_true', help='Invert binary (for dark objects on bright background)')
    parser.add_argument('--verbose', dest='verbose', action='store_true', help='Print per-contour detection details')
    parser.add_argument('--fit-error-threshold', type=float, default=3.0, help='Max algebraic fit error to accept (default 3.0)')
    args = parser.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f'Error: could not read image: {args.image}', file=sys.stderr)
        sys.exit(2)

    debug_dir = None
    if args.debug:
        base = os.path.splitext(os.path.basename(args.out))[0]
        debug_dir = os.path.join(os.path.dirname(args.out) or '.', base + '_debug')

    ellipses = detect_ellipses(
        img,
        min_area=args.min_area,
        separation=args.separate,
        debug_dir=debug_dir,
        use_clahe=args.clahe,
        clahe_clip=args.clahe_clip,
        clahe_tile=args.clahe_tile,
        use_adaptive=args.adaptive,
        adaptive_block=args.adaptive_block,
        adaptive_C=args.adaptive_C,
        use_tophat=args.tophat,
        tophat_kernel=args.tophat_kernel,
        invert=args.invert,
        verbose=args.verbose,
        fit_error_threshold=args.fit_error_threshold,
    )
    draw_and_save_results(img, ellipses, args.out)
    save_csv(ellipses, args.csv)

    print(f'Detected {len(ellipses)} ellipses. Saved image to {args.out} and CSV to {args.csv}')


if __name__ == '__main__':
    main()


