#%% Hologram Reconstruction Routine for Lloyd Mirror Common Path DHM
import os, cv2

import importlib
from pyDHM import utils
importlib.reload(utils)
from pyDHM import numProp
importlib.reload(numProp)

import skimage as ski
from matplotlib import pyplot as plt
from functools import partial
import numpy as np

from modules.utils.segmentation import (segment_fiber_grabcut_seeds, segment_fiber_grabcut,
                                  select_region_mask, pad_for_segmentation, unpad_from_segmentation)
from modules.utils.roi import select_roi_opencv, applyStandartROI

'''
============================================================
FUNCTION INDEX
============================================================

STEP 5 - Phase Unwrapping & Background Correction
---------------------------------------------------
refocusOptPlaneChooseROI(recParams, holo_filter, zextr, ref_filter=None, ref_path=None, roi_info=None, roiStandart=True)
    Refocuses hologram and reference to the optimal plane, selects or
    reuses an ROI, and extracts phase and intensity for both. Requires
    ref_path when ref_filter is not supplied.

showIntensityPhase(recParams, phase, intensity, phase_ref, ref_intensity)
    Displays hologram and reference intensity/phase in a 2x2 subplot
    and returns the spatial coordinates (µm).

phaseUnwrapping(phase, phase_ref)
    Unwraps hologram and reference phase, applies Gaussian smoothing,
    and returns the raw unwrapped phase, smoothed phase, and difference.

_load_or_create_mask(name, image, ref_dir, applyCoolChic, create_fn)
    Creates and saves a mask on the reference run, or loads it from
    disk when applyCoolChic is True.

_show_plane_check(phase_dif, phase_corr, coarse_fiber)
    Plots before/after plane correction alongside the corrected background
    to visually verify flatness.

planeCorrection(phase_dif, ref_dir, applyCoolChic, show=None)
    Selects/loads a coarse fiber mask, fits a plane to the background,
    and subtracts it from the phase difference map.

grabcutSegmentation(phase_corr, ref_dir, applyCoolChic)
    Runs GrabCut on the plane-corrected phase map (or loads the saved
    mask) and returns the binary background mask.

createAjdustedPlane(phase_dif, mask_bg)
    Fits a plane (z = a*x + b*y + c) to background pixels via least squares.

applyPlane(phase_dif, a, b, c)
    Subtracts the fitted plane from the full phase map.

showCorrectedDifference(phase_dif, phase_corr, xxc, yyc)
    Displays original and plane-corrected phase difference side by side.

showPhaseUnwrapRes(recParams, xxc, yyc, phase_corr)
    Plots the 3D OPD surface profile from the corrected phase map and
    returns the conversion factor and meshgrids.

============================================================
'''

# =============================================================================================
#%% **************************************************
# STEP 5 - Phase Unwrapping and Background Correction
# ****************************************************
def refocusOptPlaneChooseROI(recParams, holo_filter, zextr, ref_filter=None, ref_path=None, roi_info=None, roiStandart=True):
    """
    Refocuses hologram and reference to the optimal z plane, selects/reuses an ROI, and extracts phase and intensity.

    Args:
        recParams (ReconstructionParams): Reconstruction parameters (wavelength, dx).
        holo_filter (ndarray): Complex hologram with the +1 order isolated.
        zextr (float): Optimal propagation distance (mm).
        ref_filter (ndarray, optional): Filtered reference hologram. If None, it is loaded from ref_path.
        ref_path (str, optional): Path to saved reference array (.npy), required when ref_filter is None.
        roi_info (dict, optional): Pre-defined ROI bounds ('rmin', 'rmax', 'cmin', 'cmax').
        roiStandart (bool, optional): If True, applies standard ROI; otherwise opens manual selection. Defaults to True.

    Returns:
        tuple:
            - phase (ndarray): Wrapped phase of the hologram ROI.
            - intensity (ndarray): Intensity of the hologram ROI.
            - phase_ref (ndarray): Wrapped phase of the reference ROI.
            - ref_intensity (ndarray): Intensity of the reference ROI.
            - info (dict): ROI bounds used.
    """

    if ref_filter is None:
        if ref_path is None:
            raise ValueError("Provide ref_filter or ref_path.")
        ref_filter = np.load(ref_path)

    # Refocagem no plano ótimo
    output = numProp.angular_spectrum(holo_filter, zextr*1.0e-3, recParams.wavelength, recParams.dx, recParams.dx)
    ref_output = numProp.angular_spectrum(ref_filter, zextr*1.0e-3, recParams.wavelength, recParams.dx, recParams.dx)


    if roi_info is None:
        intensity_view = utils.intensity(output, False)

        if roiStandart:
            rmin, rmax, cmin, cmax = applyStandartROI(intensity=intensity_view)
        else:
            # Usar a função de ROI fixa
            rmin, rmax, cmin, cmax = select_roi_opencv(intensity_view)

        info = {"rmin": int(rmin), "rmax": int(rmax), "cmin": int(cmin), "cmax": int(cmax)}
    else:
        info = dict(roi_info)
        rmin, rmax, cmin, cmax = (int(roi_info[k]) for k in ("rmin", "rmax", "cmin", "cmax"))
    
                  
    # Extrair a ROI
    holo_roi = output[rmin:rmax, cmin:cmax]
    ref_roi  = ref_output[rmin:rmax, cmin:cmax]

    # Fase
    phase = utils.phase(holo_roi)
    phase_ref = utils.phase(ref_roi)

    # Intensidade
    intensity = utils.intensity(holo_roi, False)
    ref_intensity = utils.intensity(ref_roi, False)

    return phase, intensity, phase_ref, ref_intensity, info

def showIntensityPhase(recParams, phase, intensity, phase_ref, ref_intensity):  
    """
    Displays intensity and phase of hologram and reference in a 2x2 subplot.

    Args:
        recParams (ReconstructionParams): Reconstruction parameters (dx, mtransv).
        phase (ndarray): Wrapped phase of the hologram ROI.
        intensity (ndarray): Intensity of the hologram ROI.
        phase_ref (ndarray): Wrapped phase of the reference ROI.
        ref_intensity (ndarray): Intensity of the reference ROI.

    Returns:
        tuple:
            - xxc (ndarray): X spatial coordinates (µm).
            - yyc (ndarray): Y spatial coordinates (µm).
    """
    
    # --------------------------------
    # Mostrar o holograma e a referência
    # --------------------------------
    # Coordenadas espaciais do gráfico
    Mc, Nc = phase.shape
    xxc = recParams.dx * (np.arange(Nc) - Nc/2)
    yyc = recParams.dx * (np.arange(Mc) - Mc/2)
    um_unit_scale = 1.0e6          
    obj_scale = um_unit_scale * (recParams.mtransv**(-1))
    xxc *= obj_scale
    yyc *= obj_scale

    plt.figure(figsize=(10,8))
    # --------------------------------
    # Holograma
    # --------------------------------
    plt.subplot(2,2,1)
    plt.imshow(intensity,
            extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]])
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.title("Hologram Intensity")
    plt.gca().set_aspect('equal')
    plt.gray()


    plt.subplot(2,2,2)
    plt.imshow(phase,
            extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]])
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.title("Hologram Phase")
    plt.gca().set_aspect('equal')
    plt.gray()

    # --------------------------------
    # Referência
    # --------------------------------
    plt.subplot(2,2,3)
    plt.imshow(ref_intensity,
                extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]])
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.title("Reference Intensity")
    plt.gca().set_aspect('equal')
    plt.gray()

    # --------------------------------
    # Holograma de contraste
    # --------------------------------
    plt.subplot(2,2,4)
    plt.imshow(phase_ref,
            extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]])
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.title("Reference Phase")
    plt.gca().set_aspect('equal')
    plt.gray()

    plt.tight_layout()
    plt.show()

    return xxc, yyc

# ------------------------------------------
# 5.1 - Phase unwrapping
# ------------------------------------------
# Desenrolar a fase do holograma e da referência

def phaseUnwrapping(phase, phase_ref):
    """
    Unwraps hologram and reference phase, smooths both with a Gaussian filter, and computes their difference.

    Args:
        phase (ndarray): Wrapped phase of the hologram ROI.
        phase_ref (ndarray): Wrapped phase of the reference ROI.

    Returns:
        tuple:
            - unwrp_phase_og (ndarray): Raw unwrapped hologram phase.
            - unwrp_phase (ndarray): Gaussian-smoothed unwrapped hologram phase.
            - phase_dif (ndarray): Phase difference (hologram minus reference).
    """
    
    print("Starting phase unwrapping...")

    unwrp_phase_og = ski.restoration.unwrap_phase(phase)
    unwrp_phase = cv2.GaussianBlur(unwrp_phase_og, (0,0), 0.5)

    unwrp_phase_ref = ski.restoration.unwrap_phase(phase_ref)
    unwrp_phase_ref = cv2.GaussianBlur(unwrp_phase_ref, (0,0), 0.5)

    # Diferença de fase
    phase_dif = unwrp_phase - unwrp_phase_ref
  
    return unwrp_phase_og, unwrp_phase, phase_dif

# ------------------------------------------
# 5.2 - Fiber segmentation using GrabCut
# ------------------------------------------

def _load_or_create_mask(name, image, ref_dir, applyCoolChic, create_fn):
    """
    Creates and saves a mask on the reference run, or loads the saved mask for Cool-Chic runs.

    Args:
        name (str): Mask filename (e.g., 'mask_coarse.npy').
        image (ndarray): Reference image used to create or validate mask shape.
        ref_dir (str): Directory storing reference masks.
        applyCoolChic (bool): If True, loads existing mask; otherwise creates and saves it.
        create_fn (callable): Function that generates the mask from image.

    Returns:
        ndarray: Loaded or newly created mask array.
    """    

    path = os.path.join(ref_dir, name)

    if applyCoolChic:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}. Run the reference step first.")
        mask = np.load(path)
        if mask.shape != image.shape:
            raise ValueError(f"{name}: mask shape {mask.shape} does not match image shape {image.shape}. Recreate the reference.")
    else:
        mask = create_fn(image)
        np.save(path, mask)
    return mask


def _show_plane_check(phase_dif, phase_corr, coarse_fiber):
    """
    Plots phase difference before/after plane correction and isolated background to verify flatness.

    Args:
        phase_dif (ndarray): Phase difference before plane correction.
        phase_corr (ndarray): Phase difference after plane correction.
        coarse_fiber (ndarray): Coarse binary fiber mask (1 = fiber, 0 = background).
    """

    bg = coarse_fiber == 0
    lo, hi = np.percentile(phase_corr[bg], [1, 99])

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for a, img, title in [(ax[0], phase_dif, "Antes (phase_dif) + região da fibra"),
                          (ax[1], phase_corr, "Depois (phase_corr) + região da fibra")]:
        im = a.imshow(img, cmap='viridis')
        a.contour(coarse_fiber, levels=[0.5], colors='r', linewidths=1)
        a.set_title(title)
        fig.colorbar(im, ax=a, shrink=0.6)

    im = ax[2].imshow(np.ma.masked_where(~bg, phase_corr), cmap='viridis', vmin=lo, vmax=hi)
    ax[2].set_title("Corrected background only (1–99% scale)")
    fig.colorbar(im, ax=ax[2], shrink=0.6)
    plt.tight_layout()
    plt.show()

    print(f"Background: std before = {phase_dif[bg].std():.4f} rad | "
          f"std after = {phase_corr[bg].std():.4f} rad | "
          f"mean after = {phase_corr[bg].mean():.2e}")


def planeCorrection(phase_dif, ref_dir, applyCoolChic, show=None):
    """
    Masks out the fiber, fits a plane to the background, and subtracts it from the phase difference map.

    Args:
        phase_dif (ndarray): Unwrapped phase difference map.
        ref_dir (str): Directory storing reference masks.
        applyCoolChic (bool): If True, reuses the saved coarse fiber mask.
        show (bool, optional): If True, displays verification plots. Defaults to not applyCoolChic.

    Returns:
        ndarray: Plane-corrected phase map.
    """

    coarse_fiber = _load_or_create_mask("mask_coarse.npy", phase_dif, ref_dir,
                                        applyCoolChic, partial(select_region_mask, shape="polygon"))
    mask_bg = 1 - coarse_fiber
    a, b, c = createAjdustedPlane(phase_dif, mask_bg)
    phase_corr = applyPlane(phase_dif, a, b, c)

    if show is None:
        show = not applyCoolChic          # só visualiza na referência
    if show:
        _show_plane_check(phase_dif, phase_corr, coarse_fiber)
    return phase_corr


def grabcutSegmentation(phase_corr, ref_dir, applyCoolChic):
    """
    Segments the fiber from the plane-corrected phase map using GrabCut (or loads the saved mask).

    Args:
        phase_corr (ndarray): Plane-corrected phase map.
        ref_dir (str): Directory storing reference masks.
        applyCoolChic (bool): If True, loads existing fiber mask instead of running GrabCut.

    Returns:
        ndarray: Binary background mask (1 = background, 0 = fiber).
    """

    mask_fiber = _load_or_create_mask("mask_fiber.npy", phase_corr, ref_dir,
                                  applyCoolChic,
                                  partial(segment_fiber_grabcut, shape="polygon"))
    mask_bg = 1 - mask_fiber

    if not applyCoolChic:
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        im = ax[0].imshow(phase_corr, cmap='viridis')
        ax[0].contour(mask_fiber, levels=[0.5], colors='r', linewidths=1)
        ax[0].set_title("Corrected phase with final mask contour")
        fig.colorbar(im, ax=ax[0], shrink=0.6)
        ax[1].imshow(mask_fiber, cmap='gray')
        ax[1].set_title("Fiber mask")
        plt.tight_layout()
        plt.show()

    return mask_bg

# ------------------------------------------
# 5.3 - Plane fitting using background mask
# ------------------------------------------
# Ajustar o plano usando APENAS os píxeis do fundo

def createAjdustedPlane(phase_dif, mask_bg):
    """
    Fits a plane (z = a*x + b*y + c) to background pixels via least squares.

    Args:
        phase_dif (ndarray): Unwrapped phase difference map.
        mask_bg (ndarray): Binary background mask (1 = background, 0 = fiber).

    Returns:
        tuple:
            - a (float): Plane slope along x.
            - b (float): Plane slope along y.
            - c (float): Plane offset.
    """
    
    ny, nx = phase_dif.shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))

    Xf = X[mask_bg == 1]
    Yf = Y[mask_bg == 1]
    Zf = phase_dif[mask_bg == 1]

    A = np.column_stack((Xf, Yf, np.ones_like(Xf)))

    coeffs, _, _, _ = np.linalg.lstsq(A, Zf, rcond=None)
    a, b, c = coeffs

    print(f"Plane fit: z = {a:.3e}x + {b:.3e}y + {c:.3e}")

    return a, b, c

# ------------------------------------------
# 5.4 - Apply plane correction to full image
# ------------------------------------------
# Aplicar o plano ajustado ao mapa de fase completo
def applyPlane(phase_dif, a, b, c):
    """
    Subtracts a fitted plane from the full phase difference map.

    Args:
        phase_dif (ndarray): Unwrapped phase difference map.
        a (float): Plane slope along x.
        b (float): Plane slope along y.
        c (float): Plane offset.

    Returns:
        ndarray: Plane-corrected phase map.
    """
    
    ny_full, nx_full = phase_dif.shape
    X_full, Y_full = np.meshgrid(np.arange(nx_full), np.arange(ny_full))

    plane = a * X_full + b * Y_full + c
    phase_corr = phase_dif - plane

    return phase_corr
# ------------------------------------------
# 5.5 - Visualization
# ------------------------------------------
# Comparar a fase original com a fase corrigida
def showCorrectedDifference(phase_dif, phase_corr, xxc, yyc):
    """
    Displays the original and plane-corrected phase difference maps side by side.

    Args:
        phase_dif (ndarray): Phase difference map before plane correction.
        phase_corr (ndarray): Phase difference map after plane correction.
        xxc (ndarray): X spatial coordinates (µm).
        yyc (ndarray): Y spatial coordinates (µm).
    """

    plt.figure(figsize=(10,5))

    plt.subplot(1,2,1)
    plt.imshow(phase_dif, extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]],cmap='viridis')
    plt.title("Phase difference")
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.gca().set_aspect('equal')
    plt.colorbar(shrink=0.4)

    plt.subplot(1,2,2)
    plt.imshow(phase_corr, extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]],cmap='viridis')
    plt.title("Plane-corrected phase")
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.gca().set_aspect('equal')
    plt.colorbar(shrink=0.4)

    plt.tight_layout()
    plt.show()

# =============================================================================================
# Guardar a fase desenrolada
# from scipy.io import savemat

# savemat("phase_corr.mat", {
#     "phase_corr": phase_corr_plane,
#     "xxc": xxc,
#     "yyc": yyc
# })
# =============================================================================================
#%% ---------------------------------------------------
# Hologram Phase Unwrapping Results (3D Plots)
# ---------------------------------------------------
def showPhaseUnwrapRes(recParams, xxc, yyc, phase_corr):    
    """
    Plots the 3D OPD surface profile from the corrected phase map.

    Args:
        recParams (ReconstructionParams): Reconstruction parameters (wavelength).
        xxc (ndarray): X spatial coordinates (µm).
        yyc (ndarray): Y spatial coordinates (µm).
        phase_corr (ndarray): Plane-corrected phase difference map.

    Returns:
        tuple:
            - factor_k0 (float): Conversion factor from phase (rad) to OPD (µm).
            - X (ndarray): X meshgrid for 3D plotting.
            - Y (ndarray): Y meshgrid for 3D plotting.
    """

    ir_glycerin = 1.4965
    ir_celullose = 1.46869

    X, Y = np.meshgrid(xxc, yyc)

    delta_n = np.abs(ir_glycerin - ir_celullose)
    factor_k0 = (1e6*recParams.wavelength/(2*np.pi*delta_n))
    optThickness = phase_corr * factor_k0

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, optThickness, cmap='viridis', edgecolor='none')

    ax.set_title('3D OPD Profile (DHM)')
    ax.set_xlabel('x (µm)')
    ax.set_ylabel('y (µm)')
    ax.set_zlabel('OPD (µm)')
    ax.set_box_aspect([1, 0.5, 0.3])
    ax.view_init(elev=70, azim=70)

    # Barra de cores com rótulo
    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    cbar.ax.set_title(r'$\mathrm{OPD}\ (\mu \mathrm{m})$', pad=10)
    plt.show()

    return factor_k0, X, Y
