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
refocusOptPlaneChooseROI(holo_filter, zextr, filenameHolo, ref_filter, applyCoolChic)
    Refocuses to optimal plane, selects ROI, extracts phase and
    intensity for hologram and reference, saves amplitude and phase.
 
showIntensityPhase(phase, intensity, phase_ref, ref_intensity)
    Displays intensity and phase of hologram and reference
    in a 2x2 subplot with spatial coordinates. Returns the spatial
    coordinates used for the plots.
 
phaseUnwrapping(phase, phase_ref, filenameHolo)
    Unwraps phase of hologram and reference, applies Gaussian
    smoothing and computes phase difference. Saves all results.
 
grabcutSegmentation(phase_dif, filenameHolo)
    Segments fiber from background using GrabCut algorithm.
    Displays fiber and background masks. Returns the background mask.
 
createAjdustedPlane(phase_dif, mask_bg)
    Fits a plane to the background pixels using least squares.
 
applyPlane(phase_dif, a, b, c)
    Subtracts the fitted plane from the full phase map.
 
showCorrectedDifference(phase_dif, phase_corr, xxc, yyc)
    Displays original and plane-corrected phase difference
    side by side with colorbars.
 
showPhaseUnwrapRes(xxc, yyc, phase_corr)
    Plots the 3D OPD (Optical Path Difference) surface profile
    from the corrected phase map. Returns the OPD conversion factor
    and meshgrids reused by the denoising plot.
 
============================================================
'''

# =============================================================================================
#%% **************************************************
# STEP 5 - Phase Unwrapping and Background Correction
# ****************************************************
def refocusOptPlaneChooseROI(recParams, holo_filter, zextr, ref_filter=None, ref_path=None, roi_info=None, roiStandart=True):
    '''
    refocuses the hologram (and its reference) to the optimal z plane found
    in Step 4, lets the user choose a ROI (or reuses a previously saved one
    when applyCoolChic is True) and extracts phase and intensity for both
 
    Parameters
    ----
    holo_filter : ndarray
        the hologram in its complex form (with the +1 order isolated)
    zextr : float
        optimal propagation distance in mm, found in propagationOnZ
    filenameHolo : str
        name of the fiber that the hologram belongs to
    ref_filter : ndarray
        default = None, the reference hologram spectrum with only the +1
        order info; if None, it's loaded from disk (saved earlier by
        autoOrderSelect)
    lambda_now : str
        default = None, indicates the lambda parameter used in the
        compression, only relevant when applyCoolChic is True
    applyCoolChic : boolean
        default = False, if True reuses the ROI saved by a previous run
        instead of asking the user to select one again
 
    Returns
    ----
    phase : ndarray
        wrapped phase of the hologram ROI
    intensity : ndarray
        intensity of the hologram ROI
    phase_ref : ndarray
        wrapped phase of the reference ROI
    ref_intensity : ndarray
        intensity of the reference ROI
    '''

    if ref_filter is None:
        ref_filter = np.load(ref_path)

    # Refocusing to the optimum plane
    output = numProp.angular_spectrum(holo_filter, zextr*1.0e-3, recParams.wavelength, recParams.dx, recParams.dx)
    ref_output = numProp.angular_spectrum(ref_filter, zextr*1.0e-3, recParams.wavelength, recParams.dx, recParams.dx)


    if roi_info is None:
        intensity_view = utils.intensity(output, False)

        if roiStandart:
            rmin, rmax, cmin, cmax = applyStandartROI(intensity=intensity_view)
        else:
            #usar a função de roi fixe
            rmin, rmax, cmin, cmax = select_roi_opencv(intensity_view)

        info = {"rmin": int(rmin), "rmax": int(rmax), "cmin": int(cmin), "cmax": int(cmax)}
    else:
        info = dict(roi_info)
        rmin, rmax, cmin, cmax = (int(roi_info[k]) for k in ("rmin", "rmax", "cmin", "cmax"))
    
                  
    # Extrair ROI
    holo_roi = output[rmin:rmax, cmin:cmax]
    ref_roi  = ref_output[rmin:rmax, cmin:cmax]

    # Phase
    phase = utils.phase(holo_roi)
    phase_ref = utils.phase(ref_roi)

    # Intensity
    intensity = utils.intensity(holo_roi, False)
    ref_intensity = utils.intensity(ref_roi, False)

    return phase, intensity, phase_ref, ref_intensity, info

def showIntensityPhase(recParams, phase, intensity, phase_ref, ref_intensity):  
    '''
    shows intensity and phase of hologram and reference in a 2x2 subplot
    with spatial coordinates
 
    Parameters
    ----
    phase : ndarray
        wrapped phase of the hologram ROI
    intensity : ndarray
        intensity of the hologram ROI
    phase_ref : ndarray
        wrapped phase of the reference ROI
    ref_intensity : ndarray
        intensity of the reference ROI
 
    Returns
    ----
    xxc : ndarray
        x spatial coordinates (µm), reused by the later phase plots
    yyc : ndarray
        y spatial coordinates (µm), reused by the later phase plots
    '''

    
    # --------------------------------
    # Show Hologram and Reference
    # --------------------------------
    # Coordenadas Espaciais para o Gráfico
    Mc, Nc = phase.shape
    xxc = recParams.dx * (np.arange(Nc) - Nc/2)
    yyc = recParams.dx * (np.arange(Mc) - Mc/2)
    um_unit_scale = 1.0e6          
    obj_scale = um_unit_scale * (recParams.mtransv**(-1))
    xxc *= obj_scale
    yyc *= obj_scale

    plt.figure(figsize=(10,8))
    # --------------------------------
    # Hologram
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
    # Reference
    # --------------------------------
    plt.subplot(2,2,3)
    plt.imshow(ref_intensity,
                extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]])
    plt.xlabel("x (mm)")
    plt.ylabel("y (mm)")
    plt.title("Reference Intensity")
    plt.gca().set_aspect('equal')
    plt.gray()

    # --------------------------------
    # Contrast hologram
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
# EN: Unwrap phase of hologram and reference
# PT: Desenrolar a fase do holograma e referência

def phaseUnwrapping(phase, phase_ref):
    '''
    unwraps the phase of hologram and reference, applies a light Gaussian
    smoothing to each, and computes the phase difference between them.
    Saves the wrapped phase, both unwrapped versions and the difference
 
    Parameters
    ----
    phase : ndarray
        wrapped phase of the hologram ROI
    phase_ref : ndarray
        wrapped phase of the reference ROI
    filenameHolo : str
        name of the fiber that the hologram belongs to
    lambda_now : str
        default = None, indicates the lambda parameter used in the
        compression, only relevant when applyCoolChic is True
    applyCoolChic : boolean
        default = False, changes the save folder to the coolchic results
        folder for the given lambda_now
 
    Returns
    ----
    phase_dif : ndarray
        unwrapped phase difference between hologram and reference
    '''
    
    print("Starting phase unwrapping... / A iniciar unwrapping...")

    unwrp_phase_og = ski.restoration.unwrap_phase(phase)
    unwrp_phase = cv2.GaussianBlur(unwrp_phase_og, (0,0), 0.5)

    unwrp_phase_ref = ski.restoration.unwrap_phase(phase_ref)
    unwrp_phase_ref = cv2.GaussianBlur(unwrp_phase_ref, (0,0), 0.5)

    # Phase difference
    phase_dif = unwrp_phase - unwrp_phase_ref
  
    return unwrp_phase_og, unwrp_phase, phase_dif

# ------------------------------------------
# 5.2 - Fiber segmentation using GrabCut
# ------------------------------------------

def _load_or_create_mask(name, image, ref_dir, applyCoolChic, create_fn):
    """Referência: cria (interativo) e guarda. Cool-Chic: carrega a da referência."""
    path = os.path.join(ref_dir, name)

    if applyCoolChic:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} não encontrado. Corre a referência primeiro!")
        mask = np.load(path)
        if mask.shape != image.shape:
            raise ValueError(f"{name}: {mask.shape} != {image.shape}. Refaz a referência.")
    else:
        mask = create_fn(image)
        np.save(path, mask)
    return mask


def _show_plane_check(phase_dif, phase_corr, coarse_fiber):
    """Mostra a região escolhida e se o fundo ficou plano depois da correção."""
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
    ax[2].set_title("Só o fundo corrigido (escala 1–99%)")
    fig.colorbar(im, ax=ax[2], shrink=0.6)
    plt.tight_layout()
    plt.show()

    print(f"Fundo: std antes = {phase_dif[bg].std():.4f} rad | "
          f"std depois = {phase_corr[bg].std():.4f} rad | "
          f"média depois = {phase_corr[bg].mean():.2e}")


def planeCorrection(phase_dif, ref_dir, applyCoolChic, show=None):
    """Região grosseira da fibra -> ajusta o plano ao fundo -> subtrai o plano."""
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
    """GrabCut sobre a fase já corrigida. Devolve mask_bg (1 = fundo)."""
    mask_fiber = _load_or_create_mask("mask_fiber.npy", phase_corr, ref_dir,
                                  applyCoolChic,
                                  partial(segment_fiber_grabcut, shape="polygon"))
    mask_bg = 1 - mask_fiber

    if not applyCoolChic:
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        im = ax[0].imshow(phase_corr, cmap='viridis')
        ax[0].contour(mask_fiber, levels=[0.5], colors='r', linewidths=1)
        ax[0].set_title("phase_corr + contorno da máscara final")
        fig.colorbar(im, ax=ax[0], shrink=0.6)
        ax[1].imshow(mask_fiber, cmap='gray')
        ax[1].set_title("Máscara da fibra")
        plt.tight_layout()
        plt.show()

    return mask_bg

# ------------------------------------------
# 5.3 - Plane fitting using background mask
# ------------------------------------------
# EN: Fit plane using ONLY background pixels
# PT: Ajustar plano usando APENAS fundo

def createAjdustedPlane(phase_dif, mask_bg):
    '''
    fits a plane z = a*x + b*y + c to the phase using only the background
    pixels (as given by mask_bg), via least squares
 
    Parameters
    ----
    phase_dif : ndarray
        unwrapped phase difference map
    mask_bg : ndarray
        binary background mask (1 = background pixel, 0 = fiber pixel)
 
    Returns
    ----
    a : float
        plane coefficient for x
    b : float
        plane coefficient for y
    c : float
        plane offset
    '''
    
    ny, nx = phase_dif.shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))

    Xf = X[mask_bg == 1]
    Yf = Y[mask_bg == 1]
    Zf = phase_dif[mask_bg == 1]

    A = np.column_stack((Xf, Yf, np.ones_like(Xf)))

    coeffs, _, _, _ = np.linalg.lstsq(A, Zf, rcond=None)
    a, b, c = coeffs

    print(f"Plane fit / Plano ajustado: z = {a:.3e}x + {b:.3e}y + {c:.3e}")

    return a, b, c

# ------------------------------------------
# 5.4 - Apply plane correction to full image
# ------------------------------------------
# EN: Apply fitted plane to full phase map
# PT: Aplicar plano ajustado à imagem completa
def applyPlane(phase_dif, a, b, c):
    '''
    subtracts the background plane fitted in createAjdustedPlane from the
    full phase difference map, removing the linear background tilt
 
    Parameters
    ----
    phase_dif : ndarray
        unwrapped phase difference map
    a : float
        plane coefficient for x
    b : float
        plane coefficient for y
    c : float
        plane offset
 
    Returns
    ----
    phase_corr : ndarray
        plane-corrected phase difference map
    '''
    
    ny_full, nx_full = phase_dif.shape
    X_full, Y_full = np.meshgrid(np.arange(nx_full), np.arange(ny_full))

    plane = a * X_full + b * Y_full + c
    phase_corr = phase_dif - plane

    return phase_corr
# ------------------------------------------
# 5.5 - Visualization
# ------------------------------------------
# EN: Compare original and corrected phase
# PT: Comparar fase original e corrigida
def showCorrectedDifference(phase_dif, phase_corr, xxc, yyc):
    '''
    displays the original and plane-corrected phase difference maps side
    by side, each with its own colorbar
 
    Parameters
    ----
    phase_dif : ndarray
        unwrapped phase difference map, before plane correction
    phase_corr : ndarray
        plane-corrected phase difference map
    xxc : ndarray
        x spatial coordinates (µm) used for the plots
    yyc : ndarray
        y spatial coordinates (µm) used for the plots
    '''

    plt.figure(figsize=(10,5))

    plt.subplot(1,2,1)
    plt.imshow(phase_dif, extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]],cmap='viridis')
    plt.title("Phase difference / Diferença de fase")
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.gca().set_aspect('equal')
    plt.colorbar(shrink=0.4)

    plt.subplot(1,2,2)
    plt.imshow(phase_corr, extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]],cmap='viridis')
    plt.title("Plane corrected / Correção por plano")
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.gca().set_aspect('equal')
    plt.colorbar(shrink=0.4)

    plt.tight_layout()
    plt.show()

# =============================================================================================
# Save unwrapped phase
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
    '''
    plots the 3D OPD (Optical Path Difference) surface profile from the
    plane-corrected phase map, converting phase to optical path difference
    using the glycerin/cellulose refractive index contrast
 
    Parameters
    ----
    xxc : ndarray
        x spatial coordinates (µm) used for the plot
    yyc : ndarray
        y spatial coordinates (µm) used for the plot
    phase_corr : ndarray
        plane-corrected phase difference map
 
    Returns
    ----
    factor_k0 : float
        conversion factor from phase (rad) to optical path difference (µm)
    X : ndarray
        meshgrid built from xxc, reused by showDenoisingRes
    Y : ndarray
        meshgrid built from yyc, reused by showDenoisingRes
    '''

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
    ax.set_zlabel('DPO (µm)')
    ax.set_box_aspect([1, 0.5, 0.3])
    ax.view_init(elev=70, azim=70)

    #  Colorbar with label
    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    cbar.ax.set_title(r'$\mathrm{OPD}\ (\mu \mathrm{m})$', pad=10)
    plt.show()

    return factor_k0, X, Y
