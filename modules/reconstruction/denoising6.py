#%% Hologram Reconstruction Routine for Lloyd Mirror Common Path DHM
import os, time, re

import importlib
from pyDHM import utils
importlib.reload(utils)
from pyDHM import numProp
importlib.reload(numProp)

from skimage.restoration import denoise_nl_means
import skimage as ski

from matplotlib.ticker import MultipleLocator
from matplotlib import pyplot as plt

# Interactive file importing
import tkinter as tk
from tkinter import filedialog
from scipy.io import loadmat

from functools import partial

import cv2
import numpy as np

from modules.utils.recState import ReconstructionParams, ReconstructionState
from modules.utils.roi import applyStandartROI
from modules.utils.segmentation import (segment_fiber_grabcut_seeds, segment_fiber_grabcut,
                                  select_region_mask, pad_for_segmentation, unpad_from_segmentation)
import modules.utils.orderDetect as aod
import modules.utils.compUtils as cd
import modules.utils.processUtils as procUtils

'''
============================================================
FUNCTION INDEX
============================================================
 
STEP 6 - Phase Denoising
-------------------------
phaseDenoising(phase_corr, opt=1)
    Denoises the phase map using either non-local means (opt=1)
    or bilateral filter (opt=2).
 
showDenoisingRes(phase_denoised, factor_k0, X, Y, xxc, yyc, filenameHolo, lambda_now=None, applyCoolChic=False)
    Displays denoised OPD as both 3D surface and 2D map side by side.
    Saves the figure to the appropriate folder.
 
============================================================
'''


# ============================================================================================
#%% **************************************************
# ETAPA 6 - Remoção de ruído da fase
# ****************************************************
# ..........................................
# 6.1 - Aplicar um dos dois métodos de remoção de ruído
# ..........................................
def phaseDenoising(phase_corr, opt=1):
    '''
    denoises the plane-corrected phase map using either non-local means
    (opt=1) or a bilateral filter (opt=2)
 
    Parameters
    ----
    phase_corr : ndarray
        plane-corrected phase difference map
    opt : int
        default = 1, denoising method to use: 1 = non-local means,
        2 = bilateral filter
 
    Returns
    ----
    phase_denoised : ndarray
        denoised phase map
    '''

    
    match opt:
        case 1:
            phase_denoised = denoise_nl_means(
                phase_corr,
                h=0.5,
                patch_size=50,
                patch_distance=20
            )
        case 2:
            phase_denoised = cv2.bilateralFilter(
                phase_corr.astype(np.float32),
                d=51,               # tamanho da vizinhança
                sigmaColor=0.2,    # sensível à diferença de fase
                sigmaSpace=30      # suavização espacial
            )

    return phase_denoised

#%% .............................
# 6.2 - Representar os resultados da remoção de ruído
# .............................
def showDenoisingRes(phase_denoised, factor_k0, X, Y, xxc, yyc, filenameHolo, filepath):
    '''
    plots the denoised OPD as a 3D surface and a 2D map side by side, and
    saves the resulting figure to disk
 
    Parameters
    ----
    phase_denoised : ndarray
        denoised phase map, from phaseDenoising
    factor_k0 : float
        conversion factor from phase (rad) to optical path difference (µm),
        from showPhaseUnwrapRes
    X : ndarray
        meshgrid used for the 3D surface plot, from showPhaseUnwrapRes
    Y : ndarray
        meshgrid used for the 3D surface plot, from showPhaseUnwrapRes
    xxc : ndarray
        x spatial coordinates (µm) used for the 2D map
    yyc : ndarray
        y spatial coordinates (µm) used for the 2D map
    filenameHolo : str
        name of the fiber that the hologram belongs to
    lambda_now : str
        default = None, indicates the lambda parameter used in the
        compression, only relevant when applyCoolChic is True
    applyCoolChic : boolean
        default = False, changes the save folder to the coolchic results
        folder for the given lambda_now
    '''

    optThickness = phase_denoised * factor_k0

    # Criar figura com dois subplots
    fig = plt.figure(figsize=(12, 5))

    # --------------------------------
    # Gráfico 3D (à esquerda)
    # 3D gráfico (à esquerda)
    # --------------------------------
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')

    surf = ax1.plot_surface(X, Y, optThickness,
                            cmap='viridis',
                            edgecolor='none')

    ax1.set_title('3D OPD Profile (DHM)')
    ax1.set_xlabel('x (µm)')
    ax1.set_ylabel('y (µm)')
    ax1.set_zlabel('DPO (µm)')
    ax1.set_box_aspect([1, 1, 0.2])
    ax1.view_init(elev=45, azim=45)

    # Barra de cores associada apenas ao gráfico 3D
    cbar = fig.colorbar(surf, ax=ax1, shrink=0.6, aspect=10)
    cbar.ax.set_title(r'$\mathrm{OPD}\ (\mu \mathrm{m})$', pad=10)

    # --------------------------------
    # Gráfico 2D (à direita)
    # Gráfico 2D (à direita)
    # --------------------------------
    ax2 = fig.add_subplot(1, 2, 2)

    im = ax2.imshow(optThickness, cmap='viridis',
                    extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]])

    ax2.set_title('2D OPD Map')
    ax2.set_xlabel('x (µm)')
    ax2.set_ylabel('y (µm)')
    ax2.set_aspect('equal')

    # Barra de cores do gráfico 2D separada
    cbar2 = fig.colorbar(im, ax=ax2, shrink=0.6)
    cbar2.ax.set_title(r'$\mathrm{OPD}\ (\mu \mathrm{m})$', pad=10)

    # Ajustar layout
    plt.tight_layout()

    plt.savefig(os.path.join(filepath, f"3d-{filenameHolo}.png"))
    plt.show()
