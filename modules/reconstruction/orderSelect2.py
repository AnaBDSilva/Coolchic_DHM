#%% Hologram Reconstruction Routine for Lloyd Mirror Common Path DHM
import importlib
from pyDHM import utils
importlib.reload(utils)
from pyDHM import numProp
importlib.reload(numProp)

from matplotlib import pyplot as plt
import numpy as np
import modules.utils.orderDetect as aod


'''
============================================================
FUNCTION INDEX
============================================================
 
STEP 2 - Fourier Transform & Order Selection
---------------------------------------------
manualOrderSelection(u1, u1r)
    Applies FFT and lets the user manually select the +1 order
    via spatial filter selection.
 
showInitialHologramState(ft_holo, imgHolo, procHolo, procRef, u1)
    Displays hologram, reference, spectrum and contrast hologram
    in a 2x2 subplot with spatial/frequency coordinates.
 
autoOrderSelect(filenameHolo, u1, u1r, onlyOrderPlus1=True)
    Automatically locates and isolates the +1 diffraction order
    using thresholding and geometric detection.

============================================================
'''

# ****************************************************
# STEP 2 - Fourier Transform
# ****************************************************
def manualOrderSelection(u1, u1r):    
    '''
    applys FT to the hologram and then asks the user to select the order manually

    Parameters
    ----
    u1 : ndarray
        the hologram in its complex form after being pre-processed, or a constrast hologram
    u1r : ndarray
        the reference hologram in its complex form after being pre-processed
    
    Returns
    ----
    ft_holo : ndarray
        the hologram in the Fourier domain
    holo_filter : ndarray
        may contain either just plus one order, or the full hologram with only the plus one order info
    ref_filter : ndarray
        the full reference hologram with only the order plus one info 
    '''
    # FFT para obter o espectro do holograma
    ft_holo = utils.FT(u1)

    holo_filter, x, y, w, h = utils.sfmr(u1, True)
    # Aplicar o filtro espacial à referência:
    ref_filter, x, y, w, h = utils.sfmr(u1r, False, (x, y, w, h))

    return ft_holo, holo_filter, ref_filter

    
def showInitialHologramState(recParams, ft_holo, imgHolo, procHolo, procRef, u1):
    '''
    show the hologram, the reference, the hologram spectrum and the contrast hologram

    Parameters
    ----
    ft_holo : ndarray
        the hologram in the Fourier domain
    imgHolo : ndarray
        the hologram in its complex form
    procHolo : ndarray
        the hologram in its complex form after being pre-processed
    procRef : ndarray
        the reference hologram in its complex form after being pre-processed
    u1 : ndarray
        the hologram in its complex form after being pre-processed, or a constrast hologram
    ----
    '''
    M0, N0 = imgHolo.shape
    M, N = u1.shape
    ft_holo_int = utils.intensity(ft_holo, True)
    
    if recParams.decmt:
        r0 = int(np.floor((M - M0/2) / 2))
        r1 = int(np.floor((M + M0/2) / 2))
        c0 = int(np.floor((N - N0/2) / 2))
        c1 = int(np.floor((N + N0/2) / 2))
    else:
        r0 = int(np.floor((M - M0) / 2))
        r1 = int(np.floor((M + M0) / 2))
        c0 = int(np.floor((N - N0) / 2))
        c1 = int(np.floor((N + N0) / 2))
    
    # Recortar para o tamanho correto para representação gráfica
    procHoloc  = procHolo[r0:r1, c0:c1]
    procRefc  = procRef[r0:r1, c0:c1]
    u1c  = u1[r0:r1, c0:c1]
    ft_holo_intc = ft_holo_int[r0:r1, c0:c1]

    # Coordenadas espaciais
    Mc, Nc = procHoloc.shape

    xxc = recParams.dx * (np.arange(Nc) - Nc/2)
    yyc = recParams.dx * (np.arange(Mc) - Mc/2)

    um_unit_scale = 1.0e6          # metros → micrómetros
    obj_scale = um_unit_scale * (recParams.mtransv**(-1))

    xxc *= obj_scale
    yyc *= obj_scale

    dy = recParams.dx
    Lxx = Nc * recParams.dx
    Lyy = Mc * dy

    # Coordenadas de frequência:
    # fx = np.fft.fftshift(np.fft.fftfreq(Nc, d=dx))
    # fy = np.fft.fftshift(np.fft.fftfreq(Mc, d=dy))

    fx = np.arange(-1/(2*recParams.dx), 1/(2*recParams.dx), 1/Lxx)
    fy = np.arange(-1/(2*dy), 1/(2*dy), 1/Lyy)

    # Garantir que os comprimentos coincidem exatamente (importante para a estabilidade numérica)
    fx = fx[:Nc]
    fy = fy[:Mc]

    fx *= 1e-3   # ciclos/m → ciclos/mm
    fy *= 1e-3

    # --------------------------------
    # Mostrar o holograma e a referência
    # --------------------------------

    plt.figure(figsize=(8,6))
    # --------------------------------
    # Holograma
    # --------------------------------
    plt.subplot(2,2,1)
    plt.imshow(np.abs(procHoloc)**0.5,
            extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]])
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.title("Hologram")
    plt.gca().set_aspect('equal')
    plt.gray()

    # --------------------------------
    # Referência
    # --------------------------------
    plt.subplot(2,2,2)
    plt.imshow(np.abs(procRefc)**0.5,
            extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]])
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.title("Reference")
    plt.gca().set_aspect('equal')
    plt.gray()

    # --------------------------------
    # Espectro
    # --------------------------------
    plt.subplot(2,2,3)
    plt.imshow(ft_holo_intc**0.5,
            extent=[fx[0], fx[-1], fy[-1], fy[0]])
    plt.xlabel("fx (cpmm)")
    plt.ylabel("fy (cpmm)")
    plt.title("Hologram spectrum")
    plt.gca().set_aspect('equal')
    plt.gray()

    # --------------------------------
    # Holograma de contraste
    # --------------------------------
    plt.subplot(2,2,4)
    plt.imshow(np.abs(u1c)**0.5,
            extent=[xxc[0], xxc[-1], yyc[-1], yyc[0]])
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.title("Contrast Hologram")
    plt.gca().set_aspect('equal')
    plt.gray()

    plt.tight_layout()
    plt.show()

# =============================================================================================

#%% ****************************************************
# STEP 2.1 - Optional auto order +1 selection
#  ****************************************************

def autoOrderSelect(recParams, u1, u1r):
    '''
    applies the Fourier Transform and utilizes the autoOrderSelection module to localize and create a mask
    on the order +1, and apply it to the hologram in the frequency domain

    Parameters
    ----
    filenameHolo : str
        name of the fiber being anylized
    u1 : ndarray
        the hologram in its complex form after being pre-processed, or a constrast hologram
    u1r : ndarray
        the reference hologram in its complex form after being pre-processed
    onlyOrderPlus1 : boolean
        default=True, if the hologram is the cut of the +1 order is True, otherwise its the full hologram

    Returns
    ----
    ft_holo : ndarray
        the hologram in the Fourier domain
    x_min : int
        starting column of the box that has the plus one order, only
        meaningful when onlyOrderPlus1=True; otherwise it's just 0, since
        no crop is applied in that case
    y_min : int
        starting row of the box that has the plus one order, only
        meaningful when onlyOrderPlus1=True; otherwise it's just 0, since
        no crop is applied in that case
    holo_filter : ndarray
        may contain either just plus one order, or the full hologram with only the plus one order info
    ref_filter : ndarray
        the full reference hologram with only the order plus one info 
    '''
    # FFT para obter o espectro do holograma
    ft_holo = utils.FT(u1)
    
    M, N = ft_holo.shape

    # Eliminar o termo zero e binarizar a imagem
    bw = aod.threshold_FT(ft_holo, M, N)

    # Utilizar a imagem binarizada para isolar as ordens
    # Devolver o centro da ordem +1, a altura e a largura do retângulo da ordem +1 e as distâncias vertical e horizontal ao centro da imagem
    plus1_center, plus1_m, plus1_n, p, q, col_min, row_min, width, height, circle_radius = aod.get_plus1(bw)

    # Devolver a ordem +1 sem compensar a inclinação linear
    holo_filter, masked = aod.filter_center_plus1(ft_holo, plus1_center, circle_radius)
   
    FT_ref = np.fft.fftshift(np.fft.fft2(u1r))
    ref_filter, _ = aod.filter_center_plus1(FT_ref, plus1_center, circle_radius)

    infoOrder1 = {"orderCenterx": plus1_center[1], "orderCentery": plus1_center[0], "circleRadius": circle_radius}

    return ft_holo, holo_filter, ref_filter, infoOrder1, masked
