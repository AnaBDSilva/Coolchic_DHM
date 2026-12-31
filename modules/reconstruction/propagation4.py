#%% Hologram Reconstruction Routine for Lloyd Mirror Common Path DHM
import os, time

import importlib
from pyDHM import utils
importlib.reload(utils)
from pyDHM import numProp
importlib.reload(numProp)

from matplotlib.ticker import MultipleLocator
from matplotlib import pyplot as plt

import numpy as np
import modules.utils.orderDetect as aod
import modules.utils.processUtils as procUtils

'''
============================================================
FUNCTION INDEX
============================================================

STEP 4 - Propagation
---------------------
loadPropagationInfo(holo_filter, filenameHolo, onlyOrderPlus1=True)
    Loads the previously saved order center/radius and the optimal
    z distance from JSON. Also loads or pads the hologram itself.
 
propagationOnZ(holo_filter, x_min, y_min, filenameHolo, onlyOrderPlus1=True)
    Propagates the hologram along z, computes focus metric,
    finds optimal plane and plots the focus curve with dual axis.
 
============================================================
'''

# =============================================================================================
#%% ***************************************************
# ETAPA 4 - Propagação a várias distâncias z
#  ****************************************************
# 4.1 - Ciclo de propagação
# -----------------------------------------------------

############################DAR FIX
def loadPropagationInfo(holo_filter, filenameHolo, onlyOrderPlus1=True):
    '''
    loads the propagation plane that was used in the original reference so that we can compare accuracty the results after the compression
    also pads the hologram in case it had only the order +1 size        

    Parameters
    ----
    holo_filter : ndarray
        the hologram in its complex form with the order +1 only
    filenameHolo : str
        name of the fiber that the hologram belongs to
    onlyOrderPlus1 : boolean
        default = True, if its True it means that the hologram contains only the order plus 1, otherwise its the full hologram but also with the information of the plus 1 order
    
    Returns 
    ----
    zextr : float
        propagation plane for the hologram
    holo_filter : ndarray
        the full hologram in its complex form, with the information of the order +1 only
    '''   
    base = procUtils.fiber_output_root(filenameHolo)
    jsonCenterPath = os.path.join(base, "hologram", "Order_info.json")
    
    info = procUtils.load_json(jsonCenterPath)

    cx, cy, radius = int(info["orderCenterx"]), int(info["orderCentery"]), int(info["circleRadius"])
    
    y_min = max(0, cy - radius)
    x_min = max(0, cx - radius)
    
    #se for so a ordem sozinha, fazer padding
    if onlyOrderPlus1:
        holo_filter = aod.pad_with_zeros(holo_filter, 2600, y_min, x_min)

    #nao preciso do infoROI porque nao faço propagacao, vou logo buscar o z
    jfilepath = os.path.join(base, "reference")
    os.makedirs(jfilepath, exist_ok=True)
    jsonPath = os.path.join(jfilepath, "Order_prop_z.json")
            
    #buscar a distância z selecionada na propagaçao do holograma original
    info = procUtils.load_json(jsonPath)
    zextr = float(info["zextr"])

    return zextr, holo_filter

def propagationOnZ(recParams, holo_filter, roi=None):
    '''
    it apply propagation on a certain number of z planes to find the plane where the hologram is the most focused
    also pads the hologram in case it had only the order +1 size                
    
    Parameters
    ----
    holo_filter : ndarray
        the hologram in its complex form (with the +1 order isolated)
    x_min : int
        starting column of start of box that has the plus one order
    y_min : int
        starting row of the start of box that has the plus one order
    filenameHolo : str
        name of the fiber that the hologram belongs to
    onlyOrderPlus1 : boolean
        default = True, if its True it means that the hologram contains only the order plus 1, otherwise its the full hologram but also with the information of the plus 1 order
    

    Returns 
    ----
    zextr : float
        propagation plane for the hologram
    holo_filter : ndarray
        the full hologram in its complex form, with the information of the order +1 only
    '''   

    nzpts = 50
    fmetric = np.zeros(nzpts)

    # Inicialização
    output = numProp.angular_spectrum(holo_filter, 0, recParams.wavelength, recParams.dx, recParams.dx)

    if roi is not None:
        rmin, rmax, cmin, cmax = roi

    # z em mm
    z = np.linspace(-4, 14, nzpts)

    start = time.time()

    for ii, zi in enumerate(z):

        # Propagação (converter mm em m)
        output = numProp.angular_spectrum(holo_filter, zi * 1e-3, recParams.wavelength, recParams.dx, recParams.dx)

        # Intensidade e métrica de foco
        intensity = utils.intensity(output, False)
        fmetric[ii] = procUtils.variance_norm(intensity[rmin:rmax, cmin:cmax])

        # Distância do objeto (a partir da objetiva)
        zo = procUtils.calc_zobj(zi, 160, 10, recParams.mtransv)

        # (opcional debug)
        print(f"zi = {zi:.2f} mm, zo = {1e3*zo:.2f} um, metric = {fmetric[ii]:.4e}")

    end = time.time()
    print(f"Execution time: {end - start:.6f} seconds")
    
    # ----------------------------------
    # 4.2 - Normalização da métrica
    # ----------------------------------
    fmin = np.min(fmetric)
    imin = np.argmin(fmetric)

    fmetric1 = fmetric - fmin

    fmax = np.max(fmetric1)
    imax = np.argmax(fmetric1)

    fmetric1 = fmetric1 / fmax

    # ----------------------------------
    # 4.3 - Escolha do plano ótimo
    # ----------------------------------
    extreme = 0  # 0 = mínimo, 1 = máximo

    if extreme:
        zextr = z[imax]
    else:
        zextr = z[imin]

    # Representar a métrica de focagem
    plt.figure(figsize=(5,4))
    plt.plot(z, fmetric1)

    # plt.xlabel('z_i (\u00B5m)')
    plt.xlabel(r'$z_i$ (mm)')
    plt.ylabel(r'$F_M$ (-)')

    # Linha vertical
    plt.axvline(zextr, color='r', linestyle='--', linewidth=1.0)

    # marcador no ponto
    plt.plot(zextr, fmetric1[imin], 'ro')

    # Anotação
    plt.text(zextr, fmetric1[imin],
            f'  z* = {zextr:.2f} mm',
            color='red',
            verticalalignment='bottom')
    # --- eixo secundário ---
    ax = plt.gca()

    # ----------------------------------
    # Controlo de ticks (eixo inferior)
    # ----------------------------------
    # ax.xaxis.set_major_locator(MultipleLocator((z.max()-z.min())/10))
    ax.xaxis.set_major_locator(MultipleLocator(1))   # de 1 mm em 1 mm
    ax.xaxis.set_minor_locator(MultipleLocator(0.5))     # Marcas menores
    ax.tick_params(axis='x', labelsize=10)

    # Marcas no eixo superior (ajustadas)
    # secax.xaxis.set_major_locator(MultipleLocator(0.01))  # ajustar conforme necessário
    secax = ax.secondary_xaxis('top', functions=(recParams.zi_to_zo, recParams.zo_to_zi))
    secax.set_xlabel(r'$z_o (\mu m)$')
    # secax.xaxis.set_major_locator(MultipleLocator(10.0))  # ajustar conforme necessário
    # secax.xaxis.set_minor_locator(MultipleLocator(5.0)) # marcas menores
    secax.tick_params(axis='x', labelsize=10)


    # ----------------------------------
    # Estética final
    # ----------------------------------
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    plt.show()

    # Distância focal dos planos da imagem e do objeto:
    zobjt_extr = procUtils.calc_zobj(zextr, 160, 10, recParams.mtransv)
    print(f"Zfimg = {zextr:.6f} mm")
    print(f"Zfobj = {zobjt_extr*1000:6f} \u00B5m")

    return zextr
