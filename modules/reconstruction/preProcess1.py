
#%% 
import re

# Importação para execução interativa
import tkinter as tk
from tkinter import filedialog
from scipy.io import loadmat

import modules.utils.processUtils as procUtils

'''
============================================================
FUNCTION INDEX
============================================================
 
STEP 1 - Loading & Pre-processing
----------------------------------
loadHolograms(path, pathRef)
    Loads the hologram and reference hologram from .mat files.
    Opens a file dialog if paths are None.
 
applyPreProcessing(imgHolo, imgHoloRef)
    Applies pre-processing to both holograms: padding, decimation,
    contrast subtraction and apodization windowing.
 
============================================================
'''

# ****************************************************
# STEP 1 - Hologram Loading and pre-processing
# ****************************************************

# .............................................
# 1.1 - File opennig
# .............................................
def loadHolograms(path=None, pathRef=None):
    '''
    does the loading of the hologram itself and its reference
 
    Parameters
    ----
    path : str
        path to the .mat hologram file
        if None then asks user to choose himself
    pathRef : str
        path to the .mat reference hologram file
        if None then asks user to choose himself
 
    Returns
    ----
    filenameHolo : str
        name of the fiber being anylized
    imgHolo : ndarray
        raw hologram intensity image as captured by the camera (real-valued)
    imgHoloRef : ndarray
        raw reference hologram intensity image as captured by the camera
        (real-valued)
    '''

    root = tk.Tk()
    root.withdraw()

    if path is None:
        # abrir diálogo de seleção de ficheiro do holograma
        filepath = filedialog.askopenfilename(
            title="Select .mat file",
            filetypes=[("MAT file", "*.mat")]
        )
    else:
        filepath = path

    # verificar se selecionou
    if not filepath:
        raise ValueError("No file selected")

    # extrair nome
    pathSplit = re.split(r"[/.]+", filepath)
    filename = pathSplit[-1]
    print(pathSplit)

    print("Selected file:", filepath)
    print("Filename:", filename)

    # Carregamento dos dados do holograma
    dataHolo = loadmat(filepath)

    filenameHolo = filename

    print(dataHolo.keys())

    Nframes = dataHolo["Nframes"][0][0]
    ShutterTime = dataHolo["ShutterTime"][0][0]
    imgHolo = dataHolo["I1"].squeeze()

    print(f"Nframes = {Nframes:.0f}")
    print(f"Shutter time = {ShutterTime} us")
    print(imgHolo.shape)

    if pathRef is None:
        # Carregamento automático do holograma de referência
        # abrir diálogo de seleção de ficheiro do holograma
        filepath = filedialog.askopenfilename(
            title="Select Reference .mat file",
            filetypes=[("MAT file", "*.mat")]
        )
    else:
        filepath = pathRef

    # verificar se selecionou
    if not filepath:
        raise ValueError("No file selected")

    # extrair nome
    pathSplit = re.split(r"[/.]+", filepath)
    filename = pathSplit[-2]

    print("Selected file:", filepath)
    print("Filename:", filename)

    # Carregamento dos dados do holograma
    dataRef = loadmat(filepath)
    imgHoloRef = dataRef["I1"].squeeze()
    print(imgHoloRef.shape)

    return filenameHolo, imgHolo, imgHoloRef

# ........................................................
# 1.2 - Pre-processing data to prepare a square hologram
#       for reconstruction
# ........................................................

def applyPreProcessing(recParams, imgHolo, imgHoloRef, Subtract=False):
    '''
    takes both holograms and apply pre processing, like padding if needed, and
    appodization
 
    Parameters
    ----
    imgHolo : ndarray
        raw hologram intensity image (real-valued)
    imgHoloRef : ndarray
        raw reference hologram intensity image (real-valued)
 
    Returns
    ----
    u1 : ndarray
        the hologram after being pre-processed (padded/decimated/apodized),
        or a contrast hologram if Subtract=True. Still real-valued at
        this stage;
    u1r : ndarray
        the reference hologram after being pre-processed, still real-valued
        at this stage 
    procHolo : ndarray
        the hologram after being pre-processed, before apodization/contrast

    '''
    procHolo = procUtils.pre_process(recParams, imgHolo)
    print(procHolo.shape)
    # utils.imageShow(procHolo, 'pre-proc. input field')
    # Pré-processamento do holograma de referência
    procRef = procUtils.pre_process(recParams, imgHoloRef)
    print(procRef.shape)
    # utils.imageShow(procRef, 'pre-proc. ref field')

    if Subtract:
        # Criar o holograma de contraste
        u1 = procHolo - procRef   
    else:
        # Manter o holograma original
        u1 = procHolo

    #  Referência
    u1r = procRef
    # Mostrar o holograma de contraste ou o original
    # utils.imageShow(u1, 'Contrast Hologram')

    # Filtragem por apodização
    # N - número de colunas - x
    # M - número de linhas - y
    M, N = u1.shape
    window = procUtils.Rect_Window(N, M, eta=0.8, w=0.2)
    u1 *= window
    u1r *= window
    # Mostrar o holograma de contraste ou o original
    # utils.imageShow(u1, 'Apodized Hologram')
    # utils.imageShow(u1r, 'Apodized Ref')   

    zCrit = 2.0e2*recParams.dx*recParams.dx*N/recParams.wavelength
    print(f"z critical = {zCrit: .3f} cm")

    return u1, u1r, procHolo
