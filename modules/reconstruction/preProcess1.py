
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
loadHolograms(path=None, pathRef=None)
    Loads the hologram and reference hologram from .mat files.
    Opens a file dialog if paths are None.

applyPreProcessing(recParams, imgHolo, imgHoloRef, Subtract=False)
    Applies padding, decimation, optional contrast subtraction,
    and apodization windowing to both holograms.

============================================================
'''

# ****************************************************
# STEP 1 - Hologram Loading and pre-processing
# ****************************************************

# .............................................
# 1.1 - File opennig
# .............................................
def loadHolograms(path=None, pathRef=None):
    """
    Loads the hologram and reference hologram from .mat files.

    Args:
        path (str, optional): Path to the hologram .mat file. Opens a dialog if None.
        pathRef (str, optional): Path to the reference .mat file. Opens a dialog if None.

    Returns:
        tuple:
            - filenameHolo (str): Name of the fiber/hologram file.
            - imgHolo (ndarray): Raw hologram intensity image.
            - imgHoloRef (ndarray): Raw reference hologram intensity image.
    """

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
    """
    Applies pre-processing (padding, decimation, optional subtraction, and apodization) to both holograms.

    Args:
        recParams (ReconstructionParams): Reconstruction parameters (dx, wavelength, etc.).
        imgHolo (ndarray): Raw hologram intensity image.
        imgHoloRef (ndarray): Raw reference hologram intensity image.
        Subtract (bool, optional): If True, subtracts reference to create a contrast hologram. Defaults to False.

    Returns:
        tuple:
            - u1 (ndarray): Pre-processed hologram (or contrast hologram), apodized.
            - u1r (ndarray): Pre-processed reference hologram, apodized.
            - procHolo (ndarray): Pre-processed hologram before subtraction and apodization.
    """
    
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
        u1 = procHolo.copy()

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
