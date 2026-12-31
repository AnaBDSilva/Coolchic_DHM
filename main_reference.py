# %% -------------------------------------------------------------------------------
import os, sys
import numpy as np

try:
    _here = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _here = os.getcwd()
if _here not in sys.path:
    sys.path.insert(0, _here)


import importlib
from pyDHM import utils
importlib.reload(utils)
from pyDHM import numProp
importlib.reload(numProp)

import modules.utils.processUtils as procUtils
import modules.metrics.quantMethods as qm

from modules.utils.layout import (make_paths, input_paths, check_inputs, allFibers, FIBERS, ROI_DIR)
from modules.utils.recState import ReconstructionParams
from modules.reconstruction.preProcess1 import loadHolograms, applyPreProcessing
from modules.reconstruction.orderSelect2 import autoOrderSelect, showInitialHologramState
from modules.reconstruction.propagation4 import propagationOnZ
from modules.reconstruction.unwrapping5 import refocusOptPlaneChooseROI, showIntensityPhase, phaseUnwrapping, grabcutSegmentation, planeCorrection, showCorrectedDifference, showPhaseUnwrapRes
from modules.reconstruction.denoising6 import phaseDenoising, showDenoisingRes
from modules.utils.roi import applyStandartROI, select_roi_opencv
from modules.utils.processUtils import save_json, load_json, fiber_output_root

ROI_KEYS = ("rmin", "rmax", "cmin", "cmax")
ROI_STANDARD = os.path.join(ROI_DIR, "ROI_measure.json")   # tamanho padrão do ROI

recParams = ReconstructionParams(
    wavelength=632.8e-9,
    mtransv=12.8,
    decmt=False,
    nout=2600
)

# Se True, utiliza o ROI padrão para a propagação.
# Se False, permite selecionar outras dimensões para o ROI.
useStandartROI = False
# Se True, carrega o valor de zextr guardado para a amostra em vez de voltar a propagar.
reuseZextr = False

def numericalReconstructionAuto(holo_path, ref_path, paths):

    ##############################
    ## STEP 1  - PRE PROCESSING ##
    ##############################
    _, imgHolo, imgHoloRef = loadHolograms(holo_path, ref_path)
    u1, u1r, procHolo = applyPreProcessing(recParams, imgHolo, imgHoloRef)


    ################################
    ## STEP 2  - ORDER SELECTION  ##
    ################################
    # Selecionar a ordem +1 e descartar o que não é necessário
    ft_holo, holo_filter, ref_filter, infoOrder1, masked = autoOrderSelect(recParams, u1, u1r)

    # Guardar o filtro de referência e as informações do centro da ordem
    np.save(os.path.join(paths.hologram, "Order_ref_filter.npy"), ref_filter)
    procUtils.save_json(os.path.join(paths.hologram, "Order_info.json"), infoOrder1)

    # Opcional: mostrar os hologramas
    showInitialHologramState(recParams, ft_holo, imgHolo, procHolo, u1r, u1)

    # Guardar o holograma bruto apenas com a ordem +1 para análise
    np.save(os.path.join(paths.hologram, "Order_holo_filter.npy"), holo_filter)


    if not reuseZextr:

    #################################
    ## STEP 4  - PROPAGATION ON Z  ##
    #################################
        # Inicialização
        output = numProp.angular_spectrum(holo_filter, 0, recParams.wavelength, recParams.dx, recParams.dx)
        intensitySave = utils.intensity(output, False)

        # Decide se deve utilizar o ROI padrão para a propagação ou selecionar um novo.
        if useStandartROI:
            # Pode receber a intensidade ou o caminho para o ficheiro de intensidade.
            roi_prop = applyStandartROI(intensity=intensitySave)

            # Guardar os dados da localização do ROI padrão nesta amostra
            rmin, rmax, cmin, cmax = roi_prop
            info = {"rmin": int(rmin), "rmax": int(rmax), "cmin": int(cmin), "cmax": int(cmax)}
            save_json(os.path.join(paths.reference, "Order_ROI_Propagation.json"), info)
        else:
            roi_prop = select_roi_opencv(intensitySave)

        # Realizar a propagação em vários planos z para encontrar o melhor
        zextr = propagationOnZ(recParams, holo_filter, roi_prop)

        # Guardar o plano z ótimo da propagação.
        # Guardar as intensidades de cada holograma para selecionar mais tarde o ROI padrão.
        procUtils.save_json(os.path.join(paths.reference, "Order_prop_z.json"), {"zextr": float(zextr)})
        np.save(os.path.join(ROI_DIR, "intensity", paths.intensity_filename), intensitySave)

    else:
        # Carregar o valor de zextr já calculado
        zextr = float(load_json(os.path.join(paths.reference, "Order_prop_z.json"))["zextr"])     


    #################################
    ## STEP 5  - PHASE UNWRAPPING  ##
    #################################

    # Refocar no plano z ótimo e separar a fase da amplitude
    phase, intensity, phase_ref, ref_intensity, info = refocusOptPlaneChooseROI(
        recParams, holo_filter, zextr, ref_filter=ref_filter
    )

    # Guardar as coordenadas do ROI para reutilizá-las na compressão
    roi_info_path = os.path.join(paths.reference, "Order_ROI_Location.json")
    save_json(roi_info_path, info)

    # Opcional: mostrar a fase e a intensidade
    xxc, yyc = showIntensityPhase(recParams, phase, intensity, phase_ref, ref_intensity)

    # Desenrolar a fase
    unwrp_phase_og, unwrp_phase, phase_dif = phaseUnwrapping(phase, phase_ref)
        
    # Guardar a amplitude e a fase para análise posterior
    np.save(os.path.join(paths.hologram, "Amplitude.npy"), intensity)
    np.save(os.path.join(paths.hologram, "Phase.npy"), phase)
    np.save(os.path.join(paths.reference, "Phase_Wrapped.npy"), phase)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped.npy"), unwrp_phase_og)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped_Gaussian.npy"), unwrp_phase)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped_Diff.npy"), phase_dif)


    ###################################################3
    ## STEP 5.1  - PLANE CORRECTION AND SEGMENTATION  ##
    ####################################################
    # Corrigir o plano e depois segmentar
    phase_corr = planeCorrection(phase_dif, paths.reference, False)
    mask_bg    = grabcutSegmentation(phase_corr, paths.reference, False)
    mask_fiber = 1 - mask_bg

    #qm.runQuantMethods(recParams, phase_corr, mask_fiber, filenameHolo)
    # Opcional: mostrar a diferença corrigida
    showCorrectedDifference(phase_dif, phase_corr, xxc, yyc)

    factor_k0, X, Y = showPhaseUnwrapRes(recParams, xxc, yyc, phase_corr)


    ##########################
    ## STEP 6  - DENOISING  ##
    ##########################
    phase_denoised = phaseDenoising(phase_corr)
    #qm.runQuantMethods(recParams, phase_denoised, mask_fiber, paths.name, tag="denoised")

    showDenoisingRes(phase_denoised, factor_k0, X, Y, xxc, yyc, paths.name, paths.graph3d)

def runReconstruction(fiberGroup):
    for fiber in fiberGroup:
        holo_path, ref_path = input_paths(fiber)
        paths = make_paths(fiber)
        numericalReconstructionAuto(holo_path, ref_path, paths)
            
########################################################################################################################################################################
## Run                                                                                                                                                                ##
########################################################################################################################################################################

'''
# Ir buscar apenas uma fibra especifica
samples = ["Fibras_glicerina/FiberA_glicerina/FiberA_3"]

# Ir buscar todas as amostras de uma dada pasta
samples = FIBERS["Fibers/ObjetivaMicro10x/Pinus"]

# Ir buscar todas as amostras encontradas pelo scan_layout
samples = allFibers
'''

samples = ["Fibras_glicerina/FiberA_glicerina/FiberA_3"]

# Validar as amostras e executar a reconstrução
if check_inputs(samples):
    runReconstruction(samples)
