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

from modules.utils.layout import (make_paths, input_paths, check_inputs, allFibers, FIBERS, TYPE_OF, LAMBDAS, ROI_DIR, COOLCHIC_DIR)
from modules.utils.recState import ReconstructionParams
from modules.reconstruction.preProcess1 import loadHolograms, applyPreProcessing
from modules.reconstruction.orderSelect2 import autoOrderSelect, showInitialHologramState
from modules.reconstruction.propagation4 import propagationOnZ
from modules.reconstruction.unwrapping5 import refocusOptPlaneChooseROI, showIntensityPhase, phaseUnwrapping, grabcutSegmentation, planeCorrection, showCorrectedDifference, showPhaseUnwrapRes
from modules.reconstruction.denoising6 import phaseDenoising, showDenoisingRes
from modules.utils.roi import applyStandartROI, select_roi_opencv
from modules.utils.processUtils import save_json, load_json, fiber_output_root

ROI_KEYS = ("rmin", "rmax", "cmin", "cmax")
ROI_STANDARD = os.path.join(ROI_DIR, "ROI_measure.json")   # standart roi size

recParams = ReconstructionParams(
    wavelength=632.8e-9,
    mtransv=12.8,
    decmt=False,
    nout=2600
)

useStandartROI = False

def numericalReconstructionAuto(holo_path, ref_path, paths):

    ##############################
    ## STEP 1  - PRE PROCESSING ##
    ##############################
    _, imgHolo, imgHoloRef = loadHolograms(holo_path, ref_path)
    u1, u1r, procHolo = applyPreProcessing(recParams, imgHolo, imgHoloRef)


    ################################
    ## STEP 2  - ORDER SELECTION  ##
    ################################
    #selecionar a ordem +1 e descartar o que é desnecessário
    ft_holo, holo_filter, ref_filter, infoOrder1, masked = autoOrderSelect(recParams, u1, u1r)

    #Salvar o ref filter e as informações do centro da ordem
    filepath = os.path.join(paths.hologram, "Order_ref_filter.npy")
    jsonPath = os.path.join(paths.hologram, "Order_info.json")
    np.save(filepath, ref_filter)
    procUtils.save_json(jsonPath, infoOrder1)

    #opcional - mostrar os hologramas
    showInitialHologramState(recParams, ft_holo, imgHolo, procHolo, u1r, u1)

    #salvar o holograma bruto so com a ordem +1 para a análise
    filepath = os.path.join(paths.hologram, "Order_")
    np.save(filepath+"holo_filter.npy", holo_filter)


    #################################
    ## STEP 4  - PROPAGATION ON Z  ##
    #################################

    # Inicialização
    output = numProp.angular_spectrum(holo_filter, 0, recParams.wavelength, recParams.dx, recParams.dx)
    intensitySave = utils.intensity(output, False)

    # decide se é para utilizar standart para a propagação ou selecionar um de novo
    if useStandartROI:
        #pode se mandar só a intensidade ou o caminho para a intesidade
        roi = applyStandartROI(intensity=intensitySave)

        #salvar os dados da localização do ROI standart nesta fibra
        rmin, rmax, cmin, cmax = roi
        info = {"rmin": int(rmin), "rmax": int(rmax), "cmin": int(cmin), "cmax": int(cmax)}
        jsonPath = os.path.join(fiber_output_root(paths.name), "reference", "Order_ROI_Location.json")
        save_json(jsonPath, info)
    else:
        roi = select_roi_opencv(intensitySave)

    #realizar a propagação em varios planos z para encontrar o melhor
    zextr = propagationOnZ(recParams, holo_filter, roi)

    # salvar o plano z otimo da propagaçao
    # salvar as intensidades de cada holograma para poder selecionar mais tarde para retirar o ROI standart 
    filepath = os.path.join(paths.reference, "Order_prop_z.json")
    filepathROI = os.path.join(ROI_DIR, "intensity", f"{paths.name}_intensity.npy")
    os.makedirs(os.path.dirname(filepathROI), exist_ok=True)
    procUtils.save_json(filepath, {"zextr": float(zextr)})
    np.save(filepathROI, intensitySave)


    #################################
    ## STEP 5  - PHASE UNWRAPPING  ##
    #################################
    ref_path = os.path.join(paths.hologram, "Order_ref_filter.npy")
    roi_info_path = os.path.join(paths.reference, "Order_ROI_Location.json")

    #refocagem no plano otimo z e separação em fase e amplitude
    phase, intensity, phase_ref, ref_intensity = refocusOptPlaneChooseROI(recParams, holo_filter, zextr, ref_filter, ref_path, roi_info_path, False)

    #se for para salvar os dados fazer aqui, e por para devolver da função acima
    #salvar os limites do recorte para aplicar o mesmo na compressão
    #procUtils.save_json(roi_info_path, {"rmin": float(rmin), "rmax": float(rmax), "cmin": float(cmin), "cmax": float(cmax)})

    #salvar a amplitude e a fase para possivel análise
    np.save(os.path.join(paths.hologram, "Amplitude.npy"), intensity)
    np.save(os.path.join(paths.hologram, "Phase.npy"), phase)

    #opcional - mostrar a fase e a intensidade
    xxc, yyc = showIntensityPhase(recParams, phase, intensity, phase_ref, ref_intensity)

    #fazer o phase unwrapping
    unwrp_phase_og, unwrp_phase, phase_dif = phaseUnwrapping(phase, phase_ref)
        
    #salvar a amplitude e a fase para possivel análise
    np.save(os.path.join(paths.reference, "Phase_Wrapped.npy"), phase)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped.npy"), unwrp_phase_og)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped_Gaussian.npy"), unwrp_phase)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped_Diff.npy"), phase_dif)


    ###################################################3
    ## STEP 5.1  - PLANE CORRECTION AND SEGMENTATION  ##
    ####################################################
    #corrigir o plano e depois segmentar
    phase_corr = planeCorrection(phase_dif, paths.reference, False)
    mask_bg    = grabcutSegmentation(phase_corr, paths.reference, False)
    mask_fiber = 1 - mask_bg

    #qm.runQuantMethods(recParams, phase_corr, mask_fiber, filenameHolo)
    #opcional - mostrar a diferença corrigida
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

fibersA = FIBERS["FiberA"]
fibersB = FIBERS["FiberB"]

check_inputs()

runReconstruction([fibersA[3]])
