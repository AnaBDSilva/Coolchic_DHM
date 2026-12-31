# %% -------------------------------------------------------------------------------
import os, sys
try:
    _here = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _here = os.getcwd()
if _here not in sys.path:
    sys.path.insert(0, _here)

import cv2
import numpy as np
from pyDHM import numProp, utils

from modules.utils.layout import (make_paths, input_paths, check_inputs, allFibers, FIBERS, TYPE_OF, LAMBDAS, ROI_DIR, COOLCHIC_DIR)

import modules.utils.processUtils as procUtils
import modules.utils.orderDetect as aod
import modules.utils.compUtils as cd
import modules.metrics.quantMethods as qm

from modules.utils.recState import ReconstructionParams
from modules.reconstruction.preProcess1 import loadHolograms, applyPreProcessing
from modules.reconstruction.orderSelect2 import autoOrderSelect, showInitialHologramState
from modules.reconstruction.compression3 import runCoolChic
from modules.reconstruction.propagation4 import propagationOnZ, loadPropagationInfo
from modules.reconstruction.unwrapping5 import refocusOptPlaneChooseROI, showIntensityPhase, phaseUnwrapping, grabcutSegmentation, planeCorrection, showCorrectedDifference, showPhaseUnwrapRes
from modules.reconstruction.denoising6 import phaseDenoising, showDenoisingRes
from modules.utils.roi import select_roi_opencv


lambdas = LAMBDAS
BITS = 8
ROI_KEYS = ("rmin", "rmax", "cmin", "cmax")
ROI_STANDARD = os.path.join(ROI_DIR, "ROI_measure.json")   # tamanho padrão do ROI

recParams = ReconstructionParams(
    wavelength=632.8e-9,
    mtransv=12.8,
    decmt=False,
    nout=2600
)

def numericalReconstructionAuto(holo_path, ref_path, paths, onlyOrderPlus1=False):
    _, imgHolo, imgHoloRef = loadHolograms(holo_path, ref_path)
    u1, u1r, procHolo = applyPreProcessing(recParams, imgHolo, imgHoloRef)

    # Selecionar a ordem +1 e descartar o que não é necessário
    ft_holo, holo_filter, ref_filter, infoOrder1, masked = autoOrderSelect(recParams, u1, u1r)

    # O Cool-Chic pode demorar ou não conseguir processar imagens grandes.
    # Para contornar isso, podemos aplicar o processo apenas à ordem isolada.
    if onlyOrderPlus1:
        onlyOrder, x_min, y_min = aod.get_center_plus1_only(masked, [infoOrder1["orderCentery"], infoOrder1["orderCenterx"]], infoOrder1["circleRadius"])
        holo_filter = onlyOrder

    # Guardar o filtro de referência e as informações do centro da ordem
    filepath = os.path.join(paths.hologram, "Order_ref_filter.npy")
    np.save(filepath, ref_filter)

    procUtils.save_json(os.path.join(paths.hologram, "Order_info.json"), infoOrder1)

    # Opcional: mostrar os hologramas
    showInitialHologramState(recParams, ft_holo, imgHolo, procHolo, u1r, u1)

    '''
    filepath = os.path.join(paths.hologram, "Order_")

    bits = 8

    #normalizar de complexo para duas matrizes de inteiro
    #normalizar e salvar o hologramas para futura compressão
    #talvez trocar para a run de compressao e fazer load do holo_filter guardado
    holo_real, holo_imag, minR, maxR, minI, maxI = cd.normalizeComplexMatrix(holo_filter, bits)

    #salvar o holograma bruto so com a ordem +1 para a compressão
    cv2.imwrite(f"{filepath}_real_{bits}bits.png", holo_real)
    cv2.imwrite(f"{filepath}_imag_{bits}bits.png", holo_imag)

    #salvar o min e o max
    info = {
        "minR": float(minR),
        "maxR": float(maxR),
        "minI": float(minI),
        "maxI": float(maxI)
    }
    
    jsonPath = filepath + "_Min_Max.json"
    procUtils.save_json(jsonPath, info)
    '''

    # Guardar o holograma bruto apenas com a ordem +1 para análise
    np.save(os.path.join(paths.hologram, "Order_holo_filter.npy"), holo_filter)

    # Se estiver apenas a ordem isolada, adicionar preenchimento
    if onlyOrderPlus1:
        holo_filter = aod.pad_with_zeros(holo_filter, 2600, y_min, x_min)

    output0 = numProp.angular_spectrum(holo_filter, 0, recParams.wavelength, recParams.dx, recParams.dx)
    intensity0 = utils.intensity(output0, False)
    roi = select_roi_opencv(intensity0)

    # Realizar a propagação em vários planos z para encontrar o melhor
    zextr, holo_filter, intensity = propagationOnZ(recParams, holo_filter, roi)

    filepath = os.path.join(paths.reference, "Order_prop_z.json")
    procUtils.save_json(filepath, {"zextr": float(zextr)})

    # Guardar as intensidades de cada holograma para selecionar mais tarde o ROI padrão
    filepathROI = os.path.join(ROI_DIR, "intensity", paths.intensity_filename)
    np.save(filepathROI, intensity)

    roi_info_path = os.path.join(paths.reference, "Order_ROI_Location.json")

    # Refocar no plano z ótimo e separar a fase da amplitude
    phase, intensity, phase_ref, ref_intensity, info = refocusOptPlaneChooseROI(
        recParams, holo_filter, zextr, ref_filter=ref_filter
    )
    procUtils.save_json(roi_info_path, info)

    # Se for para guardar os dados, fazê-lo aqui e devolvê-los pela função acima
    # Guardar os limites do recorte para aplicar o mesmo na compressão
    #procUtils.save_json(roi_info_path, {"rmin": float(rmin), "rmax": float(rmax),
    #                            "cmin": float(cmin), "cmax": float(cmax)})

    #if applyCoolChic:
    #    filepath = os.path.join(base, "coolchic", f"lmbda_{lambda_now}")
    
    # Guardar a amplitude e a fase para análise posterior
    np.save(os.path.join(paths.hologram, "Amplitude.npy"), intensity)
    np.save(os.path.join(paths.hologram, "Phase.npy"), phase)

    # Opcional: mostrar a fase e a intensidade
    xxc, yyc = showIntensityPhase(recParams, phase, intensity, phase_ref, ref_intensity)

    # Desenrolar a fase
    unwrp_phase_og, unwrp_phase, phase_dif = phaseUnwrapping(phase, phase_ref)

    #if applyCoolChic:
    #    # Corrigir este caminho, que está quebrado
    #    filepath = os.path.join(procUtils.fiber_output_root(filenameHolo), "coolchic", f"lmbda_{lambda_now}", "phase")    
    #else:
        
    # Guardar a amplitude e a fase para análise posterior
    np.save(os.path.join(paths.reference, "Phase_Wrapped.npy"), phase)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped.npy"), unwrp_phase_og)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped_Gaussian.npy"), unwrp_phase)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped_Diff.npy"), phase_dif)

    # Corrigir o plano e depois segmentar
    phase_corr = planeCorrection(phase_dif, paths.reference, False)
    mask_bg    = grabcutSegmentation(phase_corr, paths.reference, False)
    mask_fiber = 1 - mask_bg

    #qm.runQuantMethods(recParams, phase_corr, mask_fiber, filenameHolo)

    # Opcional: mostrar a diferença corrigida
    showCorrectedDifference(phase_dif, phase_corr, xxc, yyc)

    factor_k0, X, Y = showPhaseUnwrapRes(recParams, xxc, yyc, phase_corr)

    phase_denoised = phaseDenoising(phase_corr)
    qm.runQuantMethods(recParams, phase_denoised, mask_fiber, paths.id, tag="denoised")

    #if applyCoolChic:
    #    # Corrigir a pasta de destino
    #    baseCoolChic = procUtils.fiber_output_root(filenameHolo)
    #    filepath = os.path.join(baseCoolChic, "coolchic", f"lmbda_{lambda_now}", "3D")
    #else:
    
    showDenoisingRes(phase_denoised, factor_k0, X, Y, xxc, yyc, paths.name, paths.graph3d)


def numericalReconstructionAuto_CoolChic(paths, lmbda):
    # Carregar o holograma que foi processado sem compressão
    filepath = os.path.join(paths.hologram, "Order_holo_filter.npy")
    holo_filter = np.load(filepath)

    # Normalizar, comprimir, descomprimir e desnormalizar
    holo_filter, holo_real, holo_imag, info = runCoolChic(holo_filter, paths.id, lmbda)

    # Guardar o holograma bruto apenas com a ordem +1 para compressão
    cv2.imwrite(f"{paths.hologram}/Order_real_{BITS}bits.png", holo_real)
    cv2.imwrite(f"{paths.hologram}/Order_imag_{BITS}bits.png", holo_imag)
    
    jsonPath = os.path.join(paths.hologram, "Order_Min_Max.json")
    procUtils.save_json(jsonPath, info)

    # Usar o mesmo valor de z da referência
    zextr, holo_filter = loadPropagationInfo(holo_filter, paths.id, True)

    ref_path = os.path.join(paths.hologram, "Order_ref_filter.npy")
    ref_filter = np.load(ref_path)
    roi_info_path = os.path.join(paths.reference, "Order_ROI_Location.json")
    roi_info = procUtils.load_json(roi_info_path)
    phase, intensity, phase_ref, ref_intensity, _ = refocusOptPlaneChooseROI(
        recParams, holo_filter, zextr, ref_filter=ref_filter, roi_info=roi_info
    )

    phase_dir = os.path.join(paths.coolchic(lmbda), "phase")
    os.makedirs(phase_dir, exist_ok=True)
    np.save(os.path.join(phase_dir, "Amplitude.npy"), intensity)
    np.save(os.path.join(phase_dir, "Phase.npy"), phase)

    xxc, yyc = showIntensityPhase(recParams, phase, intensity, phase_ref, ref_intensity)
    unwrp_phase_og, unwrp_phase, phase_dif = phaseUnwrapping(phase, phase_ref)
    np.save(os.path.join(phase_dir, "Phase_Wrapped.npy"), phase)
    np.save(os.path.join(phase_dir, "Phase_Unwrapped.npy"), unwrp_phase_og)
    np.save(os.path.join(phase_dir, "Phase_Unwrapped_Gaussian.npy"), unwrp_phase)
    np.save(os.path.join(phase_dir, "Phase_Unwrapped_Diff.npy"), phase_dif)

    phase_corr = planeCorrection(phase_dif, paths.reference, True)
    mask_bg = grabcutSegmentation(phase_corr, paths.reference, True)
    phase_denoised = phaseDenoising(phase_corr)
    factor_k0, X, Y = showPhaseUnwrapRes(recParams, xxc, yyc, phase_corr)
    showDenoisingRes(phase_denoised, factor_k0, X, Y, xxc, yyc, paths.name, paths.graph3d)


def runReconstruction(fiberGroup):
    for fiber in fiberGroup:
        holo_path, ref_path = input_paths(fiber)
        paths = make_paths(fiber)
        numericalReconstructionAuto(holo_path, ref_path, paths)

'''
def runCoolChic(fiberGroup):
    for fiber in fiberGroup:
        for lmb in lambdas:
            numericalReconstructionAuto_CoolChic(fiber, lmb)
'''
            
########################################################################################################################################################################
## Execução                                                                                                                                                           ##
########################################################################################################################################################################

'''
# Executar uma amostra específica
samples = ["Fibras_glicerina/FiberA_glicerina/FiberA_3"]

# Executar todas as amostras de uma pasta
# samples = FIBERS["Fibers/ObjetivaMicro10x/Pinus"]

# Executar todas as amostras encontradas por scan_layout
# samples = allFibers
'''

samples = ["Fibras_glicerina/FiberA_glicerina/FiberA_3"]

if check_inputs(samples):
    runReconstruction(samples)