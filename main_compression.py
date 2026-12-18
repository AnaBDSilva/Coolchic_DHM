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
from modules.utils.roi import applyStandartROI


lambdas = LAMBDAS
BITS = 8
ROI_KEYS = ("rmin", "rmax", "cmin", "cmax")
ROI_STANDARD = os.path.join(ROI_DIR, "ROI_measure.json")   # standart roi size

recParams = ReconstructionParams(
    wavelength=632.8e-9,
    mtransv=12.8,
    decmt=False,
    nout=2600
)

def numericalReconstructionAuto(holo_path, ref_path, paths, onlyOrderPlus1=False):
    _, imgHolo, imgHoloRef = loadHolograms(holo_path, ref_path)
    u1, u1r, procHolo = applyPreProcessing(recParams, imgHolo, imgHoloRef)

    #selecionar a ordem +1 e descartar o que é desnecessário
    ft_holo, holo_filter, ref_filter, infoOrder1, masked = autoOrderSelect(recParams, u1, u1r)

    #o coolchic demora e pode até não conseguir processar imagens grandes
    #para resolver podemos aplicar o processo apenas na ordem sozinha
    if onlyOrderPlus1:
        onlyOrder, x_min, y_min = aod.get_center_plus1_only(masked, [infoOrder1["orderCentery"], infoOrder1["orderCenterx"]], infoOrder1["circleRadius"])
        holo_filter = onlyOrder

    #Salvar o ref filter e as informações do centro da ordem
    filepath = os.path.join(paths.hologram, "Order_ref_filter.npy")
    np.save(filepath, ref_filter)

    jsonPath = filepath = os.path.join(paths.hologram, "Order_info.json")
    procUtils.save_json(jsonPath, infoOrder1)

    #opcional - mostrar os hologramas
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

    #salvar o holograma bruto so com a ordem +1 para a análise
    np.save(filepath+"holo_filter.npy", holo_filter)

    #se for so a ordem sozinha, fazer padding
    if onlyOrderPlus1:
        holo_filter = aod.pad_with_zeros(holo_filter, 2600, y_min, x_min)

    roi = applyStandartROI(paths.name)

    #realizar a propagação em varios planos z para encontrar o melhor
    zextr, holo_filter, intensity = propagationOnZ(recParams, holo_filter, roi)

    filepath = os.path.join(paths.reference, "Order_prop_z.json")
    procUtils.save_json(filepath, {"zextr": float(zextr)})

    # salvar as intensidades de cada holograma para poder selecionar mais tarde para retirar o ROI standart 
    filepathROI = os.path.join(ROI_DIR, "intensity", f"{paths.name}_intensity.npy")
    np.save(filepathROI, intensity)

    ref_path = os.path.join(paths.hologram, "Order_ref_filter.npy")
    roi_info_path = os.path.join(paths.reference, "Order_info.json")

    #refocagem no plano otimo z e separação em fase e amplitude
    phase, intensity, phase_ref, ref_intensity = refocusOptPlaneChooseROI(recParams, holo_filter, zextr, ref_filter, ref_path, roi_info_path)

    #se for para salvar os dados fazer aqui, e por para devolver da função acima
    #salvar os limites do recorte para aplicar o mesmo na compressão
    #procUtils.save_json(roi_info_path, {"rmin": float(rmin), "rmax": float(rmax),
    #                            "cmin": float(cmin), "cmax": float(cmax)})

    #if applyCoolChic:
    #    filepath = os.path.join(base, "coolchic", f"lmbda_{lambda_now}")
    
    #salvar a amplitude e a fase para possivel análise
    np.save(os.path.join(paths.hologram, "Amplitude.npy"), intensity)
    np.save(os.path.join(paths.hologram, "Phase.npy"), phase)

    #opcional - mostrar a fase e a intensidade
    xxc, yyc = showIntensityPhase(recParams, phase, intensity, phase_ref, ref_intensity)

    #fazer o phase unwrapping
    unwrp_phase_og, unwrp_phase, phase_dif = phaseUnwrapping(phase, phase_ref)

    #if applyCoolChic:
    #    #arranjar este caminho que esta broken
    #    filepath = os.path.join(procUtils.fiber_output_root(filenameHolo), "coolchic", f"lmbda_{lambda_now}", "phase")    
    #else:
        
    #salvar a amplitude e a fase para possivel análise
    np.save(os.path.join(paths.reference, "Phase_Wrapped.npy"), phase)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped.npy"), unwrp_phase_og)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped_Gaussian.npy"), unwrp_phase)
    np.save(os.path.join(paths.reference, "Phase_Unwrapped_Diff.npy"), phase_dif)

    #corrigir o plano e depois segmentar
    phase_corr = planeCorrection(phase_dif, paths.reference, False)
    mask_bg    = grabcutSegmentation(phase_corr, paths.reference, False)
    mask_fiber = 1 - mask_bg

    #qm.runQuantMethods(recParams, phase_corr, mask_fiber, filenameHolo)

    #opcional - mostrar a diferença corrigida
    showCorrectedDifference(phase_dif, phase_corr, xxc, yyc)

    factor_k0, X, Y = showPhaseUnwrapRes(recParams, xxc, yyc, phase_corr)

    phase_denoised = phaseDenoising(phase_corr)
    qm.runQuantMethods(recParams, phase_denoised, mask_fiber, paths.name, tag="denoised")

    #if applyCoolChic:
    #    # corrigir a pasta para guardar
    #    baseCoolChic = procUtils.fiber_output_root(filenameHolo)
    #    filepath = os.path.join(baseCoolChic, "coolchic", f"lmbda_{lambda_now}", "3D")
    #else:
    
    showDenoisingRes(phase_denoised, factor_k0, X, Y, xxc, yyc, paths.name, paths.graph3d)


def numericalReconstructionAuto_CoolChic(paths, lmbda):
    #ir buscar o holograma que correu sem compressão
    filepath = os.path.join(paths.hologram, "Order_holo_filter.npy")
    holo_filter = np.load(filepath)

    #normalizar, comprimir, descomprimir e desnormalizar
    holo_filter, holo_real, holo_imag, info = runCoolChic(holo_filter, lmbda)

    #salvar o holograma bruto so com a ordem +1 para a compressão
    cv2.imwrite(f"{paths.hologram}/Order_real_{BITS}bits.png", holo_real)
    cv2.imwrite(f"{paths.hologram}/Order_imag_{BITS}bits.png", holo_imag)
    
    jsonPath = os.path.join(paths.hologram, "Order_Min_Max.json")
    procUtils.save_json(jsonPath, info)

    #usar o mesmo z da referência
    zextr, holo_filter = loadPropagationInfo(holo_filter, fiber, True)

    #refocagem no plano ótimo z e separação em fase e amplitude
    phase, intensity, phase_ref, ref_intensity = autoComp.refocusOptPlaneChooseROI(holo_filter, zextr, fiber, lambda_now=lmbda, applyCoolChic=True)

    #opcional - mostrar a fase e a intensidade
    # FIX: faltava o recParams como primeiro argumento
    xxc, yyc = autoComp.showIntensityPhase(recParams, phase, intensity, phase_ref, ref_intensity)

    #fazer o phase unwrapping
    phase_dif = autoComp.phaseUnwrapping(phase, phase_ref, fiber, lmbda, True)

    # FIX: mesma ordem da referência (plano primeiro, segmentação depois),
    # usando as máscaras guardadas na referência
    phase_corr = autoComp.planeCorrection(phase_dif, fiber, True)
    mask_bg    = autoComp.grabcutSegmentation(phase_corr, fiber, True)

    #opcional - mostrar a diferença corrigida
    autoComp.showCorrectedDifference(phase_dif, phase_corr, xxc, yyc)

    #opcional - mostrar o resultado final da fase
    factor_k0, X, Y = autoComp.showPhaseUnwrapRes(recParams, xxc, yyc, phase_corr)

    phase_denoised = autoComp.phaseDenoising(phase_corr)

    autoComp.showDenoisingRes(phase_denoised, factor_k0, X, Y, xxc, yyc, fiber, lmbda, True)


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
## Run                                                                                                                                                                ##
########################################################################################################################################################################

fibersA = FIBERS["FiberA"]
fibersB = FIBERS["FiberB"]

check_inputs()

#getMetricsHoloComplex(allFibers, isCategory=True, isAll=True)
#getMetricsPhase(allFibers, isCategory=True, isAll=True)
#getMetricsCombined(allFibers)

#runReconstruction([fibersA[4]])