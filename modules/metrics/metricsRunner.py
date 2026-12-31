import os, sys

from collections import defaultdict

from modules.utils.layout import (allFibers, FIBERS, TYPE_OF, COOLCHIC_DIR)
import modules.metrics.readResults as readR
import modules.metrics.pda_metric as metricP

########################################################################################################################################################################
## Correr as métricas para cada fibra                                                                                                                                 ##
########################################################################################################################################################################

def getMetricsHoloComplex(fiber, isCategory=False, isAll=False):
    """Generate component and complex-hologram rate-distortion graphs.

    Args:
        fiber (str or list[str]): Sample ID or sample IDs to process.
        isCategory (bool): Also create aggregate graphs grouped by category.
        isAll (bool): Also create aggregate graphs for the supplied samples.
    """
    fiberList = fiber if isinstance(fiber, list) else [fiber]

    readR.getRDGraphsReIm(fiberList)
    readR.getRDGraphComplex(fiberList)

    if isCategory:
        categories = defaultdict(list)
        for fib in fiberList:
            categories[TYPE_OF[fib]].append(fib)

        for cat_prefix, group_items in categories.items():
            readR.getRDGraphComplexAll(group_items, isCategory=isCategory, isAll=False)

    if isAll:
        readR.getRDGraphComplexAll(fiberList, isCategory=False)

def getMetricsPhase(fiber, isCategory=False, isAll=False):
    """Generate wrapped- and unwrapped-phase rate-distortion graphs.

    Args:
        fiber (str or list[str]): Sample ID or sample IDs to process.
        isCategory (bool): Also create aggregate graphs grouped by category.
        isAll (bool): Also create aggregate graphs for all IDs in layout.allFibers.
    """
    fiberList = fiber if isinstance(fiber, list) else [fiber]

    readR.getRDGraphPhase(fiberList, "Wrapped", ['psnr', 'ssim'], "Phase_Wrapped", isPhaseWrapped=True)
    readR.getRDGraphPhase(fiberList, "Unwrapped", ['psnr', 'ssim'], "Phase_Unwrapped", isPhaseWrapped=False)

    if isCategory:
        categories = defaultdict(list)
        for fib in fiberList:
            categories[TYPE_OF[fib]].append(fib)

        for cat_prefix, group_items in categories.items():
            readR.getRDGraphPhaseAll(group_items, "Wrapped", ['psnr'], "Phase_Wrapped", isAll=False, isCategory=isCategory, isPhaseWrapped=True)
            readR.getRDGraphPhaseAll(group_items, "Wrapped", ['ssim'], "Phase_Wrapped", isAll=False, isCategory=isCategory, isPhaseWrapped=True)
            readR.getRDGraphPhaseAll(group_items, "Unwrapped", ['psnr'], "Phase_Unwrapped", isAll=False, isCategory=isCategory, isPhaseWrapped=False)
            readR.getRDGraphPhaseAll(group_items, "Unwrapped", ['ssim'], "Phase_Unwrapped", isAll=False, isCategory=isCategory, isPhaseWrapped=False)

    if isAll:
        readR.getRDGraphPhaseAll(allFibers, "Wrapped", ['psnr'], "Phase_Wrapped", isAll=isAll, isPhaseWrapped=True)
        readR.getRDGraphPhaseAll(allFibers, "Wrapped", ['ssim'], "Phase_Wrapped", isAll=isAll, isPhaseWrapped=True)
        readR.getRDGraphPhaseAll(allFibers, "Unwrapped", ['psnr'], "Phase_Unwrapped", isAll=isAll, isPhaseWrapped=False)
        readR.getRDGraphPhaseAll(allFibers, "Unwrapped", ['ssim'], "Phase_Unwrapped", isAll=isAll, isPhaseWrapped=False)

def getMetricsCombined(fibers):
    """Create combined hologram/phase/PDA graphs for PSNR and SSIM.

    Args:
        fibers (list[str]): Sample IDs whose metric data will be aggregated.
    """
    for metric in ['psnr', 'ssim']:
        df_holo, _ = readR.getAllFibersDataComplex(fibers, metric)
        df_phase, _ = metricP.getAllFibersPhaseMetric(fibers, False, metric)
        df_pda, _ = metricP.getAllFibersPhaseMetric(fibers, True, metric)

        readR.getRDGraphCombined(df_holo, df_phase, df_pda, [metric], isAll=True)
