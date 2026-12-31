#%%

import importlib
from pyDHM import utils
importlib.reload(utils)

from pyDHM import numProp
importlib.reload(numProp)
import numpy as np

import cv2

import os
import glob
import re
import pandas as pd
import matplotlib.pyplot as plt
import modules.utils.processUtils as procUtils
import modules.metrics.readResults as readR
from modules.utils.layout import RESULTS_DIR, make_paths

from skimage.metrics import structural_similarity as ssim

########################################################################################################################################################################
## Implementação de métricas adaptadas à fase                                                                                                              ##
########################################################################################################################################################################

pi_val = np.pi

#garante que está entre -pi e pi
def wrap(mt):
    """Wrap phase values into the interval [-pi, pi).

    Args:
        mt (ndarray): Phase value or array of phase values in radians.

    Returns:
        ndarray: Wrapped phase values.
    """
    aux = np.mod((mt + pi_val), 2*pi_val)
    res = aux - pi_val

    return res

# Diferença circular mínima
#devolve a diferença mais pequena quando circular
def scd(mt1, mt2):
    """Compute the signed shortest circular difference between two phases.

    Args:
        mt1 (ndarray): First phase value or array in radians.
        mt2 (ndarray): Second phase value or array in radians.

    Returns:
        ndarray: Wrapped difference mt1 - mt2 in [-pi, pi).
    """
    res = wrap(mt1 - mt2)

    return res

# Erro quadrático médio circular
def cmse(mt1, mt2):
    """Compute mean squared circular error between phase arrays.

    Args:
        mt1 (ndarray): First phase array in radians.
        mt2 (ndarray): Second phase array in radians.

    Returns:
        float: Mean squared shortest wrapped phase difference.
    """
    sq = np.square(scd(mt1, mt2))
    res = np.mean(sq)

    return res

# PSNR circular
def cpsnr(mt1, mt2, bits):
    """Compute circular PSNR using the selected integer intensity range.

    Args:
        mt1 (ndarray): Reference phase array in radians.
        mt2 (ndarray): Compared phase array in radians.
        bits (int): Supported range selector: 8 or 16 bits.

    Returns:
        float: 10*log10(peak_value / circular_mse), where peak_value is 255
        for 8 bits or 65535 for 16 bits.
    """
    if bits == 8:
        max = 255
    elif bits == 16:
        max = 65535
    
    aux = max / cmse(mt1, mt2)
    res = 10 * np.log10(aux)

    return res

#normaliza uma distribuição de uma fase
def pda_1(ph1, c=0):
    """Center and wrap a phase distribution, applying the PDA half-cycle rule.

    Args:
        ph1 (ndarray): Phase array in radians.
        c (float): Additional phase offset in radians.

    Returns:
        ndarray: Normalized phase array wrapped to [-pi, pi).
    """
    aux = ph1 - np.mean(ph1)
    ph1_res = wrap(aux)

    aux2 = ph1_res - np.mean(ph1_res)
    ph1_res2 = wrap(aux2)

    cond = np.mean(np.abs(ph1_res2))
    if cond > (pi_val/2) :
        res = wrap(ph1_res2 + c + pi_val)
    else:
        res = wrap(ph1_res2 + c)

    return res

#faz o shift do 2(comprimido) para o 1(original)
def pda_2(ph1, ph2):
    """Normalize two phases and align the second to the first by circular mean.

    Args:
        ph1 (ndarray): Reference phase array in radians.
        ph2 (ndarray): Compared phase array in radians.

    Returns:
        tuple: (aligned ph2, normalized ph1), both wrapped to [-pi, pi).
    """
    ph1_norm = pda_1(ph1)
    ph2_norm = pda_1(ph2)
    aux = ph2_norm + np.mean(scd(ph1_norm, ph2_norm))

    #este res é o resultado final do ph2
    res = wrap(aux)
    return res, ph1_norm

def phase_psnr(ph1, ph2, is_wrapped=True):
    """Compute PSNR from the direct mean squared error of two phase arrays.

    The peak range is 2*pi when is_wrapped is true; otherwise it is the
    range of ph1.

    Args:
        ph1 (ndarray): Reference array.
        ph2 (ndarray): Compared array.
        is_wrapped (bool): Selects the peak range used in the PSNR formula.

    Returns:
        float: PSNR in dB.
    """
    ph1 = ph1.astype(np.float64)
    ph2 = ph2.astype(np.float64)
    
    if is_wrapped:
        data_range = 2 * np.pi 
    else:
        data_range = ph1.max() - ph1.min()

    mse = np.mean((ph1 - ph2) ** 2)
    psnr = 10 * np.log10((data_range **2) / mse)
    
    return psnr

# ph1 -> fase wrapped antes de comprimir (depois do pda_1)
# ph2 -> fase wrapped depois de comprimir (depois do pda_2)
def pda_psnr(ph1, ph2, isWrapped=True):
    """Compute PDA-PSNR after phase alignment and cosine/sine encoding.

    Args:
        ph1 (ndarray): Reference phase array in radians.
        ph2 (ndarray): Compared phase array in radians.
        isWrapped (bool): Selects the data range for component PSNR values.

    Returns:
        float: Root-mean-square of the cosine and sine component PSNR values.
    """
    ph2_norm, ph1_norm = pda_2(ph1, ph2)

    #separar cada uma em real e imaginário
    ph1_real = np.cos(ph1_norm)
    ph1_imag = np.sin(ph1_norm)
    
    ph2_real = np.cos(ph2_norm)
    ph2_imag = np.sin(ph2_norm)

    #calcular a métrica no conjunto dos reais e no dos imaginarios 
    mt_real = phase_psnr(ph1_real, ph2_real, isWrapped) # ph1_real e ph2_real
    mt_imag = phase_psnr(ph1_imag, ph2_imag, isWrapped) # ph1_imag e ph2_imag

    #fazer a média dos resultados
    res = np.sqrt((mt_real**2 + mt_imag**2) / 2)
    print("PSNR WRAPPED PHASE - " + str(res))
    return res

def pda_ssim(ph1, ph2, isWrapped):
    """Compute PDA-SSIM after aligning the compared phase to the reference.

    Wrapped phases are compared as cosine and sine components; unwrapped
    phases are compared directly after PDA normalization.

    Args:
        ph1 (ndarray): Reference phase array in radians.
        ph2 (ndarray): Compared phase array in radians.
        isWrapped (bool): Selects wrapped or unwrapped comparison.

    Returns:
        float: SSIM score, averaged over cosine and sine for wrapped phases.
    """
    ph2_norm, ph1_norm = pda_2(ph1, ph2)

    if isWrapped:
        ph1_real = np.cos(ph1_norm)
        ph1_imag = np.sin(ph1_norm)
        
        ph2_real = np.cos(ph2_norm)
        ph2_imag = np.sin(ph2_norm)

  
        mt_real = ssim(ph1_real, ph2_real, data_range=2.0, full=False) 
        mt_imag = ssim(ph1_imag, ph2_imag, data_range=2.0, full=False)

        res = (mt_real + mt_imag) / 2.0
        print("SSIM WRAPPED PHASE - " + str(res))
        
    else:
        dynamic_range = ph1_norm.max() - ph1_norm.min()
        
        res = ssim(ph1_norm, ph2_norm, data_range=dynamic_range, full=False)
        print("SSIM UNWRAPPED PHASE - " + str(res))

    return res

########################################################################################################################################################################
## Calcular valores das métricas e criar o gráfico para as métricas da fase                                                                                           ##
########################################################################################################################################################################

def get_metric_fiber(fiber_name, outputFilename, isPhaseWrapped, metric='psnr'):
    """Load per-lambda phase metric values for one sample.

    Args:
        fiber_name (str): Full sample ID used to locate its outputs.
        outputFilename (str): Phase array basename, such as Phase_Wrapped.
        isPhaseWrapped (bool): Whether the stored phase is wrapped.
        metric (str): Metric to calculate: 'psnr' or 'ssim'.

    Returns:
        DataFrame: Rows with bitrate, metric value, and lambda, sorted by rate.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    paths = make_paths(fiber_name)
    compressed_dir = os.path.join(paths.root, "coolchic")
    reference_dir = paths.reference

    data = {'rate': [], metric: [], 'lmbda': []}
    df_complex = readR.getStatsCCComplex(compressed_dir)

    lambda_dirs = glob.glob(os.path.join(compressed_dir, 'lmbda_*'))

    for l_dir in lambda_dirs:
        path_cp = os.path.join(l_dir, 'phase', outputFilename + '.npy')
        path_rf = os.path.join(reference_dir, outputFilename + '.npy')
            
        phase_cp = np.load(path_cp)
        phase_rf = np.load(path_rf)

        if metric == 'psnr':
            if isPhaseWrapped:
                val = pda_psnr(phase_rf, phase_cp, isPhaseWrapped)
            else:
                val = phase_psnr(phase_rf, phase_cp, False)
        elif metric == 'ssim':
            val = pda_ssim(phase_rf, phase_cp, isPhaseWrapped)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        pathSplit = re.split(r"[_.]+", l_dir)
        print(pathSplit)
        lambda_val = pathSplit[-1]

        lin = df_complex[df_complex['lmbda'] == float(lambda_val)]
        bpp = lin['rate'].iloc[0]

        data[metric].append(val)
        data['lmbda'].append(float(lambda_val))
        data['rate'].append(bpp)

    df_data = pd.DataFrame(data).sort_values(by='rate')
    return df_data

def getAllFibersPhaseMetric(allFibers, isPhaseWrapped, metric='psnr'):
    """Aggregate a phase metric across samples, grouped by lambda.

    Args:
        allFibers (iterable[str]): Sample IDs to process.
        isPhaseWrapped (bool): Whether the stored phase is wrapped.
        metric (str): Metric to calculate: 'psnr' or 'ssim'.

    Returns:
        tuple: (mean-by-lambda DataFrame, per-sample DataFrame), or None if
        no sample contains metric data.
    """
    if isPhaseWrapped:
        outputFilename = "Phase_Wrapped"
    else:
        outputFilename = "Phase_Unwrapped"

    dfs_list = []

    for fiber in allFibers:
        df_complex = get_metric_fiber(fiber, outputFilename, isPhaseWrapped, metric)

        if not df_complex.empty:
            dfs_list.append(df_complex)

    if dfs_list:
        df_total = pd.concat(dfs_list, ignore_index=True)
    else:
        print("No data found to generate the plot.")
        return 

    df_meanTotal = df_total.groupby('lmbda').mean().reset_index()

    return df_meanTotal, df_total

########################################################################################################################################################################
## Aplicar métricas de correlação e salvar os resultados                                                                                                              ##
########################################################################################################################################################################

def applyCorrelationMetrics(base_dir=None, output_dir=None):
    """Compute Pearson and Spearman correlations between saved metric sets.

    Args:
        base_dir (str, optional): Directory containing the metric JSON files.
            Defaults to RESULTS_DIR/numbers_of_results.
        output_dir (str, optional): Directory for correlation JSON files.
            Defaults to DataOut/correlation_metrics when using the default base_dir.
    """
    if base_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        base_dir = os.path.join(RESULTS_DIR, "numbers_of_results")
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.dirname(base_dir)), "correlation_metrics")

    for metric in ['psnr', 'ssim']:
        path_complex = os.path.join(base_dir, f"resultados_media_{metric}.json")
        path_wrapped = os.path.join(base_dir, f"resultados_Wrapped_{metric}.json")
        path_unwrapped = os.path.join(base_dir, f"resultados_Unwrapped_{metric}.json")
        
        df_complex = loadAllMetricsJson(path_complex, metric, "Complexo")
        df_wrapped = loadAllMetricsJson(path_wrapped, metric, "Wrapped")
        df_unwrapped = loadAllMetricsJson(path_unwrapped, metric, "Unwrapped")
        
        dfs_val = [df for df in [df_complex, df_wrapped, df_unwrapped] if df is not None]
        
        if len(dfs_val) < 2:
            print("Not enough data to compare metrics. Check the JSON files.")
            continue
            
        #alinhar pelo valor lambda
        df_final = pd.concat(dfs_val, axis=1, join='inner')
        
        matrix_pearson = df_final.corr(method='pearson')
        matrix_spearman = df_final.corr(method='spearman')
        
        correlation_data = {
            "pearson": matrix_pearson.to_dict(),
            "spearman": matrix_spearman.to_dict()
        }
        
        correlationPath = os.path.join(output_dir, f"correlacoes_finais_{metric}.json")
                
        procUtils.save_json(correlationPath, correlation_data)

def loadAllMetricsJson(filepath, metric, element):
    """Load a metric summary JSON and index its values by lambda.

    Args:
        filepath (str): Path to a JSON summary containing lambda values.
        metric (str): Metric suffix added to each data column.
        element (str): Data-element suffix added to each data column.

    Returns:
        DataFrame: Metric columns indexed by rounded floating-point lambda.
    """
    df = pd.read_json(filepath)
    
    #garantir que os lambda estao todos no mesmo formato
    df['lmbda'] = df['lmbda'].astype(float)
    df['lmbda'] = df['lmbda'].round(10)
    
    df = df.set_index('lmbda')
    
    #só queremos as métrica, nao precisamos do rate
    if 'rate' in df.columns:
        df = df.drop(columns=['rate'])
        
    df.columns = [f"{col}_{metric}_{element}" for col in df.columns]
    return df

    