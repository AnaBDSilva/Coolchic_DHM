
#%% ****************************************************
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity as ssim
import cv2
import modules.utils.processUtils as procUtils
import re
import modules.metrics.pda_metric as metricsP
from modules.utils.layout import FIBER_OUT_DIR, RESULTS_DIR, make_paths

colors = ['blue', 'red', 'green', 'orange', 'purple']
marker = ['o', 's', '>', '<', '^']
linestyle = ['-']
annotDist = [(0, 8), (0, -15), (-15, 0), (8, 0), (15, 0)]

script_dir = os.path.dirname(os.path.abspath(__file__))
base_root = os.path.dirname(script_dir) 

metricList = ['psnr', 'ssim']

mainFolder = "Fibras_glicerina"
PATH_MAP = {
    "FiberA": "FiberA_glicerina/",
    "FiberB": "FiberB_glicerina/",
    "cannabis": "cannabis_glicerina/"
}

###################################################################################################################################################
## Função genérica para a construção de gráficos                                                                                                                      ##
########################################################################################################################################################################

#metric = psnr or ssim  
def constructGraph(fiber_name, metric, dfList, labelList, title, outputName, isAll=False, isCategory=False, numberSamples=""):
    """Plot metric quality versus bitrate and save the graph.

    Args:
        fiber_name (str or list[str]): Sample ID for an individual plot or
            sample IDs for category/aggregate annotations.
        metric (str): Metric column, optionally prefixed with 'pda-'.
        dfList (list[DataFrame]): One rate/metric/lambda dataframe per curve.
        labelList (list[str]): Legend label for each dataframe.
        title (str): Plot title.
        outputName (str): Output image filename.
        isAll (bool): Save under RESULTS_DIR/graphs_of_results when True.
        isCategory (bool): Save under the category output folder when True
            and isAll is False.
        numberSamples (int or str): Sample-count text for aggregate annotations.

    The figure is saved to the directory selected by isAll/isCategory and
    displayed.
    """
    path = ""
    info = ""

    if not isAll and not isCategory:
        prefix = re.split(r"[_.]+", fiber_name)[0]
        path = PATH_MAP.get(prefix, "")
        info = fiber_name
    else:
        if isCategory:
            prefix = re.split(r"[_.]+", fiber_name[0])[0]
            path = PATH_MAP.get(prefix, "")
            info = f"{numberSamples} amostras do tipo {prefix}"
        elif isAll:
            fiberTypes = "FiberA, FiberB e cannabis"
            info = f"{numberSamples} amostras de {fiberTypes}"

    extraInfo = f"Pasta: {mainFolder}/{path}, Amostra: {info}"

    #caminho absoluto para os dados e output
    if isAll:
        output_dir = os.path.join(RESULTS_DIR, "graphs_of_results")
    elif isCategory:
        output_dir = os.path.join(FIBER_OUT_DIR, prefix+"_glicerina")
    else:
        output_dir = make_paths(fiber_name).root

    quality = metric.upper()
    if "-" in metric:
        metric = metric.split("-")[1]

    if metric == 'psnr':
        quality = quality + '(dB)'

    plt.figure(figsize=(10, 6))

    for i in range(0, len(dfList)):
        plt.plot(dfList[i]['rate'], dfList[i][metric], marker=marker[i], linestyle=linestyle[0], color=colors[i], label=labelList[i])
    
    plt.xlabel('Bitrate (bpp)', fontsize=12)
    plt.ylabel(f'Quality / {quality}', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.7)

    for i in range(0, len(dfList)):
        for _, row in dfList[i].iterrows():
            plt.annotate(f"λ={row['lmbda']:.1e}", (row['rate'], row[metric]), 
                        textcoords="offset points", xytext=annotDist[i], ha='center', fontsize=8, color=colors[i])
                
    plt.figtext(
        0.5,           
        0.035,          
        extraInfo,   
        ha='center',   
        fontsize=10, 
        style='italic',
        color='gray'
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)

    output_path = os.path.join(output_dir, outputName)
    plt.savefig(output_path)
    plt.show()


########################################################################################################################################################################
## Funções que criam e guardam como ficheiros os diferentes gráficos necessário                                                                                       ##
########################################################################################################################################################################

#ainda não tem forma de fazer o ssim, porque está se a usar o psnr calculado do cool chic
def getRDGraphsReIm(fiberList, metrics=['psnr']):
    """Plot Cool-Chic rate-distortion data for real and imaginary components.

    Args:
        fiberList (iterable[str]): Sample IDs to plot.
        metrics (iterable[str]): Metric names requested for the plots. The
            current component statistics provide PSNR.
    """
    for fiberOpt in fiberList:
        dfList = []
        labelList = []

        prefix = re.split(r"[_.]+", fiberOpt)[0]
        base_dir = os.path.join(make_paths(fiberOpt).root, "coolchic")
        df_real, df_imag = getStatsCoolChic(base_dir)

        dfList.append(df_real)
        dfList.append(df_imag)
        labelList.append('Real Component')
        labelList.append('Imaginary Component')

        for metricOpt in metrics:
            constructGraph(fiberOpt, metricOpt, dfList, labelList, f'Comparison ({metricOpt}): Real vs. Imaginary Matrix', f"resultsGraphReIm_{metricOpt}.png")

def getRDGraphComplex(fiberList, metrics=metricList):
    """Plot rate-distortion curves for reconstructed complex holograms.

    Args:
        fiberList (iterable[str]): Sample IDs to plot.
        metrics (iterable[str]): Metrics to plot: PSNR or SSIM.
    """
    labelList = ['Complex Hologram']

    for fiberOpt in fiberList:
        prefix = re.split(r"[_.]+", fiberOpt)[0]
        base_dir = os.path.join(make_paths(fiberOpt).root, "coolchic")

        for metricOpt in metrics:
            dfList = []

            if metricOpt == 'psnr':
                df_complex = getStatsCCComplex(base_dir)
            else:
                prefix = re.split(r"[_.]+", fiberOpt)[0]
                hologram_dir = make_paths(fiberOpt).hologram
                df_complex = getStatsCCComplexSSIM(base_dir, hologram_dir)
    
            dfList.append(df_complex)

            constructGraph(fiberOpt, metricOpt, dfList, labelList, f'Rate-Distortion Curve {metricOpt}: Complex Hologram', f"resultsGraphComplex_{metricOpt}.png")

def getRDGraphPhase(fiberList, phaseType, metrics, outputFilename, isAll=False, isCategory=False, isPhaseWrapped=False):    
    """Plot phase fidelity versus bitrate for each requested sample.

    Args:
        fiberList (iterable[str]): Sample IDs to plot.
        phaseType (str): Display label, typically 'Wrapped' or 'Unwrapped'.
        metrics (iterable[str]): Phase metrics to calculate and plot.
        outputFilename (str): Basename of the phase arrays to load.
        isAll (bool): Save the graph in the aggregate-results directory.
        isCategory (bool): Save it in the category-results directory.
        isPhaseWrapped (bool): Select the wrapped or unwrapped phase data.
    """
    labelList = ['Phase ' + phaseType]

    for fiberOpt in fiberList:
        for metricOpt in metrics:
            dfList = []
            df_data = metricsP.get_metric_fiber(fiberOpt, outputFilename, isPhaseWrapped, metricOpt)

            dfList.append(df_data)

            if isPhaseWrapped:
                metricOpt = "pda-" + metricOpt

            constructGraph(fiberOpt, metricOpt, dfList, labelList, f'{phaseType} phase fidelity vs. bitrate ({metricOpt.upper()})', f"resultsGraph_{metricOpt}_{outputFilename}.png", isAll=isAll, isCategory=isCategory)

def getRDGraphPhaseAll(fiberList, phaseType, metrics, outputFilename, isAll=True, isCategory=False, isPhaseWrapped=False):    
    """Aggregate phase metrics by lambda and save summary graphs and JSON.

    Args:
        fiberList (iterable[str]): Sample IDs included in the aggregate.
        phaseType (str): Display label, typically 'Wrapped' or 'Unwrapped'.
        metrics (iterable[str]): Phase metrics to calculate and aggregate.
        outputFilename (str): Basename of the phase arrays to load.
        isAll (bool): Select aggregate-results output handling.
        isCategory (bool): Label and name the output as a category aggregate.
        isPhaseWrapped (bool): Select the wrapped or unwrapped phase data.
    """
    for metricOpt in metrics:
        dfList = []

        labelList = ['Phase ' + phaseType]

        df_data, _ = metricsP.getAllFibersPhaseMetric(fiberList, isPhaseWrapped, metricOpt)

        base_dir = os.path.join(RESULTS_DIR, "numbers_of_results")

        if isPhaseWrapped:
            metricOpt = "pda-" + metricOpt
                
        nome_ficheiro = f"resultados_{phaseType}_{metricOpt}.json"
        save_path = os.path.join(base_dir, nome_ficheiro)
            
        dados_json = df_data.to_dict(orient='records')
        procUtils.save_json(save_path, dados_json)

        dfList.append(df_data)

        if isCategory:
            prefix = re.split(r"[_.]+", fiberList[0])[0]
            outputName =  f"resultsGraph_{metricOpt}_{outputFilename}_All{prefix}.png"
        else:
            outputName = f"resultsGraph_{metricOpt}_{outputFilename}_AllFibers.png"

        sampleNum = len(fiberList)

        constructGraph(fiberList, metricOpt, dfList, labelList, f'{phaseType} phase fidelity vs. bitrate ({metricOpt.upper()})', outputName, isAll=isAll, isCategory=isCategory, numberSamples=sampleNum)


def getRDGraphComplexAll(allFibers, metrics=metricList, isCategory=False, isAll=True):
    """Aggregate complex-hologram metrics by lambda and save graphs and JSON.

    Args:
        allFibers (iterable[str]): Sample IDs included in the aggregate.
        metrics (iterable[str]): Metrics to calculate: PSNR or SSIM.
        isCategory (bool): Label and name the output as a category aggregate.
        isAll (bool): Select aggregate-results output handling.
    """
    output_dir = os.path.join(RESULTS_DIR, "numbers_of_results")
    for metric in metrics:
        df_mediaTotal, _ = getAllFibersDataComplex(allFibers, metric)

        #guardar os dados para avaliar mais facilmente depois
        save_path = os.path.join(output_dir, f"resultados_media_{metric}.json")
        dados_json = df_mediaTotal.to_dict(orient='records')
        procUtils.save_json(save_path, dados_json)

        dfList = [df_mediaTotal]
        labelList = ['Complex Hologram']

        if isCategory:
            prefix = re.split(r"[_.]+", allFibers[0])[0]
            outputName =  f"resultsGraphComplex_{metric}_All{prefix}.png"
        else:
            outputName = f"resultsGraphComplex_{metric}_AllFibers.png"

        sampleNum = len(allFibers)

        constructGraph(allFibers, metric, dfList, labelList, f'Rate-Distortion Curve {metric}: Complex Hologram, All Samples', outputName, isAll=isAll, isCategory=isCategory, numberSamples=sampleNum)

#fazer os plots para o poster
def getRDGraphCombined(df_holo, df_phase, df_pda, metrics=metricList, isAll=True):
    """Plot precomputed complex, unwrapped-phase, and wrapped-PDA data.

    Args:
        df_holo (DataFrame): Complex-hologram metric data.
        df_phase (DataFrame): Unwrapped-phase metric data.
        df_pda (DataFrame): Wrapped-phase PDA metric data.
        metrics (iterable[str]): Metrics to plot, normally PSNR and SSIM.
        isAll (bool): Save the aggregate comparison under RESULTS_DIR.
    """
    for metric in metrics:
        if metric == 'psnr':
            metricName = 'PSNR'
            pdaMetric = 'PDA-PSNR'
        else:
            metricName = 'SSIM'
            pdaMetric = 'PDA-SSIM'

        dfList = []
        labelList = []

        dfList.append(df_holo)
        dfList.append(df_phase)
        dfList.append(df_pda)

        labelList.append(f'Complex Hologram ({metricName})')
        labelList.append(f'Unwrapped Phase ({metricName})')
        labelList.append(f'Wrapped Phase ({pdaMetric})')

        constructGraph("", metric, dfList, labelList, f'Rate-Distortion Curve {metricName}', f"resultsGraph_{metricName}_combined.png", isAll=isAll)

#faz um gráfico com as das métricas aplicadas à fase wrapped
def getRDGraphPDACombined(fiber_name, df_pda_psnr, df_pda_ssim, output_dir):
    """Plot wrapped-phase PDA-PSNR and PDA-SSIM with separate y-axes.

    Args:
        fiber_name (str): Sample name (not currently used in the plotted labels or filename).
        df_pda_psnr (DataFrame): PDA-PSNR data with rate and psnr columns.
        df_pda_ssim (DataFrame): PDA-SSIM data with rate and ssim columns.
        output_dir (str): Directory where the combined PNG is saved.

    Saves the figure as resultsGraph_PDA_combined.png and displays it.
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color1 = 'green'
    ax1.set_xlabel('Bitrate (bpp)', fontsize=12)
    ax1.set_ylabel('PDA-PSNR (dB)', color=color1, fontsize=12)
    ax1.plot(df_pda_psnr['rate'], df_pda_psnr['psnr'], marker='o', linestyle='-', color=color1, label='PDA-PSNR')
    ax1.tick_params(axis='y', labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = 'purple'
    ax2.set_ylabel('PDA-SSIM', color=color2, fontsize=12)
    ax2.plot(df_pda_ssim['rate'], df_pda_ssim['ssim'], marker='s', linestyle='--', color=color2, label='PDA-SSIM')
    ax2.tick_params(axis='y', labelcolor=color2)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=11)

    ax1.set_title('Wrapped-phase fidelity: PDA-PSNR and PDA-SSIM', fontsize=14, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.7)
    fig.tight_layout()

    output_path = os.path.join(output_dir, "resultsGraph_PDA_combined.png")
    fig.savefig(output_path)
    plt.show()

########################################################################################################################################################################
## Funções que vão buscar ou calcular as informações das métricas, juntando tudo em Dataframes                                                                        ##
########################################################################################################################################################################

def getStatsCoolChic(base_dir):
    """Read real and imaginary encoder statistics from lambda subfolders.

    Args:
        base_dir (str): Cool-Chic output directory containing lmbda_* folders.

    Returns:
        tuple: (real DataFrame, imaginary DataFrame), each sorted by bitrate
        and containing rate, PSNR, and lambda columns.
    """
    data_real = {'rate': [], 'psnr': [], 'lmbda': []}
    data_imag = {'rate': [], 'psnr': [], 'lmbda': []}

    lambda_dirs = glob.glob(os.path.join(base_dir, 'lmbda_*'))

    print(f"Found {len(lambda_dirs)} lambda folders: {lambda_dirs}. Extracting data...")

    print(base_dir)

    for l_dir in lambda_dirs:
        path_real = os.path.join(l_dir, 'logs_real', '0000-results_encoder.tsv')
        if os.path.exists(path_real):
            df_r = pd.read_csv(path_real, sep=r'\s+', engine='python')
            data_real['rate'].append(df_r['rate_bpp'].iloc[0])
            data_real['psnr'].append(df_r['psnr_db'].iloc[0])
            data_real['lmbda'].append(df_r['lmbda'].iloc[0])
            
        path_imag = os.path.join(l_dir, 'logs_imag', '0000-results_encoder.tsv')
        if os.path.exists(path_imag):
            df_i = pd.read_csv(path_imag, sep=r'\s+', engine='python')
            data_imag['rate'].append(df_i['rate_bpp'].iloc[0])
            data_imag['psnr'].append(df_i['psnr_db'].iloc[0])
            data_imag['lmbda'].append(df_i['lmbda'].iloc[0])

    df_real = pd.DataFrame(data_real).sort_values(by='rate')
    df_imag = pd.DataFrame(data_imag).sort_values(by='rate')

    return df_real, df_imag

def getStatsCCComplex(base_dir):
    """Combine real/imaginary Cool-Chic PSNR statistics into complex PSNR.

    Args:
        base_dir (str): Cool-Chic output directory containing lambda folders.

    Returns:
        DataFrame: Combined bitrate, PSNR, and lambda values sorted by bitrate.
            Assumes 8-bit component PSNR data and combines five rows from each
            component dataframe by row position.
    """
    df_r, df_i = getStatsCoolChic(base_dir)
    data_complex = {'rate': [], 'psnr': [], 'lmbda': []}
    MAX_VAL = 255

    for i in range(0,5):
        total_bpp = df_r['rate'].iloc[i] + df_i['rate'].iloc[i]

        mse_real = (MAX_VAL**2) / (10**(df_r['psnr'].iloc[i] / 10))
        mse_imag = (MAX_VAL**2) / (10**(df_i['psnr'].iloc[i] / 10))
        
        mse_complex = mse_real + mse_imag
        psnr_complex = 10 * np.log10((MAX_VAL**2) / mse_complex)
        
        data_complex['rate'].append(total_bpp)
        data_complex['psnr'].append(psnr_complex)
        data_complex['lmbda'].append(df_r['lmbda'].iloc[i])

    df_complex = pd.DataFrame(data_complex).sort_values(by='rate')
    
    return df_complex

def get_complex_ssim_quantized(orig_real, orig_imag, recon_real, recon_imag):
    """Compute one SSIM score for real/imaginary data stacked as two channels.

    Args:
        orig_real (ndarray): Original real component on the 8-bit scale.
        orig_imag (ndarray): Original imaginary component on the 8-bit scale.
        recon_real (ndarray): Reconstructed real component on the same scale.
        recon_imag (ndarray): Reconstructed imaginary component on the same scale.

    Returns:
        float: Multichannel SSIM with data_range=255.
    """
    orig_stack = np.stack([orig_real, orig_imag], axis=-1).astype(np.float64)
    recon_stack = np.stack([recon_real, recon_imag], axis=-1).astype(np.float64)

    data_range = 255  
    return ssim(orig_stack, recon_stack, data_range=data_range, channel_axis=-1)

def load_decoded_quantized(l_dir, filename="holo_order", bits=8):
    """Load decoded real and imaginary PPM images as grayscale arrays.

    Args:
        l_dir (str): Lambda output directory containing decoded PPM files.
        filename (str): Shared filename prefix.
        bits (int): Bit depth encoded in each PPM filename.

    Returns:
        tuple: (real array, imaginary array), using the first channel if the
        PPM image is returned with multiple channels.
    """
    path_r = os.path.join(l_dir, f"{filename}_real_{bits}bits_decomp.ppm")
    path_i = os.path.join(l_dir, f"{filename}_imag_{bits}bits_decomp.ppm")

    img_real = cv2.imread(path_r, cv2.IMREAD_UNCHANGED)
    img_imag = cv2.imread(path_i, cv2.IMREAD_UNCHANGED)

    if len(img_real.shape) == 3:
        img_real = img_real[:, :, 0]
    if len(img_imag.shape) == 3:
        img_imag = img_imag[:, :, 0]

    return img_real, img_imag

def getStatsCCComplexSSIM(base_dir, hologram_dir):
    """Calculate complex-hologram SSIM for each lambda with decoded images.

    Original and decoded real/imaginary components are compared jointly as
    two-channel, 8-bit quantized images.

    Args:
        base_dir (str): Cool-Chic output directory containing lambda folders.
        hologram_dir (str): Directory containing the original 8-bit component
            PNGs.

    Returns:
        DataFrame: SSIM, total bitrate, and lambda rows sorted by bitrate.
    """
    df_r, df_i = getStatsCoolChic(base_dir)  

    orig_real = cv2.imread(os.path.join(hologram_dir, "holo_order_real_8bits.png"), cv2.IMREAD_UNCHANGED)
    orig_imag = cv2.imread(os.path.join(hologram_dir, "holo_order_imag_8bits.png"), cv2.IMREAD_UNCHANGED)

    data = {'rate': [], 'ssim': [], 'lmbda': []}
    lambda_dirs = glob.glob(os.path.join(base_dir, 'lmbda_*'))

    for l_dir in lambda_dirs:
        recon_real_path = os.path.join(l_dir, "holo_order_real_8bits_decomp.npy")
        recon_imag_path = os.path.join(l_dir, "holo_order_imag_8bits_decomp.npy")
        if not (os.path.exists(recon_real_path) and os.path.exists(recon_imag_path)):
            continue

        folder_lmbda_str = os.path.basename(l_dir).replace("lmbda_", "")
        folder_lmbda_val = float(folder_lmbda_str)

        recon_real, recon_imag = load_decoded_quantized(l_dir)
        ssim_val = get_complex_ssim_quantized(orig_real, orig_imag, recon_real, recon_imag)

        match_r = df_r[np.isclose(df_r['lmbda'].astype(float), folder_lmbda_val)]
        match_i = df_i[np.isclose(df_i['lmbda'].astype(float), folder_lmbda_val)]

        if match_r.empty or match_i.empty:
            print(f"Warning: could not find the bitrate for {l_dir} (lambda={folder_lmbda_val})")
            continue

        total_bpp = match_r['rate'].iloc[0] + match_i['rate'].iloc[0]

        data['rate'].append(total_bpp)
        data['ssim'].append(ssim_val)
        data['lmbda'].append(folder_lmbda_val)

    return pd.DataFrame(data).sort_values(by='rate')

def getAllFibersDataComplex(allFibers, metric='psnr'):
    """Combine complex-hologram metric data across samples.

    Args:
        allFibers (iterable[str]): Sample IDs to process.
        metric (str): Metric to calculate: 'psnr' or 'ssim'.

    Returns:
        tuple: (mean-by-lambda DataFrame, concatenated per-sample DataFrame).

    Raises:
        ValueError: If metric is not 'psnr' or 'ssim'.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_root = os.path.dirname(script_dir)

    dfs_list = []
    for fiber in allFibers:
        prefix = re.split(r"[_.]+", fiber)[0]
        base_dir = os.path.join(make_paths(fiber).root, "coolchic")

        if metric == 'psnr':
            df_complex = getStatsCCComplex(base_dir)
        elif metric == 'ssim':
            hologram_dir = make_paths(fiber).hologram
            df_complex = getStatsCCComplexSSIM(base_dir, hologram_dir)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        if not df_complex.empty:
            dfs_list.append(df_complex)

    df_total = pd.concat(dfs_list, ignore_index=True)
    df_total['lmbda'] = df_total['lmbda'].round(10)
    df_mean = df_total.groupby('lmbda').mean().reset_index()

    return df_mean, df_total