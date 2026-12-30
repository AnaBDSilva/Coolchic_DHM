import modules.utils.compUtils as cd

'''
============================================================
FUNCTION INDEX
============================================================
 
STEP 3 - Cool-Chic Compression
--------------------------------
runCoolChic(filenameHolo, lambda_now)
    Runs the Cool-Chic codec to compress and decompress the
    normalized hologram, then denormalizes back to complex form.
 

============================================================
'''


def runCoolChic(holo_filter, filenameHolo, lambda_now, bits=8):
    '''
    runs the cool-chic codec to compress the normalized hologram
    then it decompress the results from the compression, saves the max and min and denomalizes back to the full complex hologram

    Parameters
    ----
    filenameHolo : str
        name of the fiber that the hologram belongs to
    lambda_now : str
        indicates the lambda parameter that is being used in the compression

    Returns
    ----
    holo_filter : ndarray
        the hologram after undergoing compression and decompression, already denormalized
    '''

    #normalizar de complexo para duas matrizes de inteiro
    #normalizar e salvar o hologramas para futura compressão
    holo_real, holo_imag, minR, maxR, minI, maxI = cd.normalizeComplexMatrix(holo_filter, bits)

    #print(f"A comprimir {filenameHolo} com lambda {lambda_now}...")
    cd.compress_hologram(filenameHolo, lambda_now, bits, filename="holo_order")
    cd.decompress_hologram(filenameHolo, lambda_now, bits, filename="holo_order")

    info = {
            "minR": float(minR),
            "maxR": float(maxR),
            "minI": float(minI),
            "maxI": float(maxI)
    }
        
    holo_filter = cd.denormalizeRealImag(filenameHolo, lambda_now, bits, minR, maxR, minI, maxI, filename="holo_order")

    return holo_filter, holo_real, holo_imag, info

