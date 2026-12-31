import modules.utils.compUtils as cd

'''
============================================================
FUNCTION INDEX
============================================================

STEP 3 - Cool-Chic Compression
--------------------------------
runCoolChic(holo_filter, filenameHolo, lambda_now, bits=8)
    Normalizes a complex hologram, compresses and decompresses it
    with the Cool-Chic codec, and denormalizes it back to complex form.
    Returns the reconstructed hologram, normalized components, and bounds.

============================================================
'''

def runCoolChic(holo_filter, filenameHolo, lambda_now, bits=8):
    """
    Compresses and decompresses a complex hologram using the Cool-Chic codec.

    Normalizes the complex matrix into real/imaginary integer arrays, runs the
    Cool-Chic compress/decompress pipeline, and denormalizes the output back
    to complex form.

    Args:
        holo_filter (ndarray): Complex hologram matrix to be compressed.
        filenameHolo (str): Identifier/name of the fiber for the hologram.
        lambda_now (str): Lambda parameter used to control compression.
        bits (int, optional): Bit depth for normalization. Defaults to 8.

    Returns:
        tuple:
            - holo_filter (ndarray): Reconstructed (denormalized) complex hologram.
            - holo_real (ndarray): Normalized real component.
            - holo_imag (ndarray): Normalized imaginary component.
            - info (dict): Min/max scaling bounds ('minR', 'maxR', 'minI', 'maxI').
    """

    # Normalizar o complexo em duas matrizes de inteiros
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

