# Todas as operações são efetuadas com NumPy
import numpy as np

# Representação e visualização dos resultados
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Biblioteca OpenCV para manipulação e visualização de imagens.
import cv2

# Operações e funções de processamento de imagem da biblioteca scikit-learn
from skimage.measure import label, regionprops
from skimage.filters import threshold_otsu

import importlib
from pyDHM import utils
importlib.reload(utils)

def threshold_FT(FT_holo, M, N):

    """
    Removes the DC term from the Fourier spectrum, normalizes intensity, and binarizes it using Otsu's method.

    Args:
        FT_holo (ndarray): Complex Fourier transform of the hologram.
        M (int): Number of rows in FT_holo.
        N (int): Number of columns in FT_holo.

    Returns:
        ndarray: Binary spectrum mask (1 = above threshold, 0 = background).
    """
    
    # Calcular a intensidade (amplitude) da imagem transformada
    I = np.sqrt(np.abs(FT_holo))
    
    # Set a region around the center of the image to zero intensity (DC term removal)
    px = 30
    I[M//2-px:M//2+px, N//2-px:N//2+px] = 0
    
    # Mostrar a imagem resultante
    #plt.figure(); plt.imshow(I, cmap='gray'); plt.title('DC removed');  plt.gca().set_aspect('equal', adjustable='box'); plt.show()
    
    mi = np.min(np.min(I)); mx = np.max(np.max(I))
    I = 255*(I - mi)/(mx - mi)

    # Create a binary image by thresholding the intensity image
    # Calcular o histograma
    hist, bins = np.histogram(I, bins=16)
    # Calcular o limiar pelo método de Otsu
    threshold = threshold_otsu(bins)
    # Binarizar a imagem usando o limiar calculado
    BW = np.where(I > threshold, 1, 0)
    
    # Mostrar a imagem binária resultante
    #plt.figure(); plt.imshow(BW, cmap='gray'); plt.title('Thresholded image');  plt.gca().set_aspect('equal', adjustable='box'); plt.show()
    
    # Devolver a imagem binária
    return BW
  
def get_plus1(bw):

    """
    Keeps the two largest connected components and returns the first labeled
    component's geometry as the candidate +1 order. The sign is not inferred;

    Args:
        bw (ndarray): Binary thresholded hologram spectrum.

    Returns:
        tuple:
            - plus_coor (list[float]): Center coordinates [row, col] of the candidate treated as the +1 order.
            - m (int): Bounding box height (rows).
            - n (int): Bounding box width (columns).
            - p (float): Vertical distance from spectrum center to +1 order center.
            - q (float): Horizontal distance from spectrum center to +1 order center.
            - col_min (int): Left column index of the bounding box.
            - row_min (int): Top row index of the bounding box.
            - width (int): Bounding box width.
            - heigth (int): Bounding box height.
            - circle_radius (float): Suggested circular mask radius (distance / 3).
    """
    
    # Isolar as ordens de difração +1
    cc = label(bw, connectivity=1)
    numPixels = [len(cc[cc == i]) for i in range(1, cc.max()+1)]
    numPixels = np.array(numPixels) # convert the list to a NumPy array
    max_index = np.unravel_index(numPixels.argmax(), numPixels.shape)     # Encontrar os índices do valor máximo
    numPixels[max_index] = 0     # Definir como zero os valores nesses índices (ordem +1)
    second_max_index = np.unravel_index(numPixels.argmax(), numPixels.shape)     # Encontrar os índices do segundo maior valor (ordem -1)
        
    M, N = bw.shape
    for i in range (M):
        for j in range (N):
            if cc[i,j] != max_index[0] + 1 and cc[i,j] != second_max_index[0] + 1:
                bw[i,j] = 0
                cc[i,j] = 0

    terms = regionprops(cc)     # Calcular as propriedades das regiões da imagem binária
    plus1 = terms[0].bbox     #; print (plus1) # Obter a caixa delimitadora da primeira região
    plus_coor = [(plus1[0] + plus1[2]) / 2, (plus1[1] + plus1[3]) / 2]     # Calcular o centro da caixa delimitadora
    M, N = bw.shape     # Obter as dimensões da imagem binária
    dc_coor = [M / 2, N / 2]     # Calcular o centro da imagem
    p_and_q = abs(np.subtract(plus_coor, dc_coor))     # Calcular a diferença absoluta entre o centro da caixa delimitadora e o centro da imagem

    # Apenas se for necessário desenhar o retângulo ou outros elementos
    # Create a figure and plot the data
    fig, ax = plt.subplots(); ax.imshow(bw, cmap='gray'); 
    rect = Rectangle((plus1[1],plus1[0]), np.abs(plus1[1] - plus1[3]), np.abs(plus1[0] - plus1[2]), linewidth=3, edgecolor='r', facecolor='none')     # Desenhar o retângulo
    ax.add_patch(rect);     plt.title('+1 diffraction order location'); plt.show()     # Mostrar o gráfico
    
    # Valores de p, q, m e n (artigo de Min e Kemper)
    #box_size = terms[0].bbox
    m = np.abs(plus1[0] - plus1[2])
    n = np.abs(plus1[1] - plus1[3])
    p = p_and_q[0]
    q = p_and_q[1]
    print(f"P: {p} Q: {q}"); print(f"M: {m} N: {n}")
    
    ## calcular a norma do vetor entre o centro da ordem +/-1 e o centro da imagem
    distance = np.linalg.norm(p_and_q)
    circle_radius = distance / 3

    #outras coordenadas uteis da caixa
    col_min = plus1[1]
    row_min = plus1[0]
    # w e h são as dimensões da caixa
    width = plus1[3] - plus1[1]
    heigth = plus1[2] - plus1[0]

    return plus_coor, m, n, p, q, col_min, row_min, width, heigth, circle_radius

def filter_center_plus1(FT_holo, plus_coor, circle_radius):

    """
    Applies a circular mask to isolate the +1 order in the Fourier domain and returns the spatial field.

    Args:
        FT_holo (ndarray): Complex Fourier transform of the hologram.
        plus_coor (list[float]): Center coordinates [row, col] of the +1 order.
        circle_radius (float): Radius of the circular mask in pixels.

    Returns:
        tuple:
            - final_field (ndarray): Reconstructed complex field (inverse FFT of masked spectrum).
            - masked (ndarray): Masked Fourier spectrum.
    """
    
    # A circle based mask
       
    # Obter as dimensões da matriz FT_holo
    w, h = FT_holo.shape

    # Criar uma máscara preta
    mask = np.zeros((h, w), dtype=np.uint8)

    center = (int(plus_coor[1]), int(plus_coor[0]))
    radius = int(circle_radius)
     
    # Desenhar um círculo branco preenchido
    cv2.circle(mask, center, radius, 255, thickness=-1)
    #cv2.imwrite(dir_inic+"mask.png", mask)

    plt.figure(figsize=(6, 6))
    plt.imshow(mask, cmap='gray')
    plt.title('Mask visualization')
    plt.axis('off') 
    plt.show()

    masked = FT_holo * mask
    #cv2.imwrite(filenm, masked)

    display_image = utils.intensity(masked, True)

    plt.figure(figsize=(10, 10))
    plt.imshow(display_image, cmap='gray')
    plt.title('Masked FT')
    plt.colorbar()
    plt.show()

    final_field = np.fft.ifft2(np.fft.ifftshift(masked)).astype(complex)

    return final_field, masked

def get_center_plus1_only(masked_full, center, radius):
    """
    Crops the masked +1 order region from the full spectrum and returns its inverse FFT.

    Args:
        masked_full (ndarray): Full-size masked Fourier spectrum.
        center (list[float]): Center coordinates [row, col] of the +1 order.
        radius (float): Crop half-size (radius) in pixels.

    Returns:
        tuple:
            - final_field (ndarray): Complex field from the cropped +1 order.
            - x_min (int): Starting column index of the crop.
            - y_min (int): Starting row index of the crop.
    """
    h, w = masked_full.shape
    cx, cy = int(center[1]), int(center[0])
    radius = int(radius)
    
    y_min = max(0, cy - radius)
    y_max = min(h, cy + radius)
    x_min = max(0, cx - radius)
    x_max = min(w, cx + radius)
    
    cropped_FT = masked_full[y_min:y_max, x_min:x_max]
    
    final_field = np.fft.ifft2(np.fft.ifftshift(cropped_FT)).astype(complex)
    
    return final_field, x_min, y_min


def pad_with_zeros(small_matrix, target_size, y_start, x_start):
    """
    Places a cropped +1 order back at its original frequency-domain position with zero-padding.

    Args:
        small_matrix (ndarray): Cropped +1 order field in the spatial domain.
        target_size (int): Output square dimension (target_size x target_size).
        y_start (int): Starting row index in the full spectrum.
        x_start (int): Starting column index in the full spectrum.

    Returns:
        ndarray: Zero-padded complex field in the spatial domain.
    """
    FT_small = np.fft.fftshift(np.fft.fft2(small_matrix))
    
    h_small, w_small = FT_small.shape
    
    FT_large = np.zeros((target_size, target_size), dtype=complex)
    
    FT_large[y_start : y_start + h_small, x_start : x_start + w_small] = FT_small
    
    large_matrix = np.fft.ifft2(np.fft.ifftshift(FT_large))
    
    return large_matrix


    