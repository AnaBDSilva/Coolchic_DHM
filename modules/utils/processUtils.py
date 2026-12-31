import sys, os
import numpy as np
import json
from modules.utils.layout import make_paths

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

########################################################################################################################################################################
## Pré-processamento                                                                                                                                                  ##
########################################################################################################################################################################

def calc_zobj(zi, t, M, Mag):
    """
    Converts an image-plane propagation distance to the corresponding object-plane distance.

    Args:
        zi (float): Image-plane distance.
        t (float): Tube lens focal length.
        M (float): Objective magnification.
        Mag (float): Total transverse magnification.

    Returns:
        float: Object-plane distance (zobj).
    """
    fl = t/M

    zobj = zi*fl/(Mag*(zi + fl*Mag))
    return zobj

def variance_norm(imagen):
    """
    Computes the normalized variance focus metric of a 2D image.

    Args:
        imagen (ndarray): 2D intensity image.

    Returns:
        float: Normalized variance value.
    """
    y, x = imagen.shape

    media = np.mean(imagen)

    resultado = np.sum((imagen - media) ** 2) / (x * y * media)

    return resultado

def Rect_Window(Nx, Ny, eta, w):
    """
    Generates a 2D rectangular Tukey apodization window.

    Args:
        Nx (int): Window width (columns).
        Ny (int): Window height (rows).
        eta (float): Inner flat-top radius (0 < eta < 1 - w).
        w (float): Cosine taper width (w < 1 - eta).

    Returns:
        ndarray: 2D apodization window of shape (Ny, Nx).
    """

    # Equivalente a linspace(-1,1,N) do MATLAB
    x = np.linspace(-1, 1, Nx)
    y = np.linspace(-1, 1, Ny)

    # A indexação predefinida='xy' do NumPy corresponde a meshgrid(x,y) do MATLAB
    X, Y = np.meshgrid(x, y)

    # Masks
    mask1 = np.abs(X / (w + eta)) > 1
    mask2 = np.abs(X / eta) < 1
    mask3 = np.abs(Y / (w + eta)) > 1
    mask4 = np.abs(Y / eta) < 1

    # Janela ao longo de X
    window1 = np.cos((np.pi / (2 * w)) * (np.abs(X) - eta))
    window1[mask2] = 1
    window1[mask1] = 0

    # Janela ao longo de Y
    window2 = np.cos((np.pi / (2 * w)) * (np.abs(Y) - eta))
    window2[mask4] = 1
    window2[mask3] = 0

    # Multiplicação elemento a elemento (MATLAB: .*)
    window = window1 * window2

    return window

def pre_process(recParams, IH):
    """
    Decimates (if enabled) and centrally crops or zero-pads the hologram to
    exactly recParams.nout by recParams.nout pixels.

    Args:
        recParams (ReconstructionParams): Reconstruction parameters (decmt, nout).
        IH (ndarray): Raw 2D input hologram.

    Returns:
        ndarray: Square pre-processed hologram of shape (nout, nout).
    """
    # Recortar o holograma original (decimação)
    if recParams.decmt:
        IH = IH[::2, ::2]

    M, N = IH.shape
    print(IH.shape)

    Nin = min(M, N)
    Nmax = max(M, N)

    M2 = M // 2
    N2 = N // 2
    Nout2 = recParams.nout // 2
    Nin2 = Nin // 2

    # Caso 1: recortar para obter um quadrado menor
    if recParams.nout <= Nin:
        print("Case 1")
        u1 = IH[M2 - Nout2 : M2 + Nout2,
                N2 - Nout2 : N2 + Nout2]

    # Caso 2: recortar para obter um quadrado e depois adicionar preenchimento
    elif recParams.nout > Nin and recParams.nout < Nmax:
        print("Case 2")
        IH = IH[M2 - Nin2 : M2 + Nin2,
                N2 - Nin2 : N2 + Nin2]
        pad = (recParams.nout - Nin) // 2
        u1 = np.pad(IH,
                    ((pad, pad), (pad, pad)),
                    mode='constant')

    # Caso 3: adicionar preenchimento diretamente
    else:
        print("Case 3")
        pad_M = (recParams.nout - M) // 2
        pad_N = (recParams.nout - N) // 2
        u1 = np.pad(IH,
                    ((pad_M, pad_M), (pad_N, pad_N)),
                    mode='constant')
    return u1

########################################################################################################################################################################
## Operações com JSON e outros ficheiros                                                                                                                              ##
########################################################################################################################################################################

def save_json(path, data):
    """
    Saves data to a JSON file, creating parent directories if they do not exist.

    Args:
        path (str): Output JSON file path.
        data (dict): JSON-serializable data to save.
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)

def load_json(path):
    """
    Loads and parses data from a JSON file.

    Args:
        path (str): Path to the JSON file.

    Returns:
        dict: Parsed JSON contents.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"File not found: {path}. Run the reference step first."
        )
    with open(path, 'r') as f:
        return json.load(f)

def fiber_output_root(filenameHolo):
    """
    Returns the root output directory path for a given fiber/hologram.

    Args:
        filenameHolo (str): Name of the fiber/hologram.

    Returns:
        str: Root output directory path.
    """
    return make_paths(filenameHolo).root