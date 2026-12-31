import numpy as np
import cv2
import os
from modules.utils.processUtils import save_json, load_json, fiber_output_root
from modules.utils.layout import ROI_DIR, make_paths

########################################################################################################################################################################
## ROI related function: choose standart and apply to a hologram                                                                                                      ##
########################################################################################################################################################################

def select_roi_opencv(image, scale=0.3, initial_coords=None):
    """
    Opens an OpenCV window to draw a new ROI or drag a locked-size ROI to a new position.

    Args:
        image (ndarray): Input 2D grayscale image.
        scale (float, optional): Display scaling factor. Defaults to 0.3.
        initial_coords (tuple, optional): Fixed ROI bounds (rmin, rmax, cmin, cmax) to drag instead of drawing.

    Returns:
        tuple: (rmin, rmax, cmin, cmax) in original image coordinates, or (None, None, None, None) if cancelled.
    """
    img = image.copy()

    # Normalizar para display
    img_norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    img_norm = img_norm.astype(np.uint8)
    
    # Passar para formato a cores (BGR) para podermos desenhar o retângulo vermelho
    img_color = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2BGR)

    # Resize apenas para visualização
    h, w = img_norm.shape
    resized = cv2.resize(img_color, (int(w*scale), int(h*scale)))

    if initial_coords is None:
        # Desenhar, não se pode mexer 
        roi = cv2.selectROI("Desenha o ROI (Enter guarda, C cancela)", resized, showCrosshair=True)
        cv2.destroyAllWindows()

        rx, ry, rw, rh = roi
        if rw == 0 or rh == 0:
            return None, None, None, None

        # Converter coordenadas para a imagem original
        x = int(rx / scale)
        y = int(ry / scale)
        rw_orig = int(rw / scale)
        rh_orig = int(rh / scale)

        rmin, rmax = y, y + rh_orig
        cmin, cmax = x, x + rw_orig

        return rmin, rmax, cmin, cmax          

    else:
        # Tamanho trancado apenas se pode mover
        rmin_i, rmax_i, cmin_i, cmax_i = initial_coords
        
        # Converter coordenadas originais para a escala do ecrã
        x = int(cmin_i * scale)
        y = int(rmin_i * scale)
        w_box = int((cmax_i - cmin_i) * scale)
        h_box = int((rmax_i - rmin_i) * scale)

        dragging = False
        offset_x = 0
        offset_y = 0
        
        # Função para detetar o arrastar do rato
        # (x, y) -> canto esquerdo do retangulo, (mx, my) -> sitio do rato onde estamos a agarrar
        def mouse_callback(event, mx, my, flags, param):
            nonlocal x, y, dragging, offset_x, offset_y
            
            if event == cv2.EVENT_LBUTTONDOWN:
                # Se clicou dentro do retângulo vermelho, guarda a distancia entre esse ponto e o canto esquerdo
                if x <= mx <= x + w_box and y <= my <= y + h_box:
                    dragging = True
                    offset_x = mx - x
                    offset_y = my - y
            
            elif event == cv2.EVENT_MOUSEMOVE:
                # Aplica o offset para saber onde desenhar o canto esquerdo através da distância do canto ao ponto onde estamos a agarrar
                if dragging:
                    x = mx - offset_x
                    y = my - offset_y
                    
            elif event == cv2.EVENT_LBUTTONUP:
                dragging = False

        window_name = "ROI Trancado: Arrasta com o rato (Prime ENTER guarda, ESC cancela)"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)
        
        # Loop para manter a janela aberta a atualizar o arrasto
        while True:
            display = resized.copy()
            cv2.rectangle(display, (x, y), (x + w_box, y + h_box), (0, 0, 255), 2)
            cv2.imshow(window_name, display)
            
            key = cv2.waitKey(20) & 0xFF
            if key == 13 or key == 32:  # 13=Enter, 32=Espaço -> Confirma
                break
            elif key == 27 or key == ord('c'):  # 27=Esc, 'c' -> Cancela
                cv2.destroyAllWindows()
                return None, None, None, None
                
        cv2.destroyAllWindows()

        # Converter de volta para a imagem original 
        orig_h = rmax_i - rmin_i
        orig_w = cmax_i - cmin_i
        
        new_cmin = int(x / scale)
        new_rmin = int(y / scale)
        
        return new_rmin, new_rmin + orig_h, new_cmin, new_cmin + orig_w

# Carrega a intensidade da amostra selecionada e permite escolher o ROI padrão.
def chooseStandartROI(fiber_name):
    """
    Loads a sample's intensity image, lets the user draw a standard ROI, and saves it to JSON.

    Args:
        fiber_name (str): Name of the fiber/sample used to locate its intensity file.
    """
    # Carregar a intensidade para selecionar o ROI
    paths = make_paths(fiber_name)
    filepath = os.path.join(ROI_DIR, "intensity", paths.intensity_filename)
    intensity = np.load(filepath)

    rmin, rmax, cmin, cmax = select_roi_opencv(intensity, scale=0.3)    
    if rmin is None:
        print("ROI selection cancelled.")
        return
  
    #salvar os limites do recorte para aplicar o mesmo na compressão
    info = {
        "rmin": float(rmin),
        "rmax": float(rmax),
        "cmin": float(cmin),
        "cmax": float(cmax)
    }
        
    filepath = os.path.join(ROI_DIR, "ROI_measure.json")
    save_json(filepath, info)

def applyStandartROI(intensity=None, intensity_path=None):
    """
    Applies the saved standard ROI to an intensity image, allowing the user to reposition it.

    Args:
        intensity (ndarray, optional): Intensity image array. Provide this or intensity_path.
        intensity_path (str, optional): Path to a .npy intensity file. Takes precedence if provided.

    Returns:
        tuple or None: (rmin, rmax, cmin, cmax) in original image coordinates, or None if cancelled.
    """
    if intensity_path is not None:
        intensity = np.load(intensity_path)

    if intensity is None and intensity_path is None:
        raise ValueError("Provide an intensity image or an intensity_path.")

    try:
        initial_coords = load_roi()                    
    except FileNotFoundError:
        initial_coords = None

    rmin, rmax, cmin, cmax = select_roi_opencv(intensity, 0.3, initial_coords=initial_coords)
    if rmin is None:
        print("ROI selection cancelled.")
        return None

    return rmin, rmax, cmin, cmax

def load_roi(path=None):
    """
    Loads ROI bounds from a JSON file.

    Args:
        path (str, optional): Path to the ROI JSON file. Defaults to ROI_DIR/ROI_measure.json.

    Returns:
        tuple: (rmin, rmax, cmin, cmax) as integers.
    """
    if path is None:
        path = os.path.join(ROI_DIR, "ROI_measure.json")
    info = load_json(path)
    return tuple(int(info[k]) for k in ("rmin", "rmax", "cmin", "cmax"))