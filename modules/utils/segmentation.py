from modules.utils.processUtils import fiber_output_root
import numpy as np
import cv2, json, os


########################################################################################################################################################################
## Segmentação                                                                                                                                                        ##
########################################################################################################################################################################

def fit_plane(x, y, z):
    """
    Ajusta plano z = ax + by + c por mínimos quadrados
    """
    X = np.column_stack((x.flatten(), y.flatten(), np.ones_like(x.flatten())))
    Z = z.flatten()

    coeffs, _, _, _ = np.linalg.lstsq(X, Z, rcond=None)
    a, b, c = coeffs

    return a, b, c

# ---------- PADDING AND REVERSE -> TRY TO LEVEL PLANE ----------

def pad_for_segmentation(image, nout=None):
    M, N = image.shape
    #se não existir limite adicionar ao maior lado 300 de espaço, para garantir que sempre tem espaço de qualquer dos lados
    if nout is None:
        nout = N+300 if N > M else M+300

    #selecionar a fibra para retirar uma area de background
    mask_fiber = segment_fiber_grabcut_seeds(image)
    mask_bg = 1 - mask_fiber

    #aplicar a mascara bg a imagem e fazer a media
    medianVal = np.median(image[mask_bg == 1])

    #chamar a função de padding 
    pad_M = (nout - M) // 2
    pad_N = (nout - N) // 2
    u1 = np.pad(image, ((pad_M, pad_M), (pad_N, pad_N)), mode='constant', constant_values=medianVal)

    return u1

def unpad_from_segmentation(padded_image, orig_shape):
    """
    Removes the padding added by pad_for_segmentation, restoring orig_shape (M, N).
    """
    M, N = orig_shape.shape
    nout_M, nout_N = padded_image.shape[:2]

    pad_M_top = (nout_M - M) // 2
    pad_N_left = (nout_N - N) // 2

    return padded_image[pad_M_top : pad_M_top + M,
                        pad_N_left : pad_N_left + N]

# ---------- DRAW ROI FREE HAND ----------

def _draw_freehand_cv2(resized_gray, window_name="Freehand GrabCut (Drag mouse, 'r'=reset, Enter/Space=confirm)"):
    """
    Opens an OpenCV window, lets you draw a freehand loop around the fiber,
    and returns the polygon vertices [(x, y), ...] in resized image coordinates.
    """
    base_bgr = cv2.cvtColor(resized_gray, cv2.COLOR_GRAY2BGR)
    display = base_bgr.copy()
    points = []
    drawing = False

    def on_mouse(event, x, y, flags, param):
        nonlocal drawing, points, display

        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            points = [(x, y)]
            display = base_bgr.copy()

        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            points.append((x, y))
            cv2.line(display, points[-2], points[-1], (0, 255, 0), 2)

        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            if len(points) > 2:
                # Fechar o contorno e colorir de verde a região interior selecionada
                cv2.line(display, points[-1], points[0], (0, 255, 0), 2)
                overlay = display.copy()
                cv2.fillPoly(overlay, [np.array(points, dtype=np.int32)], (0, 255, 0))
                cv2.addWeighted(overlay, 0.25, display, 0.75, 0, display)

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        cv2.imshow(window_name, display)
        key = cv2.waitKey(16) & 0xFF

        if key in (13, 32):  # Enter ou Espaço -> confirmar
            if len(points) > 2:
                break
        elif key == ord('r'):  # 'r' -> reiniciar o desenho
            points = []
            display = base_bgr.copy()
        elif key == 27:  # Esc -> cancelar
            points = []
            break

    cv2.destroyWindow(window_name)
    cv2.waitKey(1)      # Processa o evento de fecho da janela em Linux/GTK/Qt
    return points


# ---------- GET ROI COORDINATES ----------

def _roi_polygon(resized_img):
    pts = _draw_freehand_cv2(resized_img)
    if len(pts) < 3:
        raise ValueError("Selection cancelled or invalid (fewer than 3 points).")
    return np.array(pts, dtype=np.float64)

def _roi_rect(resized_img):
    x, y, w, h = cv2.selectROI("GrabCut ROI", resized_img, showCrosshair=True)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise ValueError("Selection cancelled or invalid.")
    # rect -> polígono de 4 cantos
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)

ROI_SELECTORS = {
    "polygon": _roi_polygon,
    "rect": _roi_rect,
}

def select_roi(img_norm, shape, scale):
    """
        Resizes que normalized image and calls the ROI selector in the chosen shape, returning the chosen coordinates

        Parameters:
            img_norm : input image normalized as 8 bit
            shape : which shape to use to draw in ROI
            scale : scaling factor for display
    
        Returns:
            roi_pts : ROI coordinates in the shape chosen (polygon/freehand, rect)
    """
    h, w = img_norm.shape
    resized = cv2.resize(img_norm, (int(w * scale), int(h * scale)))
    pts_resized = ROI_SELECTORS[shape](resized)
    return (pts_resized / scale).astype(np.int32)

def select_region_mask(image, shape="rect", scale=0.3):
    """
        Região desenhada pelo utilizador como máscara binária (1 = dentro).
    """
    img_norm = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    pts = select_roi(img_norm, shape, scale)
    mask = np.zeros(img_norm.shape, np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask

# ---------- GRABCUT AND PREPARATIONS ----------

def roi_to_grabcut_mask(shape_hw, pts):
    mask = np.full(shape_hw, cv2.GC_BGD, dtype=np.uint8)
    cv2.fillPoly(mask, [pts], cv2.GC_PR_FGD)
    if not (mask == cv2.GC_BGD).any() or not (mask == cv2.GC_PR_FGD).any():
        raise ValueError("The drawn mask must have both an interior and an exterior area.")
    return mask

def run_grabcut(img_norm, mask, iters=5):
    img_rgb = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2RGB)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_rgb, mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    return np.where((mask == cv2.GC_BGD) | (mask == cv2.GC_PR_BGD), 0, 1).astype(np.uint8)

# ---------- SEGMENTATION ----------

def segment_fiber_grabcut(image, shape="rect", scale=0.3):
    """
    GrabCut automatic.
    Returns: mask_fiber (1 = fiber, 0 = bg)
    """
    img_norm = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    pts = select_roi(img_norm, shape, scale)
    mask = roi_to_grabcut_mask(img_norm.shape, pts)

    return run_grabcut(img_norm, mask)

def segment_fiber_grabcut_seeds(image, shape="rect", scale=0.3):
    """
    GrabCut with manual seeds (foreground + background).
    Returns: mask_fiber (1 = fiber, 0 = bg)
    """
    img = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    mask = np.full(img.shape, cv2.GC_PR_BGD, dtype=np.uint8)

    print("Select the fiber region.")
    pts_fg = select_roi(img, shape, scale)
    cv2.fillPoly(mask, [pts_fg], cv2.GC_FGD)

    print("Select the background region.")
    pts_bg = select_roi(img, shape, scale)
    cv2.fillPoly(mask, [pts_bg], cv2.GC_BGD)

    return run_grabcut(img, mask)

