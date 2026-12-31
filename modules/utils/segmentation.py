from modules.utils.processUtils import fiber_output_root
import numpy as np
import cv2, json, os


########################################################################################################################################################################
## Segmentação                                                                                                                                                        ##
########################################################################################################################################################################

def fit_plane(x, y, z):
    """
    Fits a plane z = ax + by + c using least squares.

    Args:
        x (ndarray): X coordinates.
        y (ndarray): Y coordinates.
        z (ndarray): Values at (x, y).

    Returns:
        tuple: Plane coefficients (a, b, c).
    """

    X = np.column_stack((x.flatten(), y.flatten(), np.ones_like(x.flatten())))
    Z = z.flatten()

    coeffs, _, _, _ = np.linalg.lstsq(X, Z, rcond=None)
    a, b, c = coeffs

    return a, b, c

# ---------- PADDING AND REVERSE -> TRY TO LEVEL PLANE ----------

def pad_for_segmentation(image, nout=None):
    """
    Pads the image as evenly as possible using the estimated background
    median value. If an odd number of pixels is needed, the extra pixel is
    added to the bottom or right.

    Args:
        image (ndarray): Input 2D image.
        nout (int, optional): Target square side length. Defaults to max(M, N) + 300.

    Returns:
        ndarray: Padded image.
    """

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
    Removes the padding added by pad_for_segmentation, restoring the original shape.

    Args:
        padded_image (ndarray): Padded image.
        orig_shape (ndarray): Reference array whose shape (M, N) will be restored.

    Returns:
        ndarray: Cropped image matching orig_shape.shape.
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
    Opens an OpenCV window to draw a freehand loop around the fiber.

    Args:
        resized_gray (ndarray): Grayscale image resized for display.
        window_name (str, optional): OpenCV window title.

    Returns:
        list[tuple]: Polygon vertices [(x, y), ...] in resized image coordinates.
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
    """
    Runs the freehand polygon selector and validates the vertex count.

    Args:
        resized_img (ndarray): Image resized for display.

    Returns:
        ndarray: Polygon vertices as float64 array of shape (N, 2).
    """

    pts = _draw_freehand_cv2(resized_img)
    if len(pts) < 3:
        raise ValueError("Selection cancelled or invalid (fewer than 3 points).")
    return np.array(pts, dtype=np.float64)

def _roi_rect(resized_img):
    """
    Opens OpenCV's rectangular ROI selector and converts the box to 4 corner points.

    Args:
        resized_img (ndarray): Image resized for display.

    Returns:
        ndarray: Rectangle corner vertices as float64 array of shape (4, 2).
    """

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
    Resizes the normalized image for display, runs the chosen ROI selector, and scales coordinates back.

    Args:
        img_norm (ndarray): 8-bit normalized input image.
        shape (str): ROI selector type ('polygon' or 'rect').
        scale (float): Display scaling factor.

    Returns:
        ndarray: ROI vertices in original image coordinates (int32).
    """

    h, w = img_norm.shape
    resized = cv2.resize(img_norm, (int(w * scale), int(h * scale)))
    pts_resized = ROI_SELECTORS[shape](resized)
    return (pts_resized / scale).astype(np.int32)

def select_region_mask(image, shape="rect", scale=0.3):
    """
    Returns a binary mask (1 = inside, 0 = outside) from a user-drawn ROI.

    Args:
        image (ndarray): Input 2D image.
        shape (str, optional): ROI selector type ('polygon' or 'rect'). Defaults to 'rect'.
        scale (float, optional): Display scaling factor. Defaults to 0.3.

    Returns:
        ndarray: Binary mask matching image shape.
    """

    img_norm = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    pts = select_roi(img_norm, shape, scale)
    mask = np.zeros(img_norm.shape, np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask

# ---------- GRABCUT AND PREPARATIONS ----------

def roi_to_grabcut_mask(shape_hw, pts):
    """
    Converts ROI polygon vertices into a GrabCut initialization mask.

    Args:
        shape_hw (tuple): Target mask shape (height, width).
        pts (ndarray): Polygon vertices outlining probable foreground.

    Returns:
        ndarray: GrabCut mask labeled with GC_BGD and GC_PR_FGD.
    """
    mask = np.full(shape_hw, cv2.GC_BGD, dtype=np.uint8)
    cv2.fillPoly(mask, [pts], cv2.GC_PR_FGD)
    if not (mask == cv2.GC_BGD).any() or not (mask == cv2.GC_PR_FGD).any():
        raise ValueError("The drawn mask must have both an interior and an exterior area.")
    return mask

def run_grabcut(img_norm, mask, iters=5):
    """
    Runs OpenCV GrabCut on a grayscale image using the provided mask.

    Args:
        img_norm (ndarray): 8-bit normalized grayscale image.
        mask (ndarray): Initialized GrabCut mask.
        iters (int, optional): Number of GrabCut iterations. Defaults to 5.

    Returns:
        ndarray: Binary fiber mask (1 = fiber, 0 = background).
    """
    img_rgb = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2RGB)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_rgb, mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    return np.where((mask == cv2.GC_BGD) | (mask == cv2.GC_PR_BGD), 0, 1).astype(np.uint8)

# ---------- SEGMENTATION ----------

def segment_fiber_grabcut(image, shape="rect", scale=0.3):
    """
    Runs GrabCut initialized from a single user-drawn ROI.

    Args:
        image (ndarray): Input 2D image.
        shape (str, optional): ROI selector type ('polygon' or 'rect'). Defaults to 'rect'.
        scale (float, optional): Display scaling factor. Defaults to 0.3.

    Returns:
        ndarray: Binary fiber mask (1 = fiber, 0 = background).
    """
    img_norm = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    pts = select_roi(img_norm, shape, scale)
    mask = roi_to_grabcut_mask(img_norm.shape, pts)

    return run_grabcut(img_norm, mask)

def segment_fiber_grabcut_seeds(image, shape="rect", scale=0.3):
    """
    Runs GrabCut initialized from manual foreground and background seed regions.

    Args:
        image (ndarray): Input 2D image.
        shape (str, optional): ROI selector type ('polygon' or 'rect'). Defaults to 'rect'.
        scale (float, optional): Display scaling factor. Defaults to 0.3.

    Returns:
        ndarray: Binary fiber mask (1 = fiber, 0 = background).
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

