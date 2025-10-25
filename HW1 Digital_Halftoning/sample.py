import sys
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import math
import concurrent.futures
import random
import time # For timing comparison (optional)
import os
from collections import defaultdict
# --- Optional GPU Acceleration ---
try:
    import cupy as cp
    import cupyx.scipy.signal as cusignal
    gpu_available = True
    print("CuPy found. GPU acceleration is available.")
except ImportError:
    gpu_available = False
    print("CuPy not found. GPU acceleration is unavailable. Falling back to CPU.")
    # Define dummy types if cupy is not available to avoid NameErrors later
    class cp:
        ndarray = type(None) # Dummy type
        @staticmethod
        def asnumpy(arr): return arr # Dummy function
        @staticmethod
        def asarray(arr): return np.asarray(arr) # Use numpy if no cupy

def generate_bayer_matrix(n):
    """
    Recursively generates an N-order Bayer matrix.
    """
    if n == 1:
        return np.array([[0, 2], [3, 1]])
    else:
        smaller_matrix = generate_bayer_matrix(n - 1)
        size = 2 ** n
        new_matrix = np.zeros((size, size), dtype=int)
        for i in range(2 ** (n - 1)):
            for j in range(2 ** (n - 1)):
                base_value = 4 * smaller_matrix[i, j]
                new_matrix[i, j] = base_value
                new_matrix[i, j + 2 ** (n - 1)] = base_value + 2
                new_matrix[i + 2 ** (n - 1), j] = base_value + 3
                new_matrix[i + 2 ** (n - 1), j + 2 ** (n - 1)] = base_value + 1
        
        return new_matrix

def generate_thresholds_matrix(bayer_matrix):
    N = bayer_matrix.shape[0]
    thresholds_matrix = np.zeros_like(bayer_matrix, float)

    for i in range(N):
        for j in range(N):
            thresholds_matrix[i, j] = (bayer_matrix[i, j] + 0.5) * (255.0 / (N * N))
    
    np.savetxt('bayer_matrix.txt', thresholds_matrix, fmt='%0.2f')

    return thresholds_matrix

def Ordered_Dithering(img, thresholds_matrix):
    Ordered_Dithering_img = np.zeros_like(img, dtype=np.uint8)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            if img[i, j] > thresholds_matrix[i % thresholds_matrix.shape[0], j % thresholds_matrix.shape[1]]:
                Ordered_Dithering_img[i, j] = 255
            else:
                Ordered_Dithering_img[i, j] = 0

    return Ordered_Dithering_img

def Error_Diffusion(img):
    Error_Diffusion_img = np.zeros_like(img, dtype=np.uint8)
    # Create a float copy to accumulate errors
    img_float = img.astype(float)
    
    h, w = img_float.shape
    
    for i in range(h):
        for j in range(w):
            
            old_pixel = img_float[i, j]
            
            if old_pixel > 127:
                new_pixel = 255
            else:
                new_pixel = 0
            
            Error_Diffusion_img[i, j] = new_pixel
            
            error = old_pixel - new_pixel
            
            # Diffuse the error
            if j < w - 1:
                img_float[i, j + 1] = img_float[i, j + 1] + error * 7 / 16
            if i < h - 1 and j < w - 1:
                img_float[i + 1, j + 1] = img_float[i + 1, j + 1] + error * 1 / 16
            if i < h - 1:
                img_float[i + 1, j] = img_float[i + 1, j] + error * 5 / 16
            if i < h - 1 and j > 0:
                img_float[i + 1, j - 1] = img_float[i + 1, j - 1] + error * 3 / 16
    
    return Error_Diffusion_img

# --- Static function for CPU parallel processing ---
def _calculate_error_static_cpu(args):
    """
    (Static function for CPU parallel execution)
    Receives a tuple, unpacks it, and performs the full error calculation using OpenCV/NumPy.
    """
    halftone_b, original_prime, hvs_filter = args

    # 1. Calculate B' = B * W (CPU)
    halftone_b_float = halftone_b.astype(np.float32)
    halftone_prime = cv.filter2D(halftone_b_float, -1, hvs_filter) # Use OpenCV on CPU

    # 2. Calculate E' = X' - B' (CPU)
    error_prime = original_prime - halftone_prime

    # 3. Calculate e_total = Sum( (E')^2 ) (CPU)
    e_total = np.sum(error_prime ** 2)

    return float(e_total) # Return standard float

# --- Static function for GPU processing ---
def _calculate_error_static_gpu(args):
    """
    (Static function for GPU execution)
    Receives a tuple, unpacks it, transfers halftone_b to GPU,
    and performs the full error calculation using CuPy.
    """
    halftone_b_cpu, original_prime_gpu, hvs_filter_gpu = args

    # 0. Transfer candidate halftone to GPU
    halftone_b_gpu = cp.asarray(halftone_b_cpu, dtype=cp.float32)

    # 1. Calculate B' = B * W (GPU)
    # Use CuPy's convolve2d. 'same' mode ensures output size matches input.
    # 'boundary=symm' mimics OpenCV's default border handling reasonably well.
    halftone_prime_gpu = cusignal.convolve2d(halftone_b_gpu, hvs_filter_gpu, mode='same', boundary='symm')

    # 2. Calculate E' = X' - B' (GPU)
    error_prime_gpu = original_prime_gpu - halftone_prime_gpu

    # 3. Calculate e_total = Sum( (E')^2 ) (GPU)
    e_total_gpu = cp.sum(error_prime_gpu ** 2)

    # 4. Transfer result back to CPU as a standard float
    return float(e_total_gpu.item())


class DBSHalftoner:
    """
    Encapsulates the Direct Binary Search (DBS) iterative algorithm in a class.

    *** This version calculates the full error for each candidate change. ***
    *** It supports optional GPU acceleration via CuPy or falls back to CPU parallelism. ***
    """

    def __init__(self, original_gray_img, hvs_ksize=9, hvs_sigma=1.5, use_gpu=False): # Added use_gpu flag
        """
        Initializes the DBS processor.

        Args:
            original_gray_img (np.ndarray): The continuous-tone grayscale image (X).
            hvs_ksize (int): Kernel size for the HVS Gaussian filter.
            hvs_sigma (float): Sigma value for the HVS Gaussian filter.
            use_gpu (bool): If True, attempt to use GPU acceleration via CuPy.
        """
        self.use_gpu = use_gpu and gpu_available
        if use_gpu and not gpu_available:
            print("Warning: use_gpu=True but CuPy is not available. Using CPU instead.")

        # --- Use float32 ---
        self.xp = cp if self.use_gpu else np # xp is cupy or numpy
        self.original_gray_host = original_gray_img.astype(np.float32) # Keep CPU copy
        self.h, self.w = self.original_gray_host.shape
        self.k_size = hvs_ksize
        self.k_center = hvs_ksize // 2

        # --- 1. Create HVS filter (W) ---
        print("Creating HVS filter (W)...")
        hvs_filter_1d = cv.getGaussianKernel(ksize=hvs_ksize, sigma=hvs_sigma)
        self.hvs_filter_host = (hvs_filter_1d @ hvs_filter_1d.T).astype(np.float32) # CPU version

        # Transfer filter to GPU if needed
        self.hvs_filter = self.xp.asarray(self.hvs_filter_host) if self.use_gpu else self.hvs_filter_host

        # --- 2. Pre-calculate the filtered original image (X') ---
        print("Pre-calculating filtered original image (X')...")
        original_gray_device = self.xp.asarray(self.original_gray_host) # Send original to device

        if self.use_gpu:
            # Use CuPy convolution
            self.original_prime = cusignal.convolve2d(original_gray_device, self.hvs_filter, mode='same', boundary='symm')
        else:
            # Use OpenCV convolution on CPU
            self.original_prime = cv.filter2D(self.original_gray_host, -1, self.hvs_filter_host)
        # self.original_prime is now on the chosen device (GPU or CPU)

        # --- 3. Initialize state variables ---
        self.current_halftone = None # Will be on the chosen device
        self.current_error = float('inf')

    def _calculate_perceived_error_cpu(self, halftone_b_cpu):
        """
        (Internal CPU helper) Calculates the total perceived error (e_total) on CPU.
        """
        halftone_b_float = halftone_b_cpu.astype(np.float32)
        halftone_prime = cv.filter2D(halftone_b_float, -1, self.hvs_filter_host)
        error_prime = self.original_prime - halftone_prime # original_prime is CPU here
        e_total = np.sum(error_prime ** 2)
        return float(e_total)

    def _calculate_perceived_error_gpu(self, halftone_b_gpu):
        """
        (Internal GPU helper) Calculates the total perceived error (e_total) on GPU.
        Assumes halftone_b_gpu, self.original_prime, self.hvs_filter are already on GPU.
        """
        halftone_prime_gpu = cusignal.convolve2d(halftone_b_gpu.astype(cp.float32), self.hvs_filter, mode='same', boundary='symm')
        error_prime_gpu = self.original_prime - halftone_prime_gpu # original_prime is GPU here
        e_total_gpu = cp.sum(error_prime_gpu ** 2)
        return float(e_total_gpu.item())

    # plot_convergence_curve remains mostly the same
    def plot_convergence_curve(self, history_raw, filename="DBS_Convergence_Curve_Parallel.png"):
        """ Plots the HPSNR convergence curve. """
        # ... (implementation is the same as previous version) ...
        print("Plotting convergence curve...")
        total_pixels = self.h * self.w
        epsilon = 1e-10 # A very small number to prevent log10(0)
        hpsnr_history = [10 * np.log10((255**2 * total_pixels) / (e + epsilon)) for e in history_raw[1:]]
        plt.figure(figsize=(10, 6))
        plt.plot(hpsnr_history)
        plt.title(f"DBS Convergence Curve ({self.w}x{self.h} image) - {'GPU' if self.use_gpu else 'CPU Parallel'} Full Calc")
        plt.xlabel("Processed Row Number")
        plt.ylabel("HPSNR (dB)")
        plt.grid(True)
        plt.savefig(filename)
        print(f"Saved '{filename}'")


    def run(self, initial_halftone_cpu, max_epochs=2):
        """
        Runs the main DBS iterative algorithm.
        Uses parallel processing (CPU) or GPU to evaluate toggle/swap candidates.
        """
        start_time_run = time.time()

        # --- STEP 1: Set initial state ---
        # Keep halftone on the target device (GPU or CPU)
        self.current_halftone = self.xp.asarray(initial_halftone_cpu, dtype=self.xp.uint8)

        # --- STEP 2: Calculate the starting error ---
        if self.use_gpu:
            self.current_error = self._calculate_perceived_error_gpu(self.current_halftone)
        else:
            self.current_error = self._calculate_perceived_error_cpu(cp.asnumpy(self.current_halftone)) # Need numpy array for CPU func
        error_history_raw = [self.current_error]
        print(f"Initial Error: {self.current_error}")

        # Choose the static function based on GPU usage
        error_func_static = _calculate_error_static_gpu if self.use_gpu else _calculate_error_static_cpu

        # --- 3. Main Loop ---
        executor = None # Initialize executor to None
        try:
            # --- 4. The Main Iterative Loop (Epochs) ---
            for epoch in range(max_epochs):
                epoch_start_time = time.time()
                print(f"\n--- Starting Epoch {epoch + 1}/{max_epochs} ---")
                total_changes = 0

                # --- 5. Raster Scan ---
                # We iterate on CPU, but update the GPU/CPU array
                current_halftone_cpu = cp.asnumpy(self.current_halftone) # Get a CPU copy for candidate generation

                # Create executor only if using CPU parallelism
                if not self.use_gpu:
                    if executor is None: # Create executor on first CPU epoch
                        executor = concurrent.futures.ProcessPoolExecutor()
                else:
                    # If using GPU, we don't need the ProcessPoolExecutor
                    # We will call the GPU function sequentially, but it's fast
                    pass

                for i in range(self.h):
                    for j in range(self.w):
                        # --- 6. Generate Candidates (on CPU) ---
                        candidate_halftones_cpu = []
                        candidate_halftones_cpu.append(current_halftone_cpu) # Baseline

                        current_pixel_val = current_halftone_cpu[i, j]

                        # Toggle candidate
                        toggled_halftone_cpu = current_halftone_cpu.copy()
                        toggled_halftone_cpu[i, j] = 255 - current_pixel_val
                        candidate_halftones_cpu.append(toggled_halftone_cpu)

                        # Swap candidates
                        for ni in range(max(0, i-1), min(self.h, i+2)):
                            for nj in range(max(0, j-1), min(self.w, j+2)):
                                if (ni == i and nj == j): continue
                                neighbor_pixel_val = current_halftone_cpu[ni, nj]
                                if neighbor_pixel_val == current_pixel_val: continue

                                swapped_halftone_cpu = current_halftone_cpu.copy()
                                swapped_halftone_cpu[i, j] = neighbor_pixel_val
                                swapped_halftone_cpu[ni, nj] = current_pixel_val
                                candidate_halftones_cpu.append(swapped_halftone_cpu)

                        # --- 7. Evaluate Candidates ---
                        tasks = [(h, self.original_prime, self.hvs_filter) for h in candidate_halftones_cpu]

                        if self.use_gpu:
                            # Execute sequentially on GPU (still fast)
                            results = [error_func_static(task) for task in tasks]
                        else:
                            # Execute in parallel on CPU using ProcessPoolExecutor
                            results = list(executor.map(error_func_static, tasks))

                        # --- 8. Find Best and Decide ---
                        best_error = min(results)
                        best_index = results.index(best_error)

                        # --- 9. Update State ---
                        # Only update if the best error is strictly less than current
                        if best_index != 0 and best_error < self.current_error:
                            # Update the CPU copy first
                            current_halftone_cpu = candidate_halftones_cpu[best_index]
                            # Update the device array (GPU or CPU)
                            self.current_halftone = self.xp.asarray(current_halftone_cpu)
                            self.current_error = best_error
                            total_changes += 1
                        elif best_index == 0:
                            # If 'do nothing' was best, ensure current_error is updated
                            self.current_error = results[0]

                    # Log error after each row
                    error_history_raw.append(self.current_error)
                    if (i+1) % 100 == 0 or i == self.h - 1:
                        print(f"  Processed row {i+1}/{self.h}...")

                epoch_end_time = time.time()
                print(f"  Processed epoch {epoch + 1}/{max_epochs} in {epoch_end_time - epoch_start_time:.2f}s, Total changes: {total_changes}")
                if total_changes == 0 and epoch > 0:
                    print("  No changes made in this epoch. Halftone has converged.")
                    break

        finally:
            # Ensure executor is shut down if it was created
            if executor:
                executor.shutdown()

        end_time_run = time.time()
        print(f"DBS run finished in {end_time_run - start_time_run:.2f}s")

        # Return the result as a CPU numpy array (uint8)
        return cp.asnumpy(self.current_halftone).astype(np.uint8), error_history_raw

def _process_dot_diffusion_pixel(args):
    """
    Processes a single pixel for Dot Diffusion in a parallel worker.
    Calculates the output value and the error contributions to neighbors.
    """
    i, j, current_value, class_matrix_tile, diffusion_kernel, k, h, w = args
    N = class_matrix_tile.shape[0]

    # Quantize (Thresholding at 128)
    if current_value > 127:
        output_pixel = 255
    else:
        output_pixel = 0

    # Calculate quantization error
    quant_error = current_value - output_pixel

    # Calculate error contributions to neighbors
    neighbor_updates = []
    for di, dj, weight in diffusion_kernel:
        ni, nj = i + di, j + dj # Neighbor coordinates

        # Check bounds
        if 0 <= ni < h and 0 <= nj < w:
            # Check if neighbor's class is later (Knuth's rule)
            neighbor_class = class_matrix_tile[ni % N, nj % N]
            if neighbor_class > k:
                error_contribution = quant_error * weight
                neighbor_updates.append(((ni, nj), error_contribution)) # Store as ((coords), value)

    return (i, j, output_pixel, neighbor_updates)

def Dot_Diffusion_Parallel(img):
    """
    Implements Dot Diffusion halftoning using Knuth's 8x8 class matrix (CM),
    the diffusion matrix (DM) from the slide, and parallel processing per class.
    img must be grayscale.
    """
    start_time_dd = time.time()
    Dot_Diffusion_img = np.zeros_like(img, dtype=np.uint8)
    # Create a float copy to accumulate errors
    img_float = img.astype(float)
    h, w = img_float.shape

    # --- Knuth's 8x8 Class Matrix (CM) ---
    N = 8
    class_matrix_tile = np.array([ # The 8x8 tile
        [34, 48, 40, 32, 29, 15, 23, 31], 
        [42, 58, 56, 53, 21,  5,  7, 10],
        [50, 62, 61, 45, 13,  1,  2, 18], 
        [38, 46, 54, 37, 25, 17,  9, 26],
        [28, 14, 22, 30, 35, 49, 41, 33], 
        [20,  4,  6, 11, 43, 59, 57, 52],
        [12,  0,  3, 19, 51, 63, 60, 44], 
        [24, 16,  8, 27, 39, 47, 55, 36]
    ])

    # --- Diffusion Matrix (DM) ---
    diffusion_kernel = [
        (-1,  1, 1/12), 
        ( 0,  1, 2/12), 
        ( 1,  1, 1/12), 
        ( 1,  0, 2/12),
        ( 1, -1, 1/12), 
        ( 0, -1, 2/12), 
        (-1, -1, 1/12), 
        (-1,  0, 2/12)
    ]

    # --- 1. Pre-calculate pixel coordinates for each class ---
    print("Dot Diffusion: Pre-calculating pixel classes...")
    pixels_by_class = [[] for _ in range(N*N)]
    full_class_matrix = np.zeros((h, w), dtype=int) # Optional: Store full matrix if needed elsewhere
    for r in range(h):
        for c in range(w):
            pixel_class = class_matrix_tile[r % N, c % N]
            pixels_by_class[pixel_class].append((r, c))
            full_class_matrix[r, c] = pixel_class

    # --- 2. Create Process Pool Executor ---
    # Limit worker count for stability, especially with memory usage
    max_workers = min(os.cpu_count() or 1, 8)
    print(f"Dot Diffusion: Initializing Process Pool with {max_workers} workers...")
    try: # Use try...finally to ensure shutdown
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:

            # --- 3. Loop through classes k sequentially ---
            print("Dot Diffusion: Processing classes...")
            for k in range(N*N): # 0 to 63
                if not pixels_by_class[k]: # Skip if no pixels in this class
                    continue

                # --- 3a. Prepare tasks for the current class k ---
                tasks = []
                coords_k = pixels_by_class[k]
                for i, j in coords_k:
                    # Pass necessary read-only data to the worker
                    tasks.append((i, j, img_float[i, j], # Pass current value
                                class_matrix_tile, diffusion_kernel, k, h, w))

                # --- 3b. Execute tasks in parallel for class k ---
                all_neighbor_updates_aggregated = defaultdict(float) # Aggregate updates here
                results = list(executor.map(_process_dot_diffusion_pixel, tasks))

                # --- 3c. Process results sequentially (Update output & aggregate neighbor updates) ---
                for i, j, output_pixel, neighbor_updates in results:
                    Dot_Diffusion_img[i, j] = output_pixel
                    # Aggregate updates for efficiency
                    for (ni, nj), error_contribution in neighbor_updates:
                        all_neighbor_updates_aggregated[(ni, nj)] += error_contribution

                # --- 3d. Apply aggregated neighbor updates sequentially ---
                for (ni, nj), total_update in all_neighbor_updates_aggregated.items():
                    img_float[ni, nj] += total_update # Apply aggregated updates to the main float image

                if (k + 1) % 8 == 0: # Print progress periodically
                    print(f"  Processed up to class {k}/{N*N - 1}")

    finally:
        # Executor is automatically shut down by 'with' statement
        pass

    end_time_dd = time.time()
    print(f"Dot Diffusion finished in {end_time_dd - start_time_dd:.2f}s")
    return Dot_Diffusion_img


# --- calculate_hpsnr remains the same ---
def calculate_hpsnr(original_image, halftone_image):
    """
    Calculates the Human-Perceived Peak Signal-to-Noise Ratio (HPSNR)
    """
    filter_size = 9
    sigma = 1.5
    hvs_filter_1d = cv.getGaussianKernel(ksize=filter_size, sigma=sigma)
    hvs_filter = hvs_filter_1d @ hvs_filter_1d.T
    original = original_image.astype(np.float64)
    halftone = halftone_image.astype(np.float64)
    error_image = original - halftone
    filtered_error = cv.filter2D(error_image, -1, hvs_filter)
    filtered_mse = np.mean(filtered_error ** 2)
    if filtered_mse == 0:
        return float('inf')
    max_pixel = 255.0
    hpsnr = 10 * math.log10((max_pixel ** 2) / filtered_mse)
    return hpsnr


# --- Main execution block modified for folder structure and filenames ---
if __name__ == '__main__':

    if len(sys.argv) < 2:
        print("Usage: python sample.py <path_to_image> [--gpu]")
        sys.exit()

    image_path = sys.argv[1]

    # --- Get base filename without extension ---
    base_filename = os.path.splitext(os.path.basename(image_path))[0]

    # --- Define output directories ---
    output_dir_gray = "output_gray"
    output_dir_ordered = "output_ordered"
    output_dir_error_diffusion = "output_error_diffusion"
    output_dir_dot_diffusion = "output_dot_diffusion"
    output_dir_dbs = "output_dbs"

    # --- Create output directories ---
    os.makedirs(output_dir_gray, exist_ok=True)
    os.makedirs(output_dir_ordered, exist_ok=True)
    os.makedirs(output_dir_error_diffusion, exist_ok=True)
    os.makedirs(output_dir_dot_diffusion, exist_ok=True)
    os.makedirs(output_dir_dbs, exist_ok=True)

    img = cv.imread(image_path)

    if img is None:
        print(f"Error: Could not read image at {image_path}")
        sys.exit()

    gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    gray_filename = f"{base_filename}_Grayscale.png"
    cv.imwrite(os.path.join(output_dir_gray, gray_filename), gray_img)
    print(f"Saved grayscale image to '{output_dir_gray}'")

    # --- 1. Ordered Dithering ---
    print("--- 1. Ordered Dithering ---")
    n = 2
    bayer_matrix = generate_bayer_matrix(n)
    thresholds_matrix_float = generate_thresholds_matrix(bayer_matrix)
    Ordered_Dithering_img = Ordered_Dithering(gray_img.copy(), thresholds_matrix_float)
    thresholds_matrix_uint8 = thresholds_matrix_float.astype(np.uint8)

    # --- Save Ordered Dithering results ---
    ordered_dither_filename = f"{base_filename}_Ordered_Dithering.png"
    thresholds_matrix_filename = f"{base_filename}_Thresholds_Matrix.png"
    bayer_matrix_txt_filename = f"{base_filename}_bayer_matrix.txt"

    cv.imwrite(os.path.join(output_dir_ordered, ordered_dither_filename), Ordered_Dithering_img)
    cv.imwrite(os.path.join(output_dir_ordered, thresholds_matrix_filename), thresholds_matrix_uint8)
    np.savetxt(os.path.join(output_dir_ordered, bayer_matrix_txt_filename), thresholds_matrix_float, fmt='%0.2f')
    print(f"Saved Ordered Dithering results to '{output_dir_ordered}'")


    # --- 2. Error Diffusion ---
    print("--- 2. Error Diffusion ---")
    Error_Diffusion_img = Error_Diffusion(gray_img.copy())

    # --- Save Error Diffusion result ---
    error_diffusion_filename = f"{base_filename}_Error_Diffusion.png"
    cv.imwrite(os.path.join(output_dir_error_diffusion, error_diffusion_filename), Error_Diffusion_img)
    print(f"Saved Error Diffusion result to '{output_dir_error_diffusion}'")

    # --- 3. Dot Diffusion ---
    print("--- 3. Dot Diffusion ---")
    Dot_Diffusion_img = Dot_Diffusion_Parallel(gray_img.copy())

    # --- Save Dot Diffusion result ---
    dot_diffusion_filename = f"{base_filename}_Dot_Diffusion.png"
    cv.imwrite(os.path.join(output_dir_dot_diffusion, dot_diffusion_filename), Dot_Diffusion_img)
    print(f"Saved Dot Diffusion result to '{output_dir_dot_diffusion}'")

    # # --- 4. DBS ---
    print(f"--- 4. DBS (Direct Binary Search - {'GPU' if gpu_available else 'CPU Parallel'} Full Calculation) ---")

    dbs_processor = DBSHalftoner(gray_img, use_gpu=gpu_available)
    initial_halftone = Error_Diffusion_img.copy()
    optimized_halftone, history_raw = dbs_processor.run(initial_halftone, max_epochs=2)

    # --- Save DBS results ---
    dbs_mode_str = "GPU" if dbs_processor.use_gpu else "CPU"
    dbs_filename = f"{base_filename}_DBS_{dbs_mode_str}.png"
    curve_filename = f"{base_filename}_DBS_Convergence_Curve_{dbs_mode_str}.png"

    dbs_processor.plot_convergence_curve(history_raw, os.path.join(output_dir_dbs, curve_filename))
    cv.imwrite(os.path.join(output_dir_dbs, dbs_filename), optimized_halftone)
    print(f"Saved DBS results to '{output_dir_dbs}'")


    # --- HPSNR Calculation ---
    print("\n--- HPSNR Quality Scores ---")
    print(f"HPSNR (Ordered Dithering): {calculate_hpsnr(gray_img, Ordered_Dithering_img)}")
    print(f"HPSNR (Error Diffusion): {calculate_hpsnr(gray_img, Error_Diffusion_img)}")
    print(f"HPSNR (Dot Diffusion): {calculate_hpsnr(gray_img, Dot_Diffusion_img)}")
    print(f"HPSNR (DBS - {dbs_mode_str} Full Calc): {calculate_hpsnr(gray_img, optimized_halftone)}")

    # --- Write HPSNR scores to a text file ---
    hpsnr_scores_filename = f"{base_filename}_HPSNR_Scores.txt"
    with open(os.path.join(output_dir_dbs, hpsnr_scores_filename), 'w') as f:
        f.write("--- HPSNR Quality Scores ---\n")
        f.write(f"HPSNR (Ordered Dithering): {calculate_hpsnr(gray_img, Ordered_Dithering_img)}\n")
        f.write(f"HPSNR (Error Diffusion): {calculate_hpsnr(gray_img, Error_Diffusion_img)}\n")
        f.write(f"HPSNR (Dot Diffusion): {calculate_hpsnr(gray_img, Dot_Diffusion_img)}\n")
        f.write(f"HPSNR (DBS - {dbs_mode_str} Full Calc): {calculate_hpsnr(gray_img, optimized_halftone)}\n")
        
    # --- Show Pictures ---
    print("\nDisplaying images. Press any key to close...")
    cv.imshow('Original Image', img)
    cv.imshow('Grayscale Image', gray_img)
    cv.imshow('Thresholds Matrix', thresholds_matrix_uint8)
    cv.imshow('Ordered Dithering', Ordered_Dithering_img)
    cv.imshow('Error Diffusion', Error_Diffusion_img)
    cv.imshow('Dot Diffusion', Dot_Diffusion_img)
    cv.imshow(f'DBS ({dbs_mode_str})', optimized_halftone)

    cv.waitKey(0)
    cv.destroyAllWindows()

    print("\nAll output images saved.")