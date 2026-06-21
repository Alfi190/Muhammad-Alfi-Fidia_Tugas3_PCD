import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
# =========================================================
# LOAD GAMBAR
# =========================================================
img_ref = cv2.imread("gambar_normal.jpeg")
img_dist = cv2.imread("gambar_miring.jpeg")

img_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2RGB)
img_dist = cv2.cvtColor(img_dist, cv2.COLOR_BGR2RGB)

h, w = img_ref.shape[:2]
# =========================================================
# FUNGSI EVALUASI
# =========================================================
def mse(img1, img2):
    return np.mean((img1.astype("float") - img2.astype("float")) ** 2)
def psnr(img1, img2):
    m = mse(img1, img2)
    if m == 0:
        return 100
    return 20 * np.log10(255.0 / np.sqrt(m))
# =========================================================
# FUNGSI TRANSFORMASI 
# =========================================================
def apply_all_transforms(img):
    results = {}
    # ---------------- Translasi ----------------
    T = np.array([[1,0,-30],
                  [0,1,-20],
                  [0,0,1]], dtype=np.float32)

    start = time.time()
    translated = cv2.warpPerspective(img, T, (w,h))
    t_time = time.time() - start
    results["Translasi"] = (translated, t_time)

    # ---------------- Rotasi ----------------
    M_rot = cv2.getRotationMatrix2D((w//2,h//2), -10, 1)

    start = time.time()
    rotated = cv2.warpAffine(img, M_rot, (w,h))
    r_time = time.time() - start
    results["Rotasi"] = (rotated, r_time)

    # ---------------- Scaling ----------------
    M_scale = np.array([[1.1,0,0],
                        [0,1.1,0]], dtype=np.float32)
    start = time.time()
    scaled = cv2.warpAffine(img, M_scale, (w,h))
    s_time = time.time() - start
    results["Scaling"] = (scaled, s_time)

    # ---------------- Affine ----------------
    pts1 = np.float32([[50,50],[200,50],[50,200]])
    pts2 = np.float32([[40,70],[210,60],[60,210]])

    M_affine = cv2.getAffineTransform(pts1, pts2)

    start = time.time()
    affine = cv2.warpAffine(img, M_affine, (w,h))
    a_time = time.time() - start
    results["Affine"] = (affine, a_time)

    # ---------------- Perspective ----------------
    src_pts = np.float32([[50,50],[w-50,50],[50,h-50],[w-50,h-50]])
    dst_pts = np.float32([[30,70],[w-30,40],[60,h-30],[w-60,h-40]])

    M_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)

    # Nearest
    start = time.time()
    p_near = cv2.warpPerspective(img, M_persp, (w,h),
                                 flags=cv2.INTER_NEAREST)
    near_time = time.time() - start
    results["Persp-Nearest"] = (p_near, near_time)

    # Bilinear
    start = time.time()
    p_linear = cv2.warpPerspective(img, M_persp, (w,h),
                                   flags=cv2.INTER_LINEAR)
    lin_time = time.time() - start
    results["Persp-Bilinear"] = (p_linear, lin_time)

    # Bicubic
    start = time.time()
    p_cubic = cv2.warpPerspective(img, M_persp, (w,h),
                                  flags=cv2.INTER_CUBIC)
    cub_time = time.time() - start
    results["Persp-Bicubic"] = (p_cubic, cub_time)
    return results

# =========================================================
# APPLY TRANSFORMASI
# =========================================================
ref_results = apply_all_transforms(img_ref)
dist_results = apply_all_transforms(img_dist)

# =========================================================
# EVALUASI PSNR, MSE, WAKTU
# =========================================================
def evaluate(original, results, label):

    print(f"\n=== EVALUASI UNTUK GAMBAR {label} ===\n")

    for name, (img_trans, t_time) in results.items():
        m = mse(original, img_trans)
        p = psnr(original, img_trans)

        print(name)
        print("MSE  :", round(m,4))
        print("PSNR :", round(p,4))
        print("Time :", round(t_time,6), "detik")
        print()
evaluate(img_ref, ref_results, "LURUS")
evaluate(img_dist, dist_results, "MIRING")

# =========================================================
# VISUALISASI
# =========================================================
plt.figure(figsize=(18,12))
plt.suptitle("Transformasi - Gambar Lurus")

images = [img_ref] + [v[0] for v in ref_results.values()]
titles = ["Original"] + list(ref_results.keys())
for i in range(len(images)):
    plt.subplot(3,3,i+1)
    plt.imshow(images[i])
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()

plt.figure(figsize=(18,12))
plt.suptitle("Transformasi - Gambar Miring")

images2 = [img_dist] + [v[0] for v in dist_results.values()]

for i in range(len(images2)):
    plt.subplot(3,3,i+1)
    plt.imshow(images2[i])
    plt.title(titles[i])
    plt.axis("off")
plt.tight_layout()
plt.show()
