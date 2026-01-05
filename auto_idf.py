import numpy as np
from scipy import ndimage
from skimage.morphology import local_maxima
from skimage.segmentation import watershed

from .utils import affine_transform, scan_2_scan_matrix

DST_SHAPE_MM = 150
DST_SPACING = np.array([1., 1., 1.])
DST_SHAPE = (DST_SHAPE_MM / DST_SPACING).round().astype(int)
DST_ML_PER_VOX = np.prod(DST_SPACING) / 1000

GLAND_EXPANSION = 10  # mm

SUV_THRESHOLD = 4
CONNECTIVITY = 3

FOOTPRINT = ndimage.generate_binary_structure(3, CONNECTIVITY)

#
# Load prostate and bladder contours
#
organ_delineation_results: dict[str, np.ndarray] = ...
# PET scan
pet = organ_delineation_results['pet']  # shape (D,H,W,1)
pet_shape = np.array(pet.shape[:3])
pet_origin = organ_delineation_results['pet_origin']
pet_spacing = organ_delineation_results['pet_spacing']
# # CT scan
# ct = organ_delineation_results['roi_ct']  # shape (D,H,W,1)
# ct_shape = np.array(ct.shape[:3])
# ct_origin = organ_delineation_results['roi_ct_origin']
# ct_spacing = organ_delineation_results['ct_spacing']
# Prostate and bladder delineation
# logits prediction of finer delineation U-Net.
# Channel definition: 0-background, 1-prostate, 2-bladder.
logit = organ_delineation_results['finer_logit']  # shape (D,H,W,3)
pred_origin = organ_delineation_results['finer_origin']
pred_spacing = organ_delineation_results['finer_spacing']

#
# Crop and resample
#
dst_origin = pet_origin + (pet_shape * pet_spacing - DST_SHAPE * DST_SPACING) / 2
# PET
pet = affine_transform(
    pet,
    scan_2_scan_matrix(dst_origin, DST_SPACING, pet_origin, pet_spacing),
    dst_shape=DST_SHAPE,
    order=1,
)[..., 0]
pet_origin = dst_origin
pet_shape = DST_SHAPE
pet_spacing = DST_SPACING
# # CT
# dst_origin = ct_origin + (ct_shape * ct_spacing - DST_SHAPE * DST_SPACING) / 2
# ct = affine_transform(
#     ct,
#     scan_2_scan_matrix(dst_origin, DST_SPACING, ct_origin, ct_spacing),
#     dst_shape=DST_SHAPE,
#     order=1,
# )[..., 0]
# ct_origin = dst_origin
# ct_spacing = DST_SPACING
# Prostate and bladder
logit = affine_transform(
    logit,
    scan_2_scan_matrix(pet_origin, DST_SPACING, pred_origin, pred_spacing),
    dst_shape=pet_shape,
    order=1,
)
pred = np.argmax(logit, axis=-1)
pred_origin = pet_origin
pred_spacing = DST_SPACING
prostate = pred == 1
bladder = pred == 2

#
# Delineate cancer
#
src_prostate = prostate
src_bladder = bladder
prostate_structure = ndimage.generate_binary_structure(3, 1)
prostate_structure[-1] = False
for _ in range(GLAND_EXPANSION):
    # NOTE expand bladder first
    bladder = ndimage.binary_dilation(bladder, mask=~prostate)
    prostate = ndimage.binary_dilation(prostate, structure=prostate_structure, mask=~bladder)

cancer = None
suv_threshold_mask = pet > SUV_THRESHOLD
if not np.any(prostate & suv_threshold_mask):
    print('No cancer.')
else:
    # cancer <- CC grew from prostate
    local_maxima_mask = local_maxima(pet, FOOTPRINT=FOOTPRINT, connectivity=CONNECTIVITY)
    local_maxima_label, num_local_maxima = ndimage.label(local_maxima_mask, structure=FOOTPRINT)
    # Leave only CCs inside the prostate
    cancer_seg_indices = np.unique(local_maxima_label[prostate])[1:]
    if cancer_seg_indices.size == 0:
        print('No cancer.')
        # NOTE Keep those seeds outside the prostate, and filter the corresponding CC later.
    else:
        seg = watershed(-pet, markers=local_maxima_label, connectivity=CONNECTIVITY, mask=suv_threshold_mask)
        if True:
            more_inside_bladder_indices = []
            for index in cancer_seg_indices:
                seg_i = (seg == index)
                if (seg_i & src_bladder).sum() > (seg_i & src_prostate).sum():
                    more_inside_bladder_indices.append(index)
            cancer_seg_indices = list(set(cancer_seg_indices) - set(more_inside_bladder_indices))
        cancer = np.isin(seg, cancer_seg_indices)
        if not np.any(cancer):
            print('No cancer.')
            cancer = None

    # Summary
    if cancer is not None:
        suv_min = pet[cancer].mean()
        suv_max = pet[cancer].max()
        prostate_volume = prostate.sum() * DST_ML_PER_VOX
        cancer_volume = cancer.sum() * DST_ML_PER_VOX
        print(f'SUV mean {suv_min:.2f} max {suv_max:.2f} ')
        print(f'Volume/mL prostate {prostate_volume:.2f} cancer {cancer_volume:.2f}')

print()
