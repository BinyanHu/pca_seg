from itertools import reduce
from math import comb
from math import pi as PI

import numpy as np
from scipy import ndimage


def affine_transform(
    image: np.ndarray,
    dst_2_src: np.ndarray,
    dst_shape=None,
    sparse=False,
    order=2,
    pad_value=0,
    keep_range=True,
    prefilter=True,
):
    # Parse
    src_shape = np.array(image.shape[:-1])
    m, n = dst_2_src.shape
    if m == n:
        dst_2_src = dst_2_src[:m-1]
    dst_2_src, inv_offset = dst_2_src[:, :-1], dst_2_src[:, -1]
    if dst_shape is None:
        dst_shape = src_shape
    else:
        dst_shape = np.array(dst_shape)

    image = _affine_transform_helper(
        ndimage.affine_transform,
        image,
        sparse=sparse, order=order,
        pad_value=pad_value,
        keep_range=keep_range,
        dst_shape=dst_shape,
        matrix=dst_2_src, offset=inv_offset,
        output_shape=tuple(dst_shape),
        prefilter=prefilter,
    )

    return image


def _affine_transform_helper(
    transform_func,
    image,
    sparse, order,
    pad_value,
    keep_range,
    dst_shape,
    **kwargs,
) -> np.ndarray:
    keep_range = keep_range and (order > 1)

    def _transform(image: np.ndarray, pad_value):
        channels = image.shape[-1]
        if ((order > 0) and (image.dtype not in (np.float32, np.float64))) or (image.dtype == np.float16):
            image = image.astype(np.float32)
        dtype = image.dtype
        pad_value = np.broadcast_to(pad_value, channels).astype(dtype)
        dst_image = np.zeros((*dst_shape, channels), dtype=dtype)
        for i, cval in enumerate(pad_value):
            src_img = image[..., i]
            dst_img = dst_image[..., i]
            if keep_range:
                axes = tuple(range(image.ndim-1))
                src_min, src_max = src_img.min(axis=axes, keepdims=True), src_img.max(axis=axes, keepdims=True)
            transform_func(
                src_img,
                order=order,
                mode='constant',
                cval=cval,
                output=dst_img,
                **kwargs,
            )
            if keep_range:
                dst_img.clip(src_min, src_max, out=dst_img)
        return dst_image

    if sparse and (order > 0):
        if image.dtype == bool:
            return _transform(image, pad_value) > 0.5
        else:
            # NOTE the (squeezed) `sparse_flatten` is also the inv_indices which can be used to
            # reconstruct the original array
            unique_values, sparse_flatten = np.unique(image, return_inverse=True)
            # NOTE `unique_values` is already sorted (numerically)
            num_unique_values = len(unique_values)
            if num_unique_values == 1:
                return np.full((*dst_shape, image.shape[-1]), unique_values[0], dtype=image.dtype)
            elif num_unique_values == 2:
                # interpolate - cast
                image = _transform(image, pad_value)
                return np.where(image > unique_values.mean(), unique_values[1], unique_values[0])
            else:
                # one_hot - interpolate - argmax
                onehot_image = one_hot(
                    sparse_flatten.reshape(image.shape[:-1]),
                    num_classes=num_unique_values,
                    dtype=np.float32
                )
                if pad_value in unique_values:
                    prob_pad_value = np.where(unique_values == pad_value, 1, 0)
                else:
                    raise NotImplementedError
                prob_image = _transform(onehot_image, prob_pad_value)
                sparse_image = np.argmax(prob_image, axis=-1)[..., None]
                return unique_values[sparse_image]
    else:
        return _transform(image, pad_value)


def one_hot(x, num_classes=None, dtype=bool):
    ''' Convert `x` to one-hot encoding, if `num_classes` not specified, will
        take `max(x)` as the number.
    '''
    x = np.asarray(x)
    src_shape = x.shape
    if not num_classes:
        num_classes = x.max() + 1

    x = x.ravel()
    size = x.size
    valid_mask = (0 <= x) & (x < num_classes)
    y = np.zeros((size, num_classes), dtype=dtype)
    y[np.arange(size, dtype=np.int32)[valid_mask], x[valid_mask].astype(np.int32)] = np.array(1, dtype=dtype)
    y = np.reshape(y, [*src_shape, num_classes])

    return y


def scan_2_scan_matrix(src_origin, src_spacing, dst_origin, dst_spacing):
    return Affiner(len(src_origin)).translate(
        src_origin/src_spacing
    ).zoom(
        src_spacing/dst_spacing, centered=False
    ).translate(
        -dst_origin/dst_spacing
    ).get_matrix()


def _to_float(x):
    return np.asarray(x, float)


def extend_to_centered_matrix(matrix, src_shape, dst_shape=None):
    ndim = matrix.shape[0]
    src_shape = _to_float(src_shape)
    if dst_shape is None:
        dst_shape = src_shape
    else:
        dst_shape = _to_float(dst_shape)
    src_center = (src_shape - 1) / 2
    dst_center = (dst_shape - 1) / 2
    curr_center = (matrix @ src_center[:, None])
    offset = dst_center[:, None] - curr_center
    matrix = np.concatenate([
        np.concatenate([matrix, offset], axis=1),
        [[0]*ndim+[1]],
    ], axis=0)
    return matrix


def extend_to_matrix(matrix):
    matrix = np.pad(matrix, [[0, 1], [0, 1]])
    matrix[-1, -1] = 1
    return matrix


def get_rotate_matrix(angle, src_shape=None, dst_shape=None):
    ''' Centered rotation
    '''
    angle = _to_float(angle)
    angle *= (PI / 180.0)
    if angle.size == 1:
        cos, sin = np.cos(angle), np.sin(angle)
        matrix = _to_float([
            [cos, sin],
            [-sin, cos]
        ])
    elif angle.size == 3:
        matrices = []
        for axis, curr_plane_angle in enumerate(angle):
            matrix = np.eye(3)
            cos, sin = np.cos(curr_plane_angle), np.sin(curr_plane_angle)
            first = (axis + 1) % 3
            second = (axis + 2) % 3
            matrix[first, first] = cos
            matrix[first, second] = sin
            matrix[second, first] = -sin
            matrix[second, second] = cos
            matrices.append(matrix)
        matrix = reduce(np.matmul, matrices)
    else:
        raise NotImplementedError

    if src_shape is None:
        return extend_to_matrix(matrix)
    else:
        return extend_to_centered_matrix(matrix, src_shape, dst_shape)


def get_shear_matrix(angles, src_shape=None, dst_shape=None):
    ''' Centered shearing.
    '''
    angles = _to_float(angles)
    angles *= (PI / 180.0)
    if angles.size == 2:
        tans = np.tan(angles)
        matrix = _to_float([
            [1, tans[0]],
            [tans[1], 1]
        ])
    elif angles.size == 6:
        matrices = []
        for axis, curr_plane_angles in enumerate(angles):
            matrix = np.eye(3)
            tans = np.tan(curr_plane_angles)
            first = (axis + 1) % 3   # 1, 2, 0
            second = (axis + 2) % 3  # 2, 0, 1
            matrix[first, second] = tans[0]
            matrix[second, first] = tans[1]
            matrices.append(matrix)
        matrix = reduce(np.matmul, matrices)
    else:
        raise NotImplementedError

    if src_shape is None:
        return extend_to_matrix(matrix)
    else:
        return extend_to_centered_matrix(matrix, src_shape, dst_shape)


def get_zoom_matrix(zooming, src_shape=None, dst_shape=None):
    ''' Centered zooming.
    '''
    matrix = np.diag(_to_float(zooming))
    if src_shape is None:
        return extend_to_matrix(matrix)
    else:
        return extend_to_centered_matrix(matrix, src_shape, dst_shape)


def get_flip_matrix(flipping, shape):
    flipping = _to_float(flipping)
    shape = _to_float(shape)
    ndim = flipping.size
    matrix = np.eye(ndim, dtype=float) - 2. * np.diag(flipping)
    # 1 0
    # 0 -1
    matrix = np.concatenate([
        np.concatenate([matrix, (flipping*shape)[:, None]], axis=1),
        [[0]*ndim+[1]]
    ], axis=0)
    # 1  0 0
    # 0 -1 W
    # 0  0 1
    return matrix


class Affiner:
    def __init__(self, ndim):
        self.ndim = ndim
        self._transforms = []

    def affine(self, matrix: np.ndarray, dst_shape=None):
        ndim = self.ndim
        m, n = matrix.shape
        assert m in (ndim, ndim+1)
        assert n == ndim + 1
        if m == n - 1:
            matrix = np.concatenate([matrix, [0.]*ndim+[1.]], axis=0)
        self._transforms.append(('a', matrix))
        if dst_shape is not None:
            self.crop(dst_shape)
        return self

    def rotate(self, angle, centered=True):
        ''' Clockwise rotation.
        '''
        angle = _to_float(angle)
        rotate_freedom = comb(self.ndim, 2)
        if rotate_freedom == 1:
            if angle.shape not in ((), (1,)):
                raise ValueError('Expect rotation of a scalar value.')
            if angle.shape == (1,):
                angle = angle[0]
        elif angle.shape != (rotate_freedom,):
            raise ValueError(f'Expect rotations of {rotate_freedom} freedoms.')
        self._transforms.append(('r', angle, centered))
        return self

    def shear(self, angles, centered=True):
        ''' Shear towards the positive direction.
        '''
        angles = _to_float(angles)
        rotate_freedom = comb(self.ndim, 2)
        if rotate_freedom == 1:
            if angles.shape != (2,):
                raise ValueError('Expect shearing of a 2-vector.')
        elif rotate_freedom == 3:
            if angles.shape != (3, 2):
                raise ValueError('Expect shearing of a 3x2 array.')
        self._transforms.append(('s', angles, centered))
        return self

    def zoom(self, zooming, centered=True):
        zooming = _to_float(zooming)
        zooming = np.broadcast_to(zooming, self.ndim)
        self._transforms.append(('z', zooming, centered))
        return self

    def translate(self, translation):
        translation = _to_float(translation)
        self._transforms.append(('t', translation))
        return self

    def flip(self, flipping):
        flipping = _to_float(flipping)
        if flipping.shape != (self.ndim,):
            raise ValueError(f'Expect flip on {self.ndim} dimensions.')
        self._transforms.append(('f', flipping))
        return self

    def crop(self, dst_shape, centered=False):
        ''' Crop

        If not centered, just set the current shape to `dst_shape`.
        '''
        self._transforms.append(('c', _to_float(dst_shape), centered))
        return self

    def center_crop(self, dst_shape):
        return self.crop(dst_shape, centered=True)

    def get_matrix(self, src_shape=None, return_shape=False):
        if src_shape is not None:
            curr_shape = np.array(src_shape)
        else:
            curr_shape = None
        del src_shape

        matrix = np.eye(self.ndim+1)
        # NOTE t for transformation, p for parameter
        for transform in self._transforms:
            if len(transform) == 2:
                t, p = transform
                centered = False
            elif len(transform) == 3:
                t, p, centered = transform
            if centered:
                assert curr_shape is not None
                src_shape_ = curr_shape
            else:
                src_shape_ = None
            if t == 'a':   # p for matrix
                matrix = p @ matrix
            elif t == 'r':  # p for rotation angle
                matrix = get_rotate_matrix(p, src_shape_) @ matrix
            elif t == 's':  # p for shearing angles
                matrix = get_shear_matrix(p, src_shape_) @ matrix
            elif t == 'z':  # p for zooming scale
                matrix = get_zoom_matrix(p, src_shape_) @ matrix
            elif t == 't':  # p for translation
                matrix[:-1, -1] += p
            elif t == 'f':  # p for do_flip
                matrix = get_flip_matrix(p, curr_shape) @ matrix
            elif t == 'c':
                if centered:
                    matrix[:-1, -1] += (p - curr_shape) / 2
                    curr_shape = p
                else:
                    curr_shape = p
            else:
                raise NotImplementedError(t)

        if return_shape:
            return matrix, curr_shape.round().astype(int)
        else:
            return matrix
