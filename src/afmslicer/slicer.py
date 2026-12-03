"""Module for slicing  two-dimensional arrays to three-dimensional arrays of stacked masks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from loguru import logger
from skimage import measure  # pylint: disable=no-name-in-module
from skimage.segmentation import (  # pylint: disable=no-name-in-module
    clear_border,
    watershed,
)


def to_binary(
    stacked_array: npt.NDArray[np.float64],
    slices: int | None = None,
    layers: npt.NDArray | None = None,
    min_height: np.float64 | None = None,
    max_height: np.float64 | None = None,
) -> npt.NDArray[bool]:
    """
    Convert a three-dimensional sliced array of heights into binary arrays.

    A three-dimensional array of heights is converted to binary where each layer indicates whether a position in the
    two-dimensional cross-section is above the threshold for that layer. If not explicitly provided thresholds are
    determined from the data itself.

    This is a prelude to segmenting each layer to identify objects.

    Parameters
    ----------
    stacked_array : npt.NDArray
        Three-dimensional numpy array of image heights, each layer should be a copy of the original.
    slices : int, optional
        Number of slices to mask. Determined directly from data if not provided (i.e. depth of three-dimensional array).
    layers : npt.NDArray, optional
        Array of height thresholds for each slice. Determined directly from data if not provided.
    min_height : np.float64, optional
        Minimum height. Determined directly from data if not provided.
    max_height : np.float64, optional
        Maximum height. Determined directly from data if not provided.

    Returns
    -------
    npt.NDArray[bool]
        Three-dimensional binary array.
    """
    slices = stacked_array.shape[2] if slices is None else slices
    min_height = np.min(stacked_array) if min_height is None else min_height
    max_height = np.max(stacked_array) if max_height is None else max_height
    layers = np.linspace(min_height, max_height, slices) if layers is None else layers
    sliced_mask = stacked_array.copy()
    for layer, height in enumerate(layers):
        sliced_mask[:, :, layer] = np.where(stacked_array[:, :, layer] > height, 1, 0)
    # We want to capture the maximum...
    sliced_mask[:, :, slices - 1] = np.where(
        stacked_array[:, :, slices - 1] >= max_height, 1, 0
    )
    return sliced_mask


def mask_array(
    array: npt.NDArray[np.float64],
    mask: npt.NDArray[np.bool] | None = None,
    fill_value: int = 0,
) -> npt.NDArray[np.float64]:
    """
    Make a masked copy of an array.

    Parameters
    ----------
    array : npt.NDArray[np.float64]
        Array to be masked.
    mask : npt.NDArray[np.bool], optional
        Mask to apply to data.
    fill_value : int
        Value to use for masked points, defaults to ``0`` and shouldn't need changing.

    Returns
    -------
    npt.NDArray[np.float64]
        ``MaskedArray`` of original ``array``. If no mask is supplied the mask is ``None``.

    Examples
    --------
    >>> import numpy as np
    >>> from afmslicer import slicer
    >>>
    >>> array = np.asarray([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
    >>> masked_array = mask_array(array=array)
    >>> mask = np.asarray([[False, True], [True, False]], dtype=np.bool)
    >>> masked_array = mask_array(array=array, mask=mask)
    """
    mask = None if mask is None else mask
    return np.ma.MaskedArray(data=array, mask=mask, fill_value=fill_value)


def slicer(heights: npt.NDArray[np.float64], slices: int) -> npt.NDArray[np.float64]:
    """
    Convert a two-dimensional array of heights to a three-dimensional masked array.

    Parameters
    ----------
    heights : npt.NDArray[np.float64]
        Two-dimensional numpy array of heights.
    slices : int
        Number of slices to make.

    Returns
    -------
    npt.NDArray[np.float64]
        Expanded numpy array to three dimensions as `numpy masked array
        <https://numpy.org/doc/stable/reference/maskedarray.html`_ .

    Examples
    --------
    >>> import numpy as np
    >>> simple = np.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    >>> slicer(heights=simple, slices=2)
    array([[[1, 1],
        [2, 2],
        [3, 3]],

       [[4, 4],
        [5, 5],
        [6, 6]],

       [[7, 7],
        [8, 8],
        [9, 9]]])
    """
    heights = mask_array(array=heights)
    return np.repeat(
        heights[
            :,
            :,
            np.newaxis,
        ],
        repeats=slices,
        axis=2,
    )


def show_layers(array: npt.NDArray) -> None:
    """
    Helper function for debugging which shows individual layers of a three-dimensional numpy array.

    Parameters
    ----------
    array : npt.NDArray
        Three-dimensional numpy array.
    """
    assert len(array.shape) == 3, f"Array is not 3D : {array.shape=}"
    for layer in np.arange(0, array.shape[-1]):
        print(f"\nLayer {layer} \n{array[...,layer]=}\n")  # noqa: T201


def segment(
    array: npt.NDArray,
    method: str | None = "label",
    tidy_border: bool = True,
    **kwargs: dict[str, Any] | None,
) -> npt.NDArray:
    """
    Segment an array.

    Parameters
    ----------
    array : npt.NDArray
        Two-dimensional numpy array to segment.
    method : str, optional
        Segmentation method, supports the ``label`` (default) and ``watershed`` methods implemented by Scikit Image.
    tidy_border : bool
        Whether to remove objects that straddle the border of the image.
    **kwargs : dict[str, Any], optional
        Additional arguments to pass for segmentation.

    Returns
    -------
    npt.NDArray
        Labelled array of objects.
    """
    method = "label" if method is None else method
    if tidy_border:
        array = clear_border(array)
    segmenter = _get_segments(method)
    return segmenter(array, **kwargs)


def _get_segments(
    method: str = "",
) -> Callable[[npt.NDArray[np.bool]], npt.NDArray[np.int32]]:
    """
    Creator component which determines which threshold method to use.

    Parameters
    ----------
    method : str
        Segmentation method to use, currently supports ``label`` (default) and ``watershed``.

    Returns
    -------
    Callable
        Returns function appropriate for the required segmentation method.

    Raises
    ------
    ValueError
        Unsupported methods result in ``ValueError``.
    """
    if method == "watershed":
        return _watershed
    if method == "label":
        return _label
    raise ValueError()


def _watershed(array: npt.NDArray[np.int32], **kwargs) -> npt.NDArray[np.int32]:
    """
    Segment array using ``watershed`` method.

    Uses the `watershed
    <https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.watershed>`__ method from
    Scikit Image to segment the image.

    Parameters
    ----------
    array : npt.NDArray[np.int32]
        Boolean array.
    **kwargs : dict[str, Any], optional
        Additional arguments to pass to ``watershed``.

    Returns
    -------
    npt.NDArray[np.int32]
        Labelled image.
    """
    return watershed(array, **kwargs).astype(np.int32)


def _label(array: npt.NDArray[np.int32], **kwargs) -> npt.NDArray[np.int32]:
    """
    Segment array using ``label`` method.

    Uses the `label <https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.label>`__
    method from Scikit Image to segment the image.

    Parameters
    ----------
    array : npt.NDArray[np.int32]
        Boolean array.
    **kwargs : dict[str, Any], optional
        Additional arguments to pass to ``label``.

    Returns
    -------
    npt.NDArray[np.int32]
        Labelled image.
    """
    return measure.label(array, **kwargs).astype(np.int32)


def segment_slices(
    array: npt.NDArray[np.bool], method: str | None = "label", tidy_border: bool = False
) -> npt.NDArray[np.bool]:
    """
    Segment individual layers of a three-dimensional numpy array.

    Parameters
    ----------
    array : npt.NDArray[np.bool]
        Three-dimensional boolean array to be segmented.
    method : str
        Sgementation method to use. Currne options are ``label`` (default) and ``watershed``.
    tidy_border : bool
        Whether to tidy the border.

    Returns
    -------
    npt.NDArray[np.bool]
        Three-dimensional array of labelled layers.
    """
    for layer in np.arange(array.shape[2]):
        array[:, :, layer] = segment(array[:, :, layer], method, tidy_border)
    return array


def region_properties_by_slices(
    array: npt.NDArray[np.int32], spacing: float, properties: list[str] | None = None
) -> list[dict[str, npt.NDArray]]:
    """
    Calculate region properties for each layer in a three-dimensinoal sliced array.

    Parameters
    ----------
    array : npt.NDArray[np.int32]
        Three-dimensional sliced and labelled array.
    spacing : float
        Pixel to nanometer scaling.
    properties : list[str], optional
        List of properties to calculate (see `Scikit Image Region Properties Note
        <https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.regionprops>_`). Should include
        ``label`` and defaults to ``['label', 'area']``.

    Returns
    -------
    list[dict[str, npt.NDArray]]
        List of dictionaries from ``regionprops_tables()`` calculated using skimage.
    """
    properties = ["label", "area"] if properties is None else properties
    slice_properties = []
    for layer in range(array.shape[2]):
        slice_properties.append(
            measure.regionprops_table(
                array[:, :, layer].astype(np.int32),
                properties=properties,
                spacing=spacing,
            )
        )
    return slice_properties


def mask_small_artefacts(
    labelled_array: npt.NDArray[np.int32],
    properties: list[dict[str, npt.NDArray]],
    minimum_size: float,
) -> npt.NDArray[np.int32]:
    """
    Mask labelled features that are less than a specified size from two-dimensional array.

    Parameters
    ----------
    labelled_array : npt.NDArray[np.int32]
        A single masked layer.
    properties : list[dict[str, npt.NDArray]]
        The properties of labelled objects for each layer.
    minimum_size : float
        Minimum size below which labelled regions are removed.

    Returns
    -------
    npt.NDArray[np.int32]
        Masked array with labelled regions smaller than ``minimum_size`` masked.
    """
    if not isinstance(labelled_array, np.ma.MaskedArray):
        error_msg = f"'labelled_array' is not masked : {type(labelled_array)=}"
        raise TypeError(error_msg)
    assert len(labelled_array.shape) == 2, (
        "The labelled array should only have two dimensions."
    )
    for label, area in zip(properties["label"], properties["area"], strict=True):
        if area <= np.float64(minimum_size):  # type: ignore[attr-defined]
            labelled_array.mask = np.where(
                labelled_array.data == label, True, labelled_array.mask
            )
    return labelled_array


def mask_small_artefacts_all_layers(
    labelled_array: npt.NDArray[np.int32],
    properties: list[Any],
    minimum_size: float,
):
    """
    Mask labelled features that are less than a specified size from three-dimensional array.

    Parameters
    ----------
    labelled_array : npt.NDArray[np.int32]
        A three-dimensional array with labelled regions.
    properties : dict[int, Any]
        The properties of labelled objects for each layer.
    minimum_size : float
        Minimum size below which labelled regions are removed.

    Returns
    -------
    npt.NDArray[np.int32]
        Masked array with labelled regions smaller than ``minimum_size`` masked.
    """
    assert labelled_array.shape[2] == len(properties), (
        f"The three-dimensional array has {labelled_array.shape[2]} layers which differs from the number of layer "
        f"properties {len(properties)}"
    )
    masked_array = np.ma.masked_all_like(labelled_array)
    # For each layer extract the area to a dictionary
    for layer in range(labelled_array.shape[2]):
        masked_array[:, :, layer] = mask_small_artefacts(
            labelled_array=labelled_array[:, :, layer],
            properties=properties[layer],
            minimum_size=minimum_size,
        )
    return masked_array


def remove_small_areas_from_region_props(
    sliced_region_props: list[dict[str, npt.NDArray]], minimum_size: float
) -> list[dict[str, npt.NDArray]]:
    """Remove areas less than minimum size from region properties.

    Parameters
    ----------
    sliced_region_props : list[dict[str, npt.NDArray]]
        List of dictionaries with keys ``label`` and ``area``, each dictionary corresponds to the
        ``regionprops_table()`` of a slice/layer.
    minimum_size : int | float
        Minimum size to retain areas.

    Returns
    -------
    list[dict[str, npt.NDArray]]
        A filtered list of slice/layer region properties with ``label``/``area`` removed where ``area < minimum_size``.

    Examples
    --------
    >>> import numpy as np
    >>> from afmslicer import slicer
    >>>
    >>> sliced_region_properties = [
                {
                    "label": np.asarray([1, 2, 3, 4, 5]),
                    "area": np.asarray([10, 20, 30, 40, 50]),
                }
            ]
    >>> minimum_size = 30
    >>> slicer.remove_small_areas_from_region_properties(sliced_region_properties, minimum_size)
        [
            {
                'area': array([30, 40, 50]),
                'label': array([3, 4, 5]),
            },
        ]
    """
    if minimum_size:
        clean = []
        for region_props in sliced_region_props:
            layer_info = {
                "label": region_props["label"][region_props["area"] >= minimum_size],
                "area": region_props["area"][region_props["area"] >= minimum_size],
            }
            clean.append(layer_info)
        return clean
    return sliced_region_props


def slice_3d(
    array: npt.NDArray[np.float64], scaling: float, binary: bool = False
) -> npt.NDArray[np.int8, np.float64]:
    """
    Convert a two-dimensional array of heights into a three-dimensional binary array.

    Rather than taking a fixed number of slices as with ``slicer()`` we here use the observed range and the scaling,
    which typically comes from the scan itself to determine the appropriate number of slices to take so that they are
    correctly scaled to the same as the x/y axis of the array.

    Parameters
    ----------
    array : npt.NDArray[np.float64]
        A two-dimensional array of heights.
    scaling : float
        Pixel to nanometre scaling.
    binary : bool
        Whether to create a boolean array. If `True` each pixel is dichotomised to `0`/`1` if the height is within the
        range for that layer. If `False` the value for that layer is returned, this is useful if you want to use colour
        gradients when viewing three dimensional plots.

    Returns
    -------
    npt.NDArray[np.int8, np.float64]
        A three-dimensional array scaled by `scaling`.
    """
    min_height = array.min()
    max_height = array.max()
    # We want at least one layer even if all points are the same height (highly unlikely though!)
    layers = (
        1
        if max_height - min_height == 0
        else int(np.ceil(max_height - min_height) / scaling)
    )
    # Make two arrays of the lower and upper bounds for each layer
    lower_bounds = min_height + (np.arange(layers) * scaling)
    upper_bounds = lower_bounds + scaling
    # Build a 3D boolean array of which values need using in each layer
    in_slice = (array[np.newaxis, ...] >= lower_bounds[:, np.newaxis, np.newaxis]) & (
        array[np.newaxis, ...] < upper_bounds[:, np.newaxis, np.newaxis]
    )
    # Add the final slice element by element
    in_slice[-1] |= array == max_height
    if binary:
        logger.info("Creating a binary 3D array.")
        # Zero bottom layer
        in_slice[0] = False
        return in_slice.astype(np.int8)
    logger.info("Using heights in 3D array.")
    # Return the values in each layer, otherwise replace with zero
    return np.where(in_slice, array[np.newaxis, ...], 0)
