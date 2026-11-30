"""Classes for the AFMSlicer package."""

from __future__ import annotations

from pkgutil import get_data
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass
from topostats.classes import TopoStats

from afmslicer import __version__, plotting, slicer, statistics

# pylint: disable=too-many-instance-attributes


@dataclass(
    repr=True,
    eq=True,
    config=ConfigDict(arbitrary_types_allowed=True, validate_assignment=True),
    validate_on_init=True,
)
class AFMSlicer(TopoStats):  # type: ignore[misc]
    """
    Class for AFMSlicer data and attributes.

    The class inherits ``TopoStats`` class and has all of its attributes such as ``image``, ``image_original``,
    ``filename`` and ``pixel_to_nm_scaling`` which are used (as well as others which are not used such as
    ``grain_crops``).

    Attributes
    ----------
    image : npt.NDArray[np.float64]
        Two-dimensional array of heights after filtering/flattening.
    image_original : npt.NDArray[np.float64]
        Two-dimensional array of original heights.
    filename : str
        Image filename.
    pixel_to_nm_scaling : float
        Pixel to nano-metre scaling factor.
    layers : npt.NDArray[np.float64], optional
        The boundaries of heights for sliced layers to be taken through the original image.
    sliced_array : npt.NDArray[np.float64], optional
        Three dimensional array of ``slices`` of the original ``image``.
    sliced_mask : npt.NDArray[bool], optional
        A three dimensional array of ``slices`` where each layer is a mask for the heights given in ``layers``.
    sliced_segments : npt.NDArray[np.int32]
        A three dimensional array of ``slices`` where each layer has been segmented.
    sliced_segments_clean : npt.NDArray[np.int32]
        A three dimensional array of ``slices`` where small objects have been masked. The threshold for masking comes
        from the configuration file under ``slicing.minimum_size`` and is ``8000`` nanometres squared by default.
    sliced_region_properties : list[list[Any]]
        A list of ``region_props`` for each object in each layer. There is one list for each layer.
    segment_method : str, optional
        Method for segmenting individual layers.
    min_height : float, optional
        Minimum height. Determined from the data if not provided.
    max_height : float, optional
        Maximum height. Determined from the data if not provided.
    slices : int, optional
        The number of slices taken through the image between the ``min_height`` and ``max_height``.
    full_width_half_max : tuple[int, int]
        The lower and upper bound of the Full Width Half Max from the distribution of the number of pores per
        layer. Used to select the layers whose areas are of interest and are plotted.
    fig_objects_per_layer : tuple[plt.Figure, plt.Axes], optional
        Matplotlib figure and axes objects from plotting the layer vs the number of objects.
    fig_log_objects_per_layer : tuple[plt.Figure, plt.Axes], optional
        Matplotlib figure and axes objects from plotting the layer vs the log number of objects.
    fig_area_per_layer : tuple[plt.Figure, plt.Axes], optional
        Matplotlib figure and axes objects from plotting the layer vs the total area of objects.
    fig_log_area_per_layer : tuple[plt.Figure, plt.Axes], optional
        Matplotlib figure and axes objects from plotting the layer vs the log of the total area of objects.
    area_by_layer : list[list[float]], optional
        List of the area of each object within a given layer.
    cumulative_area_by_layer : pd.DataFrame, optional
        List of pandas dataframes of the sorted area, cumulative sum and cumulative fraction.
    hcfa : pd.DataFrame, optional
        Pandas dataframes of the Half Cumulative Fraction of the total Area for each layer.
    centroid_by_layer : list[list[tuple[float, float]]], optional
        List of the centroid (as a tuple) of each object within a given layer.
    feret_maximum_by_layer : list[list[float]], optional
        List of the maximum feret distance of each object within a given layer.
    statistics : pd.DataFrame
        Data frame of statistics about each pore on each layer. At a bare minimum it will contain the ``area`` of each
        pore, but optionally can contain the ``feret_max_diameter`` and ``centroid`` coordinates of each pore.
    """

    # We may need to set a default_factory see
    # https://stackoverflow.com/questions/70306311/pydantic-initialize-numpy-ndarray
    # https://docs.pydantic.dev/latest/concepts/dataclasses/
    layers: npt.NDArray[np.float64] | None = Field(
        default=None,
        description="Heights at which slices are taken ((max - min) / layers).",
    )
    sliced_array: npt.NDArray[np.float64] | None = Field(
        default=None,
        description="Three dimensional array of ``slices`` of the original ``image``.",
    )
    sliced_mask: npt.NDArray[np.bool] | None = Field(default=None, description="")
    sliced_segments: npt.NDArray[np.int32] | None = Field(default=None, description="")
    sliced_segments_clean: npt.NDArray[np.int32] | None = Field(
        default=None, description=""
    )
    sliced_region_properties: list[Any] | None = Field(
        default=None, description="List of region properties on each layer."
    )
    sliced_region_properties_clean: list[Any] | None = Field(
        default=None, description=""
    )
    pores_per_layer: list[int] | None = Field(
        default=None, description="Number of pores per layer"
    )
    segment_method: str | None = Field(
        default=None, description="Method of segmentation."
    )
    minimum_size: int | float | None = Field(
        default=None,
        description="Minimum size of objects to retain in nano-metres squared.",
    )
    min_height: float | None = Field(
        default=None,
        description="Minimum height in scan. If image has been flattened this reflects the height in the flattened"
        "image, otherwise it is the original images maximum height.",
    )
    max_height: float | None = Field(
        default=None,
        description="Maximum height in scan. If image has been flattened this reflects the height in the flattened"
        "image, otherwise it is the original images maximum height.",
    )
    slices: int | None = Field(default=None, description="Number of slices to take.")
    full_width_half_max: tuple[int, int] | None = Field(
        default=None,
        description="Tuple of the layers covered by the Full Width Half Max.",
    )
    fig_objects_per_layer: tuple[plt.Figure, plt.Axes] | None = Field(
        default=None, description="Plot of objects per layer."
    )
    fig_log_objects_per_layer: tuple[plt.Figure, plt.Axes] | None = Field(
        default=None, description="Plot of the logarithm of objects per layer."
    )
    fig_area_per_layer: tuple[plt.Figure, plt.Axes] | None = Field(
        default=None, description="Plot of the area per layer."
    )
    fig_log_area_per_layer: tuple[plt.Figure, plt.Axes] | None = Field(
        default=None, description="Plot of the logarithm of area per layer."
    )
    area_by_layer: list[list[float]] | None = Field(
        default=None, description="List of lists of area of objects in each layer."
    )
    cumulative_area_by_layer: list[pd.DataFrame] | None = Field(
        default=None, description="list of dataframe of cumulative area by layer."
    )
    hcfa: pd.DataFrame | None = Field(
        default=None,
        description="Dataframe of Half-Cumulative Fraction by Area (HCFA) for each layer.",
    )
    pores_per_layer_mean: float | None = Field(
        default=None, description="Mean number of pores per layer."
    )
    pores_per_layer_std: float | None = Field(
        default=None, description="Standard deviation of pores per layer."
    )
    layer_max_pores: int | None = Field(
        default=None,
        description="List of the maximum feret distance of each object within a given layer.",
    )
    statistics: pd.DataFrame | None = Field(
        default=None,
        description=(
            "Data frame of statistics about each pore on each layer. At a bare minimum it will contain the ``area`` of"
            "each pore."
        ),
    )

    afmslicer_version: str | None = Field(
        default=__version__,
        description="AFMSlicer version the object was created using.",
    )
    slice_max_pores: dict[str, int | float] | None = Field(default=None, description="")

    def __post_init__(self) -> None:
        """
        Set attributes for the ``AFMSlice`` class on instantiation.
        """
        # If no config is supplied we load the default
        if self.config is None:
            self.config = get_data(package="afmslicer", resource="default_config.yaml")
        self.slices = (
            self.config["slicing"]["slices"] if self.slices is None else self.slices
        )
        if self.image is not None:
            self.min_height = (
                np.min(self.image) if self.min_height is None else self.min_height
            )
            self.max_height = (
                np.max(self.image) if self.max_height is None else self.max_height
            )
        else:
            self.min_height = (
                np.min(self.image_original)
                if self.min_height is None
                else self.min_height
            )
            self.max_height = (
                np.max(self.image_original)
                if self.max_height is None
                else self.max_height
            )
        self.layers = (
            np.linspace(self.min_height, self.max_height, self.slices)
            if self.layers is None
            else self.layers
        )
        self.segment_method = (
            self.config["slicing"]["segment_method"]
            if self.segment_method is None
            else self.segment_method
        )
        self.minimum_size = None if self.minimum_size is None else self.minimum_size
        self.filename = self.image_name if self.filename is None else self.filename
        self.image_name = self.filename if self.image_name is None else self.image_name
        self.afmslicer_version = (
            __version__ if self.afmslicer_version is None else self.afmslicer_version
        )
        logger.info(f"[{self.filename}] : AFMSlicer object created. 🔪")
        self.config["output_dir"] = self.config["output_dir"] / self.filename
        logger.info(
            f"[{self.filename}] : Output will be in {self.config['output_dir']}"
        )

    def update_heights(self) -> None:
        """
        Update minimum and maximum height attributes.

        Initially heights are taken from the raw image stored in ``AFMSlicer.image_original``. Flattening with
        ``Filters`` changes the range of these values so we need to update the heights.
        """
        self.min_height = np.min(self.image)
        self.max_height = np.max(self.image)

    def slice_image(self) -> None:
        """
        Slice the image.
        """
        # Slice the array (i.e. duplicate it `slices` times)
        if self.image is None:
            logger.warning(
                f"[{self.filename}] 🚨 No flattenend image detected, using original. 🚨"
            )
            self.image = self.image_original
        self.sliced_array = slicer.slicer(heights=self.image, slices=self.slices)
        logger.debug(f"[{self.filename}] : Created {self.slices} 🔪")
        # Update heights after flattening
        self.update_heights()
        # Mask each layer
        self.sliced_mask = slicer.to_binary(
            stacked_array=self.sliced_array,
            slices=self.slices,
            layers=self.layers,
            min_height=self.min_height,
            max_height=self.max_height,
        )
        logger.debug(f"[{self.filename}] : Mask created 👹")
        # Detect segments within each slice
        self.sliced_segments = slicer.segment_slices(
            self.sliced_mask,
            method=self.segment_method,
        )
        logger.debug(f"[{self.filename}] : Slices segmented")
        # ns-rse 2025-12-10 : Consider first pass of areas using skimage.measure.moments() to quickly get _just_ areas
        # so that small objects can be excluded, only then calculate regionprops on remaining items. Could possibly be
        # extended to only do regionprops on the layers of interest after the Full-Width Half Max has been determeind.
        # Calculate region properties
        self.sliced_region_properties = slicer.region_properties_by_slices(
            array=self.sliced_segments, spacing=self.pixel_to_nm_scaling
        )
        logger.debug(f"[{self.filename}] : Region properties calculated")
        # Mask small objects
        # ns-rse 2026-12-01 : Can we just reassign this to `self.sliced_segments` given we are using masks? What is the
        # benefit of keeping a copy? None I don't think, if doing so we should then recalculate the region properties
        # rather than clean them but that then incurs another pass over every layer and call to
        # skimage.measure.regionprops_table() which is expensive when we have already done this once ⚖️
        if self.minimum_size and self.minimum_size > 0:
            self.sliced_segments_clean = slicer.mask_small_artefacts_all_layers(
                labelled_array=self.sliced_segments,
                properties=self.sliced_region_properties,
                minimum_size=self.minimum_size,
            )
            logger.debug(
                f"[{self.filename}] : Small artefacts masked across all layers"
            )
            self.sliced_region_properties_clean = (
                slicer.remove_small_areas_from_region_props(
                    sliced_region_props=self.sliced_region_properties,
                    minimum_size=self.minimum_size,
                )
            )
            logger.debug(
                f"[{self.filename}] : Small artefacts removed from region properties"
            )
        else:
            self.sliced_segments_clean = self.sliced_segments
            self.sliced_region_properties_clean = self.sliced_region_properties
            logger.debug(
                f"[{self.filename}] : Minimum size is {self.minimum_size}, small artefacts can not be masked"
            )
        # ns-rse 2026-11-30 - Pretty sure we can removed self.sliced_segments_clean as we are now using masked arrays
        # throughout and so self.sliced_segments should be dropped in instead
        # Count the number of pores per layer
        self.pores_per_layer = statistics.count_pores(
            sliced_region_properties=self.sliced_region_properties,
            minimum_size=self.minimum_size,
        )
        self.statistics = statistics.create_statistics_df(
            sliced_region_properties=self.sliced_region_properties
        )
        self.statistics.rename(columns={"label": "pore"}, inplace=True)  # noqa: PD002

        logger.debug(f"[{self.filename}] : Pores per layer extracted")
        if self.config["plotting"]["plot_layers"]:
            # Plot all segmented layers
            plotting.plot_all_layers(
                array=self.sliced_segments_clean,
                img_name=self.filename,
                outdir=self.config["output_dir"],
                format=self.config["plotting"]["format"],
                cmap=self.config["plotting"]["cmap"],
            )
        if self.config["plotting"]["plot_gif"]:
            # Create a GIF of all layers
            plotting.generate_gif(
                sliced_segments=self.sliced_segments_clean,
                outdir=self.config["output_dir"],
                img_name=self.filename,
                duration=self.config["plotting"]["gif_duration"],
                loop=self.config["plotting"]["gif_loop"],
            )
        if self.config["plotting"]["plot_summary"]:
            # Plot pores per layer
            self.fig_objects_per_layer = plotting.plot_pores_by_layer(
                pores_per_layer=self.pores_per_layer,
                img_name=self.filename,
                outdir=self.config["output_dir"],
                format=self.config["plotting"]["format"],
                log=False,
                grid=self.config["plotting"]["grid"],
            )
        # Plot pores per layer (log scale)
        # self.fig_log_objects_per_layer = plotting.plot_pores_by_layer(
        #     pores_per_layer=self.pores_per_layer,
        #     img_name=self.filename,
        #     outdir=self.config["output_dir"],
        #     format=self.config["plotting"]["format"],
        #     log=True,
        # )
        # Optionally calculate additional statistics
        # Areas
        if self.config["slicing"]["area"]:
            logger.debug(f"[{self.filename}] : Calculating areas")
            # Calculate the area by layer
            self.area_by_layer = statistics.area_pores(
                sliced_region_properties=self.sliced_region_properties
            )
            # Calculate the cumulative sum and fraction of areas across layers
            logger.debug(f"[{self.filename}] : Calculating cumulative areas")
            self.cumulative_area_by_layer = statistics.cumulative_areas(
                areas=self.area_by_layer
            )
            # Write cumulative areas across all layers to csv
            statistics.concatenate_areas(areas=self.cumulative_area_by_layer).to_csv(
                self.config["output_dir"] / "cumulative_area.csv",
                index=False,
            )
            # HCFA
            logger.debug(f"[{self.filename}] : Calculating HCFA areas")
            self.hcfa = statistics.hcfa(
                areas=self.cumulative_area_by_layer,
                fraction=self.config["slicing"]["fraction"],
            )
            self.hcfa.to_csv(self.config["output_dir"] / "hcfa.csv", index=False)
            self.hcfa["image"] = self.filename
            # Calculate PDF of objects per layer
            pdf = statistics.calculate_pdf(array=self.pores_per_layer)
            logger.debug(f"[{self.filename}] : Calculating FWHM areas")
            self.full_width_half_max = statistics.full_width_half_max(pdf=pdf["y"])
            # Plot area per layer
            # subset self.area_by_layer selecting the full_width_half_max derived from number of pores per layer
            self.fig_area_per_layer = plotting.plot_area_by_layer(
                area_per_layer=self.area_by_layer,
                img_name=self.filename,
                outdir=self.config["output_dir"],
                format=self.config["plotting"]["format"],
                fwhm=self.full_width_half_max,
                log=False,
                grid=self.config["plotting"]["grid"],
            )
            # Plot log area per layer
            # subset self.area_by_layer selecting the full_width_half_max derived from number of pores per layer
            self.fig_log_area_per_layer = plotting.plot_area_by_layer(
                area_per_layer=self.area_by_layer,
                img_name=self.filename,
                outdir=self.config["output_dir"],
                format=self.config["plotting"]["format"],
                fwhm=self.full_width_half_max,
                log=True,
                grid=self.config["plotting"]["grid"],
            )
