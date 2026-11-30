"""Run modules in parallel."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import defaultdict
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from pkgutil import get_data
from pprint import pformat
from typing import Any

import pandas as pd
import yaml
from art import tprint
from loguru import logger
from topostats.classes import TopoStats
from topostats.config import (
    reconcile_config_args,
)
from topostats.io import (
    LoadScans,
    find_files,
    get_date_time,
    write_yaml,
)
from topostats.validation import validate_config
from tqdm import tqdm

import afmslicer
from afmslicer import (
    AFMSLICER_BASE_VERSION,
    AFMSLICER_COMMIT,
    CONFIG_DOCUMENTATION_REFERENCE,
    processing,
    statistics,
)
from afmslicer.validation import AFMSLICER_CONFIG_SCHEMA

HEADER_MESSAGE = f"# Configuration from AFMSlicer run complete : {get_date_time()}\n{CONFIG_DOCUMENTATION_REFERENCE}"


def _log_setup(config: dict, args: argparse.Namespace | None, img_files: dict) -> None:
    """
    Log the current configuration.

    Parameters
    ----------
    config : dict
        Dictionary of configuration options.
    args : argparse.Namespace | None
        Arguments function was invoked with.
    img_files : dict
        Dictionary of image files that have been found.
    """
    logger.debug(
        f"Plotting configuration after update :\n{pformat(config['plotting'], indent=4)}"
    )

    logger.info(f"Configuration file loaded from      : {args.config_file}")
    logger.info(f"Scanning for images in              : {config['base_dir']}")
    logger.info(f"Output directory                    : {config['output_dir']!s}")
    logger.info(f"Looking for images with extension   : {config['file_ext']}")
    logger.info(
        f"Images with extension {config['file_ext']} in {config['base_dir']} : {len(img_files)}"
    )
    logger.info(f"Slices per image                    : {config['slicing']['slices']}")
    if len(img_files) == 0:
        logger.error(
            f"No images with extension {config['file_ext']} in {config['base_dir']}"
        )
        logger.error("Please check your configuration and directories.")
        sys.exit()
    logger.debug(f"Configuration after update         : \n{pformat(config, indent=4)}")


def _set_logging(log_level: str | None, log_file: str | Path = "output.log") -> None:
    """
    Set up loguru logging.

    Parameters
    ----------
    log_level : str
        Logging level.
    log_file : str
        File to echo logs to, defaults to `output.log` if not specified.
    """
    logger.remove()
    logger.add(sys.stderr, level=log_level)
    logger.add(log_file, level=log_level)


def _parse_configuration(args: argparse.Namespace | None = None) -> tuple[dict, dict]:
    """
    Load configurations, validate and check run steps are consistent.

    Parameters
    ----------
    args : argparse.Namespace | None
        Arguments.

    Returns
    -------
    tuple[dict, dict]
        Returns the dictionary of configuration options and a dictionary of image files found on the input path.
    """
    # Parse command line options, load config (or default) and update with command line options
    default_config = get_data(
        package=afmslicer.__package__, resource="default_config.yaml"
    )
    default_config = yaml.full_load(default_config)
    config = reconcile_config_args(args=args, default_config=default_config)
    # Validate configuration
    validate_config(
        config, schema=AFMSLICER_CONFIG_SCHEMA, config_type="YAML configuration file"
    )

    # Set logging level
    _set_logging(
        log_level=config["log_level"].upper(),
        log_file=config["output_dir"]
        / f"{dt.datetime.now(tz=dt.UTC).strftime('%Y-%m-%d-%H-%M-%S')}.log",
    )

    # Create base output directory
    config["output_dir"].mkdir(parents=True, exist_ok=True)

    # Ensures each image has all plotting options which are passed as **kwargs
    img_files = find_files(config["base_dir"], file_ext=config["file_ext"])
    _log_setup(config, args, img_files)
    return config, img_files


def _load_scans(
    img_files: dict[str, Any], config: dict[str, Any]
) -> dict[str, TopoStats]:
    """
    Load all scans to dictionary.

    Parameters
    ----------
    img_files : dict[str, Any]
        Dictionary of filenames and paths.
    config : dict[str, Any]
        Dictionary of configuration.

    Returns
    -------
    dict[str, TopoStats]
        Dictionary of TopoStats objects.
    """
    all_scan_data = LoadScans(img_files, config=config)
    all_scan_data.get_data()
    return all_scan_data.img_dict


def process(args: argparse.Namespace | None = None) -> None:
    """
    Process images in parallel.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments to process images with.
    """
    config, img_files = _parse_configuration(args)
    processing_function = partial(processing.process_scan, config=config)

    # ns-rse 2026-02-18 Bump number of slices up in config need to fix this, should get directly from config within
    #                   AFMSlicer.config["slicing"]["slices"] when needed
    config["slices"] = config["slicing"]["slices"]

    # Get a dictionary of all the image data dictionaries.
    scan_data_dict = _load_scans(img_files, config)
    with Pool(processes=config["cores"]) as pool:
        processed_all = defaultdict()
        with tqdm(
            total=len(img_files),
            desc=f"Processing images from {config['base_dir']}, results are under {config['output_dir']}",
        ) as pbar:
            for (
                filename,
                processed_image,
            ) in pool.imap_unordered(
                processing_function,
                scan_data_dict.values(),
            ):
                # Append each images returned dataframes to the dictionaries
                if processed_image is not None:
                    processed_all[str(filename)] = processed_image

                pbar.update()
                # Display completion message for the image
                logger.info(f"[{filename}] Processing completed.")
                # Concatenate all the dictionary's values into a dataframe. Ignore the keys since
                # the dataframes have the file names in them already.
    statistics_all_df = pd.concat(
        {image_name: image.statistics for image_name, image in processed_all.items()}
    )
    # Classify pores into color
    statistics_all_df.index.names = ["image", "layer"]
    statistics_all_df = statistics.classify_pore_size(
        df=statistics_all_df.reset_index(),
        area_thresholds=config["slicing"]["area_thresholds"],
        pore_colors=config["slicing"]["pore_colors"],
        area_val="area",
    )
    statistics_all_df = statistics_all_df.sort_values(by=["image", "layer", "pore"])
    statistics_all_df.to_csv(config["output_dir"] / "all_statistics.csv", index=False)
    # Aggregate HCFA statistics
    hcfa_all_df = pd.concat(
        {image_name: image.hcfa for image_name, image in processed_all.items()}
    )
    hcfa_all_df = hcfa_all_df.sort_values(by=["image", "layer"])
    hcfa_all_df.to_csv(config["output_dir"] / "all_hcfa.csv", index=False)
    # Aggregate counts by image, layer and pore color, reshape and sum
    color_count_df = statistics.summarise_pores(
        df=statistics_all_df, pore_colors=config["slicing"]["pore_colors"]
    )
    color_count_df = color_count_df.sort_values(by=["image", "layer"])
    color_count_df.to_csv(config["output_dir"] / "all_color_count.csv", index=False)
    # Write config to file
    write_yaml(config, output_dir=config["output_dir"], header_message=HEADER_MESSAGE)
    images_processed = len(processed_all)
    completion_message(config, img_files, images_processed)


def filter(args: argparse.Namespace | None = None) -> None:  # pylint: disable=redefined-builtin
    """
    Filter/flatten images in parallel.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments to process images with.
    """
    config, img_files = _parse_configuration(args)
    processing_function = partial(processing.filter_scan, config=config)

    # Get a dictionary of all the image data dictionaries.
    scan_data_dict = _load_scans(img_files, config)

    with Pool(processes=config["cores"]) as pool:
        images_processed = 0
        success = 0
        with tqdm(
            total=len(img_files),
            desc=f"Filtering images from {config['base_dir']}, results are under {config['output_dir']}",
        ) as pbar:
            for filename, processed in pool.imap_unordered(
                processing_function,
                scan_data_dict.values(),
            ):
                images_processed += 1
                if processed:
                    success += 1
                pbar.update()
                # Display completion message for the image
                logger.info(f"[{filename}] Processing completed.")
    # Write config to file
    write_yaml(config, output_dir=config["output_dir"], header_message=HEADER_MESSAGE)
    completion_message(config, img_files, images_processed)


def slicer(args: argparse.Namespace | None = None) -> None:
    """
    Slice images in parallel.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments to process images with.
    """
    config, img_files = _parse_configuration(args)
    processing_function = partial(processing.slicer_scan, config=config)

    # Get a dictionary of all the image data dictionaries.
    scan_data_dict = _load_scans(img_files, config)

    # ns-rse 2026-02-18 Bump number of slices up in config need to fix this, should get directly from config within
    #                   AFMSlicer.config["slicing"]["slices"] when needed
    config["slices"] = config["slicing"]["slices"]
    images_processed = 0
    with Pool(processes=config["cores"]) as pool:
        processed_all = defaultdict()
        with tqdm(
            total=len(img_files),
            desc=f"Slicing images from {config['base_dir']}, results are under {config['output_dir']}",
        ) as pbar:
            for filename, processed_object in pool.imap_unordered(
                processing_function,
                scan_data_dict.values(),
            ):
                # Append each images returned dataframes to the dictionaries
                if processed_object is not None:
                    processed_all[str(filename)] = processed_object
                pbar.update()
                # Display completion message for the image
                logger.info(f"[{filename}] Processing completed.")
    # Write config to file
    write_yaml(config, output_dir=config["output_dir"], header_message=HEADER_MESSAGE)
    images_processed = len(processed_all)
    completion_message(config, img_files, images_processed)


def completion_message(
    config: dict, img_files: dict[str, Any], images_processed: int
) -> None:
    """
    Print a completion message summarising images processed.

    Parameters
    ----------
    config : dict
        Configuration dictionary.
    img_files : list
        List of found image paths.
    images_processed : int
        Pandas DataFrame of results.
    """
    logger.info(
        "\n\n~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n\n"
    )
    tprint("AFMSlicer", font="twisted")
    logger.info(
        f"\n\n~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ COMPLETE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n\n"
        f"  AFMSlicer Version           : {AFMSLICER_BASE_VERSION}\n"
        f"  AFMSlicer Commit            : {AFMSLICER_COMMIT}\n"
        f"  Base Directory              : {config['base_dir']}\n"
        f"  File Extension              : {config['file_ext']}\n"
        f"  Files Found                 : {len(img_files)}\n"
        f"  Successfully Processed^1    : {images_processed} ({(images_processed * 100) / len(img_files)}%)\n"
        f"  All statistics              : {config['output_dir']!s}/statistics.csv\n"
        f"  Configuration               : {config['output_dir']}/config.yaml\n\n"
        f"  Email                       : afmslicer@sheffield.ac.uk\n"
        f"  Documentation               : https://afm-spm.github.io/afmslicer/\n"
        f"  Source Code                 : https://github.com/AFM-SPM/AFMSlicer/\n"
        f"  Bug Reports/Feature Request : https://github.com/AFM-SPM/AFMSlicer/issues/new/choose\n"
        f"  Citation File Format        : https://github.com/AFM-SPM/AFMSlicer/blob/main/CITATION.cff\n\n"
        f"  ^1 Successful processing of an image is slicing an image, calculating and plotting\n"
        f"     statistics. If these have been disabled the percentage will be 0.\n\n"
        f"  If you encounter bugs/issues or have feature requests please report them at the above URL\n"
        f"  or email us.\n\n"
        f"  If you have found AFMSlicer useful please consider citing it. A Citation File Format is\n"
        f"  linked above and available from the Source Code page.\n"
        f"~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n\n"
    )
