"""
CLS102 - Task 1 (infarct), materialized at 2.0 mm ISOTROPIC.

WHY THIS EXISTS. The default Task-1 path (CLS002) preprocesses at native spacing, and the
network then sees a fixed 128-VOXEL CenterCrop, so the anatomical field of view varies with
each subject's own voxel spacing. Measured over all 21 released subjects:

    in-plane spacing 0.439 - 0.898 mm  ->  128 voxels spans  56 - 115 mm   (a ~2x swing)
    acquired in-plane coverage         ->  158 - 250 mm      (so 1/2 to 3/4 of the head is cropped away)
    z: 20 - 30 slices at 5.2 - 7.2 mm  ->  128 voxels is mostly PAD

At 2.0 mm isotropic, CenterCrop(128) spans a fixed 256 mm box, which contains every subject's
whole acquired extent (max measured 250 mm) at an identical mm-per-voxel. All in-plane
resampling is DOWNsampling (no invented detail); z is upsampled ~3.25x by the framework's
trilinear path.

WHY A NEW DATASET AND NOT AN INFERENCE-TIME FLAG. Conforming only at inference would remove a
cue the head was trained on without giving it a real one. This variant therefore conforms at
BOTH finetune and inference time, which requires its own materialization. (Contrast this with
Tasks 3 and 4, where the finetuning set sits at a single spacing and the head is already
trained on a consistent field of view, so an inference-time conform is the correct fix and no
re-materialization is needed - see inference/predict_base.py.)

NAMING. Prefixed CLS102, not CLS002, because the preprocessing entry point matches dataset
names by prefix and CLS002 would otherwise be ambiguous.

Derived from the challenge-provided asparagus_preprocessing dataset script
CLS002_FOMO26_Infarct.py; the ONLY substantive change is target_spacing. Everything else -
modality order [flair, adc, dwi_b1000], label source, split, exclusions - is unchanged, so the
2 mm arm stays comparable to the native-spacing arm.
"""

import logging
import os
from dataclasses import asdict

import nibabel as nib

from asparagus_preprocessing.configs.preprocessing_presets import get_FOMO_saving_config
from asparagus_preprocessing.paths import get_data_path, get_raw_labels_path, get_source_path
from asparagus_preprocessing.utils.dataclasses import DatasetConfig, PreprocessingConfig
from asparagus_preprocessing.utils.detect import simple_recursive_find_and_group_files
from asparagus_preprocessing.utils.metadata_generation import simple_postprocess_standard_dataset
from asparagus_preprocessing.utils.mp import process_dataset_without_table
from asparagus_preprocessing.utils.parser import asparagus_parser
from asparagus_preprocessing.utils.path import get_image_output_paths
from asparagus_preprocessing.utils.process_case import preprocess_case_without_label
from asparagus_preprocessing.utils.saving import save_clsreg_data_and_metadata

TARGET_SPACING = [2.0, 2.0, 2.0]


def process_sample(file_in, file_out, dataset_config, preprocessing_config, saving_config):
    # Use FLAIR as anchor so each subject is processed once.
    if os.path.basename(file_in) != "flair.nii.gz":
        return

    if (os.path.exists(file_out + ".pt") and saving_config.save_as_tensor) or (
        os.path.exists(file_out + ".nii.gz") and not saving_config.save_as_tensor
    ):
        return

    case_dir = os.path.dirname(file_in)

    flair_path = os.path.join(case_dir, "flair.nii.gz")
    adc_path = os.path.join(case_dir, "adc.nii.gz")
    dwi_path = os.path.join(case_dir, "dwi_b1000.nii.gz")

    required = [flair_path, adc_path, dwi_path]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        logging.warning(f"Skipping {case_dir}; missing files: {missing}")
        return

    label_path = file_in.replace("/preprocessed/", "/labels/").replace("flair.nii.gz", "label.txt")
    if not os.path.exists(label_path):
        logging.warning(f"Skipping {case_dir}; missing label: {label_path}")
        return

    with open(label_path, "r") as f:
        label = int(f.read().strip())

    images = [nib.load(flair_path), nib.load(adc_path), nib.load(dwi_path)]

    image, image_props = preprocess_case_without_label(
        images=images,
        **asdict(preprocessing_config),
        strict=False,
    )

    image_props["src_label_path"] = label_path
    image_props["src_image_paths"] = required

    table_out = os.path.join(get_raw_labels_path(), dataset_config.task_name, "labels.csv")
    os.makedirs(os.path.dirname(table_out), exist_ok=True)

    save_clsreg_data_and_metadata(
        data=image,
        label=label,
        metadata=image_props,
        data_path=file_out,
        saving_config=saving_config,
        table_path=table_out,
    )


def main(
    path: str = get_source_path(),
    subdir: str = "Task_1/Task_1",
    processes: int = 12,
    bidsify: bool = False,
    save_dset_metadata: bool = False,
    save_as_tensor: bool = True,
):
    dataset_config = DatasetConfig(
        task_name="CLS102_FOMO26_Infarct2mm",
        in_extensions=[".nii.gz"],
        n_classes=2,
        split="split_80_10_10",
        n_modalities=3,
        patterns_exclusion=[
            "labels",
            "seg.nii.gz",
            "adc.nii.gz",
            "dwi_b1000.nii.gz",
            "swi.nii.gz",
            "t2s.nii.gz",
        ],
    )

    saving_config = get_FOMO_saving_config(save_as_tensor=save_as_tensor)
    # The ONLY deviation from CLS002: conform to a fixed spacing instead of preserving native.
    # Fields mirror get_noresampling_preprocessing_config() exactly apart from target_spacing.
    preprocessing_config = PreprocessingConfig(
        normalization_operation=["no_norm"] * dataset_config.n_modalities,
        target_spacing=TARGET_SPACING,
        target_orientation="RAS",
        crop_to_nonzero=False,
        min_slices=15,
    )

    source_dir = os.path.join(path, subdir)
    target_dir = os.path.join(get_data_path(), dataset_config.task_name)
    os.makedirs(target_dir, exist_ok=True)

    files_standard, files_excluded = simple_recursive_find_and_group_files(
        source_dir,
        extensions=dataset_config.in_extensions,
        patterns_exclusion=dataset_config.patterns_exclusion,
        processes=processes,
    )

    files_standard_out = get_image_output_paths(
        files_standard,
        source_dir,
        target_dir,
        dataset_config.in_extensions,
    )

    process_dataset_without_table(
        process_fn=process_sample,
        files_in=files_standard,
        files_out=files_standard_out,
        dataset_config=dataset_config,
        preprocessing_config=preprocessing_config,
        saving_config=saving_config,
        processes=processes,
    )

    if saving_config.bidsify or saving_config.save_dset_metadata:
        raise NotImplementedError

    simple_postprocess_standard_dataset(
        dataset_config=dataset_config,
        preprocessing_config=preprocessing_config,
        saving_config=saving_config,
        target_dir=target_dir,
        source_files_standard=files_standard,
        source_files_excluded=files_excluded,
        processes=processes,
    )


if __name__ == "__main__":
    args = asparagus_parser.parse_args()
    main(
        processes=args.num_workers,
        bidsify=args.bidsify,
        save_dset_metadata=args.save_dset_metadata,
        save_as_tensor=args.save_as_tensor,
    )
