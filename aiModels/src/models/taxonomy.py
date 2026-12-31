TAXONOMY_MAPPING = {
    # Normal Walking / Gait (PHYTMO GAT0 & SDALLE Walking)
    "Walking": "Walking",
    "GAT": "Walking",
    "GAT0": "Walking",

    # Impaired / Dragging-Feet Gait (PHYTMO GAT1) -> Abnormal Gait
    "GAT1": "Abnormal Gait",

    # Dorsiflexion / Plantarflexion Dynamic Gait Proxy (PHYTMO GHT)
    "GHT": "Heel-Toe Gait",

    # Figure-8 Walking (kept distinct so healthy figure-8 walking isn't mislabeled Abnormal Gait)
    "GIS": "Figure-8 Gait",

    # Squats (PHYTMO SQT0/1)
    "SQT": "Squat",
    "SQT0": "Squat",
    "SQT1": "Squat",

    # Knee Flexion-Extension (PHYTMO KFE)
    "KFE": "Knee Flexion",
    "KFEL0": "Knee Flexion",
    "KFEL1": "Knee Flexion",
    "KFER0": "Knee Flexion",
    "KFER1": "Knee Flexion",

    # Hip Abduction-Adduction (PHYTMO HAA)
    "HAA": "Hip Abduction",
    "HAAL0": "Hip Abduction",
    "HAAL1": "Hip Abduction",
    "HAAR0": "Hip Abduction",
    "HAAR1": "Hip Abduction",

    # Out-of-distribution Negative Classes (SDALLE)
    "Jogging": "Jogging",
    "Stairs_up": "Stairs",
    "Stairs_down": "Stairs",
    "Stairs_Down": "Stairs",

    # Ankle-specific (AnkleImage Task 3)
    "Dorsiflexion_Plantarflexion": "Dorsiflexion / Plantarflexion",

    # Calibration / Upper-limb (excluded from lower-limb recognition)
    "Calib": "Calibration",
    "LCalib": "Calibration",
    "RCalib": "Calibration",
    "EAH0": "UpperLimb",
    "EAH1": "UpperLimb",
    "EFE0": "UpperLimb",
    "EFE1": "UpperLimb",
    "SQZ0": "UpperLimb",
    "SQZ1": "UpperLimb",
}

CORE_RECOGNITION_CLASSES = {
    "Abnormal Gait",
    "Heel-Toe Gait",
    "Hip Abduction",
    "Knee Flexion",
    "Squat",
    "Walking",
}


def map_label(raw_label: str) -> str:
    """Maps a raw dataset label to the unified AKIRA exercise taxonomy."""
    raw_label = str(raw_label).strip()
    return TAXONOMY_MAPPING.get(raw_label, "Unknown")
