"""Dataset schema and project-wide constants."""

from __future__ import annotations

TARGET_COLUMN = "Diabetes_binary"

ALL_FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

# These fields are used in the subgroup report, not as model inputs.
SENSITIVE_FEATURES = ["Sex", "Education", "Income"]
MODEL_FEATURES = [column for column in ALL_FEATURES if column not in SENSITIVE_FEATURES]

BINARY_FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
]

BOUNDED_FEATURES = {
    "BMI": (1, 200),
    "GenHlth": (1, 5),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
}

SUBGROUP_LABELS = {
    "Sex": {0: "Female", 1: "Male"},
    "Education": {
        1: "No school / kindergarten",
        2: "Elementary",
        3: "Some high school",
        4: "High school graduate",
        5: "Some college",
        6: "College graduate",
    },
    "Income": {
        1: "< $10k",
        2: "$10k-$15k",
        3: "$15k-$20k",
        4: "$20k-$25k",
        5: "$25k-$35k",
        6: "$35k-$50k",
        7: "$50k-$75k",
        8: ">= $75k",
    },
}
