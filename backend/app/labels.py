"""The 14 SemEval-2027 Task 9 framing labels, in the order used by the training pipeline.

Keep in sync with src/st1/constants.py and configs/labels.txt in the research repo.
"""

LABELS: tuple[str, ...] = (
    "Capacity_and_resources",
    "Crime_and_punishment",
    "Cultural_identity",
    "Economic",
    "External_regulation_and_reputation",
    "Fairness_and_equality",
    "Health_and_safety",
    "Legality_Constitutionality_and_jurisprudence",
    "Morality",
    "Policy_prescription_and_evaluation",
    "Political",
    "Public_opinion",
    "Quality_of_life",
    "Security_and_defense",
)

DISPLAY = {
    "Capacity_and_resources": "Capacity and resources",
    "Crime_and_punishment": "Crime and punishment",
    "Cultural_identity": "Cultural identity",
    "Economic": "Economic",
    "External_regulation_and_reputation": "External regulation and reputation",
    "Fairness_and_equality": "Fairness and equality",
    "Health_and_safety": "Health and safety",
    "Legality_Constitutionality_and_jurisprudence": "Legality, constitutionality and jurisprudence",
    "Morality": "Morality",
    "Policy_prescription_and_evaluation": "Policy prescription and evaluation",
    "Political": "Political",
    "Public_opinion": "Public opinion",
    "Quality_of_life": "Quality of life",
    "Security_and_defense": "Security and defense",
}

DESCRIPTIONS = {
    "Capacity_and_resources": "Availability or lack of physical, human or financial resources, and capacity to act.",
    "Crime_and_punishment": "Violations of laws or rules, their enforcement, and the consequences.",
    "Cultural_identity": "Social norms, traditions, values and identity of a group.",
    "Economic": "Costs, benefits, taxes, markets, jobs and financial impact.",
    "External_regulation_and_reputation": "Interactions between countries or institutions; image abroad.",
    "Fairness_and_equality": "Equal or unequal treatment, rights, discrimination.",
    "Health_and_safety": "Health, safety, disease, public-health or hazard concerns.",
    "Legality_Constitutionality_and_jurisprudence": "Rights, laws, courts, constitutional questions, rulings.",
    "Morality": "Religious or ethical principles; what is right or wrong.",
    "Policy_prescription_and_evaluation": "Specific policies proposed, enacted or judged.",
    "Political": "Parties, elections, political actors, partisan strategy.",
    "Public_opinion": "Polls, attitudes and reactions of the public.",
    "Quality_of_life": "Effects on everyday well-being, community and living conditions.",
    "Security_and_defense": "Threats, military, defense, national or border security.",
}
