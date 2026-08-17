import pandas as pd

from risk_pipeline.nlp import extract_structured_text_features, normalize_text


def test_text_normalization_and_domain_flags():
    text = pd.Series(
        [
            "URGENT: potential sanctions screening match; adverse media found!",
            "Routine review. Source of funds verified.",
        ]
    )
    normalized = normalize_text(text)
    features = extract_structured_text_features(text)
    assert normalized.iloc[0].startswith("urgent")
    assert features.loc[0, "nlp_sanctions_flag"] == 1
    assert features.loc[0, "nlp_adverse_media_flag"] == 1
    assert features.loc[0, "nlp_urgent_language_flag"] == 1
    assert features.loc[1, "nlp_source_verified_flag"] == 1
    assert features.loc[1, "nlp_sanctions_flag"] == 0
