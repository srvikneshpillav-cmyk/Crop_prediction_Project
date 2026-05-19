from crop_recommender.validation import parse_crop_inputs


def test_parse_crop_inputs_accepts_valid_values():
    values, errors = parse_crop_inputs(
        {
            "N": "90",
            "P": "42",
            "K": "43",
            "temperature": "20",
            "humidity": "82",
            "ph": "6.5",
            "rainfall": "200",
        }
    )

    assert errors == []
    assert values["N"] == 90
    assert values["ph"] == 6.5


def test_parse_crop_inputs_rejects_out_of_range_values():
    _, errors = parse_crop_inputs(
        {
            "N": "999",
            "P": "42",
            "K": "43",
            "temperature": "20",
            "humidity": "82",
            "ph": "6.5",
            "rainfall": "200",
        }
    )

    assert "Nitrogen (N) must be between 0 and 140." in errors


def test_parse_crop_inputs_rejects_non_numeric_values():
    _, errors = parse_crop_inputs(
        {
            "N": "abc",
            "P": "42",
            "K": "43",
            "temperature": "20",
            "humidity": "82",
            "ph": "6.5",
            "rainfall": "200",
        }
    )

    assert "Nitrogen (N) must be a number." in errors
