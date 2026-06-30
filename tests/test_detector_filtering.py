from src.detectors import class_name_allowed


def test_class_name_allowed_is_case_insensitive():
    assert class_name_allowed("Sports Ball", ["ball", "sports ball"])


def test_class_name_allowed_rejects_other_classes():
    assert not class_name_allowed("person", ["ball", "sports ball"])


def test_empty_allowed_names_accepts_all():
    assert class_name_allowed("person", None)
