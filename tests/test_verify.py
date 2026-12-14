from guardian_of_truth.verify import verify_repository


def test_repository_is_structurally_ready():
    report = verify_repository(".")
    assert report["status"] == "ready"
    assert report["exact_competition_reproduction_ready"] is False
