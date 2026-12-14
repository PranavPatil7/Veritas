from guardian_of_truth.config import load_config


def test_final_configuration_dimension():
    config = load_config("configs/final_competition.json")
    assert config.probe_layers == (3, 9, 15)
    assert config.feature_dimension() == 174
    assert config.reported_public_pr_auc == 0.8541
