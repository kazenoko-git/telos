from telos.testing import suite


def test_unavailable_mlx_is_never_reported_as_pass(monkeypatch, capsys):
    monkeypatch.setattr(suite, "MLX_AVAILABLE", False)
    for name in ("test_model_contracts", "test_attention_causality", "test_losses_pytorch",
                 "test_live_training_steps", "test_samplers"):
        monkeypatch.setattr(suite, name, lambda **kwargs: (True, "Passed"))
    assert suite.run_unified_testing_suite()
    output = capsys.readouterr().out
    assert "[ SKIP ] MLX Loss" in output
    assert "5 passed, 1 skipped" in output
    assert not suite.run_unified_testing_suite(backend="mlx")
